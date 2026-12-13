"""Batch independently seeded Basil candidates for a shared prompt."""

from dataclasses import dataclass, field
import math
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import torch

from basil_infer.samplers import DECODE_PRESETS, HybridStats, _has_frozen_stop_prefix
from basil_mlx import MLXEngine, REVISION, host
from quality_metrics import split_counts
from reasoning_text import extract_answer


class BatchEngine(MLXEngine):
    """A packed cache with one row per active candidate after prompt prefill."""

    def __init__(self, base=None):
        if base is None:
            super().__init__()
        else:
            self.__dict__.update(vars(base))
        self.reset_cache()

    def reset_cache(self):
        super().reset_cache()
        self.batch_passes = 0
        self._rows = None

    def attend(self, slot, q, k, v, write):
        if self.cache[slot] is not None:
            pk, pv = self.cache[slot]
            if pk.shape[0] == 1:
                shape = (q.shape[0], *pk.shape[1:])
                pk, pv = mx.broadcast_to(pk, shape), mx.broadcast_to(pv, shape)
            else:
                pk, pv = pk[self._rows], pv[self._rows]
            k = mx.concatenate([pk, k], axis=2)
            v = mx.concatenate([pv, v], axis=2)
        if write:
            self.cache[slot] = (k, v)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)

    def _backbone(self, tokens, block, sigma, latent, noise, rows, *, write, rotate=None):
        # Explicit recurrent noise keeps this path independent of MLX's global RNG.
        self._rows = mx.array(rows, dtype=mx.int32)
        self.batch_passes += 1
        x = self.w["tok_embeddings.embedding"][tokens]
        if latent is not None:
            x = x + self.norm("loophole_norm", latent)
        conditioning = self.conditioning(sigma, x.dtype)
        if rotate is None:
            rotate = self.rotary(block * self.B_sz, self.B_sz, x.dtype)
        mods = {}
        try:
            for slot, (layer, iteration) in enumerate(self.schedule):
                if layer == 2:
                    if iteration == 0:
                        delta = nn.softplus(self.w["loop_write.gate"])
                        decay = mx.exp(-delta * mx.exp(self.w["loop_write.log_rate"]))
                        injection = delta * self.linear("loop_write.proj", x)
                        x = noise.astype(x.dtype) / math.sqrt(self.hidden_size)
                    x = decay * x + injection
                prefix = f"layers.{layer}."
                if layer not in mods:
                    mods[layer] = self.modulation(prefix, conditioning, 6)
                x = self.transform(slot, prefix, x, mods[layer], rotate, write)
        finally:
            self._rows = None
        if write:
            return None, None
        shift, scale = self.modulation("norm.", conditioning, 2)
        return self.norm("norm.norm_final", x) * (1 + scale) + shift, x

    def make_noise(self, count, key):
        return mx.random.normal((count, self.B_sz, self.hidden_size), dtype=mx.bfloat16, key=key)

    def write_block(self, tokens, block, noise, rows):
        old_cache = self.cache
        self.cache = old_cache.copy()
        try:
            self._backbone(mx.array(tokens.numpy()), block, mx.zeros((len(rows), 1)), None,
                           noise, rows, write=True)
            mx.eval(self.cache)
        except Exception:
            self.cache = old_cache
            raise
        self.cache_len += self.B_sz

    def predict(self, tokens, block, alpha, latent, noise, rows):
        sigma = -mx.log(mx.array(alpha.numpy())).astype(mx.bfloat16)
        hidden, next_latent = self._backbone(mx.array(tokens.numpy()), block, sigma, latent,
                                             noise, rows, write=False)
        predictions = self.reduce_logits(self.linear("output", hidden))
        mx.eval(predictions, next_latent)
        return *map(host, predictions), next_latent


@dataclass
class _Candidate:
    generator: torch.Generator
    key: mx.array
    stats: HybridStats
    tokens: list[int] = field(default_factory=list)

    def noise(self, engine, count):
        self.key, draw = mx.random.split(self.key)
        return engine.make_noise(count, draw)


def _seeded(seed, reason, *, prefix=False):
    # Row-local keys also make a row reproducible when its neighbors finish early.
    key = mx.random.split(mx.random.key(seed))[0 if prefix else 1]
    return _Candidate(torch.Generator().manual_seed(seed), key,
                      HybridStats(finish_reason=reason))


def _decode_block(engine, state, xt, valid, alphas, *, k_min=3, k_max=11,
                  tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.0,
                  tau_free=0.0, max_free=6, early_stop=False):
    """Yield one row's prediction/verification requests to the batching loop."""
    stats = state.stats
    stop_id = engine.inf.stop_id
    block_size = engine.B_sz
    n_open = int(valid.sum())
    frozen = torch.zeros_like(valid)
    step = 0
    stats.forward_passes += 1
    drawn, scores, entropy, latent = yield xt.unsqueeze(0), alphas[:1, None], None
    predictions, confidence, ent = drawn[0], scores[0], entropy[0]
    latent = latent[:1]

    while n_open:
        open_pos = valid & ~frozen
        order = confidence.masked_fill(~open_pos, float("-inf")).argsort(descending=True, stable=True)
        top = order[:min(n_open, max_free + k_max + 2)]
        positions, entropies, proposals = top.tolist(), ent[top].tolist(), predictions[top].tolist()

        free = 1
        if tau_free > 0 and gamma_free > 0 and entropies[0] <= tau_free:
            total = largest = entropies[0]
            for value in entropies[1:max_free]:
                if value > tau_free or total + value - max(largest, value) > gamma_free:
                    break
                free += 1
                total += value
                largest = max(largest, value)

        committed = top[:free]
        xt[committed] = predictions[committed].to(xt.dtype)
        frozen[committed] = True
        step += free
        n_open -= free
        stats.total_free_commits += free - 1
        stats.verify_iters += 1
        stats.total_accepted += free
        if not n_open or (early_stop and _has_frozen_stop_prefix(xt, valid, frozen, stop_id)):
            break

        if tau_draft > 0 and k_min < k_max:
            confident = next((i for i, value in enumerate(entropies[free:free + k_max])
                              if not value <= tau_draft), len(entropies[free:free + k_max]))
            depth = max(k_min, min(k_max, confident + 1))
        else:
            depth = k_max
        depth = min(depth, max(engine.buckets) - 1, n_open)
        draft_pos = positions[free:free + depth]
        draft_tokens = proposals[free:free + depth]
        need_leaf = n_open > depth
        count = depth + int(need_leaf)
        nodes = xt.repeat(count, 1)
        for i, (pos, token) in enumerate(zip(draft_pos, draft_tokens), start=1):
            nodes[i:, pos] = token
        node_alphas = alphas[torch.arange(step, step + count).clamp(max=block_size - 1), None]
        stats.total_draft_k += depth
        stats.total_tree_nodes += count
        stats.forward_passes += 1
        drawn, scores, entropy, output_latent = yield nodes, node_alphas, latent

        remaining = valid & ~frozen
        selected = depth
        for i, (pos, token) in enumerate(zip(draft_pos, draft_tokens)):
            best = int(scores[i].masked_fill(~remaining, float("-inf")).argmax())
            same_token = int(drawn[i, pos]) == token
            gated = (float(entropy[i, pos]) <= tau_of
                     and (float(scores[i, best]) - float(scores[i, pos])) <= max_gap)
            if not (same_token and (best == pos or gated)):
                selected = i
                break
            xt[pos] = token
            frozen[pos] = True
            remaining[pos] = False
            step += 1
            n_open -= 1
            stats.total_accepted += 1

        if not n_open or (early_stop and _has_frozen_stop_prefix(xt, valid, frozen, stop_id)):
            break
        predictions, confidence, ent = drawn[selected], scores[selected], entropy[selected]
        latent = output_latent[selected:selected + 1]


def _run_block(engine, block, jobs):
    """Flatten verifier rows and restore results to their owning coroutines."""
    pending = [(row, state, job, next(job)) for row, state, job in jobs]
    while pending:
        tokens, alphas, latents, noises, rows = [], [], [], [], []
        lengths = []
        for row, state, _, (xt, alpha, latent) in pending:
            count = xt.shape[0]
            lengths.append(count)
            tokens.append(xt)
            alphas.append(alpha)
            noises.append(state.noise(engine, count))
            rows.extend([row] * count)
            if latent is not None:
                latents.append(mx.broadcast_to(latent, (count, *latent.shape[1:])))
        latent = mx.concatenate(latents) if latents else None
        result = engine.predict(torch.cat(tokens), block, torch.cat(alphas), latent,
                                mx.concatenate(noises), rows)
        next_pending = []
        start = 0
        for (row, state, job, _), length in zip(pending, lengths, strict=True):
            end = start + length
            try:
                request = job.send(tuple(value[start:end] for value in result))
            except StopIteration:
                pass
            else:
                next_pending.append((row, state, job, request))
            start = end
        pending = next_pending


@torch.no_grad()
def generate_candidates(engine, prompt_ids, *, seeds, max_new_tokens, mode="gated_of",
                        prefix_seed=0, early_stop=False):
    """Return token IDs and per-candidate stats in input seed order.

    A fixed prompt seed builds a reusable single-row cache. Each candidate has its
    own Torch token-noise generator and functional MLX recurrent-noise key.
    """
    kind, options = DECODE_PRESETS[mode]
    if kind != "gated_of":
        raise ValueError("candidate batching requires a gated order-free preset")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    seeds = tuple(seeds)
    if any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in (*seeds, prefix_seed)):
        raise ValueError("seeds must be integers between 0 and 4294967295")
    if not seeds:
        return []
    start = perf_counter()
    block_size = engine.B_sz
    prompt_len = len(prompt_ids)
    budget = min(max_new_tokens, engine.max_seq - prompt_len)
    reason = "length" if budget == max_new_tokens else "context_length"
    states = [_seeded(seed, reason) for seed in seeds]
    engine.reset_cache()
    if budget <= 0:
        return [(state.tokens, state.stats) for state in states]

    prompt = torch.tensor(prompt_ids, dtype=torch.long)
    first = prompt_len // block_size
    end = prompt_len + budget
    last = (end - 1) // block_size
    prefix = _seeded(prefix_seed, None, prefix=True)
    for block in range(first):
        lo = block * block_size
        engine.write_block(prompt[None, lo:lo + block_size], block, prefix.noise(engine, 1), [0])
    for state in states:
        state.stats.forward_passes = first

    alphas = engine.inf.noise.alpha_t(torch.linspace(1.0, 0.0, block_size + 1))
    active = states
    for block in range(first, last + 1):
        lo = block * block_size
        cols = torch.arange(lo, lo + block_size)
        valid = (cols >= prompt_len) & (cols < end)
        begin = max(0, prompt_len - lo)
        stop = min(block_size, end - lo)
        jobs, block_tokens = [], []
        for row, state in enumerate(active):
            xt = torch.full((block_size,), engine.inf.pad_id, dtype=torch.long)
            if begin:
                xt[:begin] = prompt[lo:lo + begin]
            draw = torch.randint(engine.inf.vocab_size, (block_size,), generator=state.generator)
            xt[valid] = draw[valid]
            block_tokens.append(xt)
            jobs.append((row, state, _decode_block(engine, state, xt, valid, alphas,
                                                   early_stop=early_stop, **options)))
        _run_block(engine, block, jobs)

        survivors, cache_rows, committed = [], [], []
        for row, (state, xt) in enumerate(zip(active, block_tokens, strict=True)):
            output = xt[begin:stop].tolist()
            if engine.inf.stop_id in output:
                state.tokens.extend(output[:output.index(engine.inf.stop_id)])
                state.stats.finish_reason = "stop"
                state.stats.elapsed_s = perf_counter() - start
            else:
                state.tokens.extend(output)
                survivors.append(state)
                cache_rows.append(row)
                committed.append(xt)
        active = survivors
        if not active or block == last:
            break
        noise = mx.concatenate([state.noise(engine, 1) for state in active])
        engine.write_block(torch.stack(committed), block, noise, cache_rows)
        for state in active:
            state.stats.forward_passes += 1

    elapsed = perf_counter() - start
    for state in states:
        state.stats.tokens = len(state.tokens)
        if state.stats.elapsed_s == 0:
            state.stats.elapsed_s = elapsed
    return [(state.tokens, state.stats) for state in states]


def measure_batch(engine, prompt, *, seeds, budget, think, mode="gated_of", prefix_seed=0):
    """Return quality-metric rows with batch-level wall time and peak memory."""
    seeds = tuple(seeds)
    inf = engine.inf
    full = inf.tokenizer.generation_prompt(inf.tokenizer.prompt_ids(prompt), think, inf.align_block)
    if len(full) + budget > inf.seq_len:
        raise ValueError("prompt and budget exceed context, refusing silent truncation")
    engine.reset_cache()
    mx.synchronize()
    mx.reset_peak_memory()
    started = perf_counter()
    candidates = generate_candidates(engine, full, seeds=seeds, max_new_tokens=budget,
                                     mode=mode, prefix_seed=prefix_seed)
    mx.synchronize()
    seconds = perf_counter() - started
    peak = mx.get_peak_memory()
    revision = getattr(getattr(engine, "checkpoint", None), "revision", REVISION)
    rows = []
    for index, (seed, (tokens, stats)) in enumerate(zip(seeds, candidates, strict=True)):
        reasoning, final = split_counts(tokens, inf.tokenizer.ids, think)
        answer = extract_answer(inf.decode(tokens), think=think)
        rows.append(dict(revision=revision, answer=answer, seed=seed, mode=mode, think=think,
                         budget=budget, prompt_tokens=len(full), reasoning_tokens=reasoning,
                         answer_tokens=final, tokens=len(tokens), finish_reason=stats.finish_reason,
                         seconds=seconds, peak_bytes=peak, passes=stats.forward_passes,
                         nodes=stats.total_tree_nodes, accepted=stats.total_accepted,
                         engine=type(engine).__name__, batch_size=len(seeds), batch_index=index,
                         batch_passes=engine.batch_passes, candidate_seconds=stats.elapsed_s,
                         prefix_seed=prefix_seed))
    return rows
