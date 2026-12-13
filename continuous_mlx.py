"""Continuous gated order-free batching for independent MLX requests."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer.samplers import DECODE_PRESETS, HybridStats
from quality_batch import BatchEngine, _Candidate, _decode_block, _run_block, _seeded


@dataclass(frozen=True)
class ContinuousRequest:
    """A formatted prompt and the seeds for its generation and prompt prefill."""

    prompt_ids: Sequence[int]
    seed: int
    max_new_tokens: int
    prefix_seed: int = 0


@dataclass
class ContinuousResult:
    tokens: list[int]
    stats: HybridStats
    slot: int
    queue_s: float


@dataclass
class _Slot:
    index: int
    slot: int
    queued: float
    started: float
    prompt: torch.Tensor
    first: int
    end: int
    state: _Candidate
    prefix: _Candidate
    block: int = 0
    cache: tuple = ()
    commit: torch.Tensor | None = None


@dataclass
class _AttentionGroup:
    input_rows: mx.array | None
    owner_rows: list[int]
    cache_rows: mx.array | None


class ContinuousEngine(BatchEngine):
    """Pack GPU forwards across requests while keeping their KV histories independent."""

    def reset_cache(self):
        super().reset_cache()
        self.joint_passes = 0
        self.mixed_block_passes = 0
        self.max_batch_requests = 0
        self._owners = ()
        self._attention_groups = ()
        self._restore_rows = None
        self._written = None

    def _rotary_for_rows(self, offsets):
        positions = offsets[:, None] + mx.arange(self.B_sz)
        inv_freq = self.w["rotary_emb.inv_freq"].astype(mx.float32)
        phase = positions[:, None, :, None] * inv_freq
        dtype = self.w["tok_embeddings.embedding"].dtype
        cos, sin = mx.cos(phase).astype(dtype), mx.sin(phase).astype(dtype)

        def rotate(tensor):
            left, right = mx.split(tensor, 2, axis=-1)
            return mx.concatenate([left * cos - right * sin, right * cos + left * sin], axis=-1)

        return rotate

    def _backbone(self, tokens, active, sigma, latent, noise, rows, *, write):
        # A request can finish verifying before its peers. Build attention groups
        # only for the rows still being evaluated, at their own context lengths.
        owners = list(dict.fromkeys(rows))
        positions = [active[row].block * self.B_sz for row in rows]
        by_position = {}
        for index, position in enumerate(positions):
            by_position.setdefault(position, []).append(index)
        mixed = len(by_position) > 1
        self.max_batch_requests = max(self.max_batch_requests, len(owners))
        self.joint_passes += int(len(owners) > 1)
        self.mixed_block_passes += int(mixed)
        self._owners = active
        groups, grouped_rows = [], []
        for indices in by_position.values():
            members = [rows[i] for i in indices]
            group_owners = list(dict.fromkeys(members))
            cache_rows = None
            if members != group_owners:
                owner_lookup = {row: index for index, row in enumerate(group_owners)}
                cache_rows = mx.array([owner_lookup[row] for row in members], dtype=mx.int32)
            input_rows = mx.array(indices, dtype=mx.int32) if mixed else None
            groups.append(_AttentionGroup(input_rows, group_owners, cache_rows))
            grouped_rows.extend(indices)
        self._attention_groups = groups
        try:
            rotate = None
            if mixed:
                self._restore_rows = mx.argsort(mx.array(grouped_rows, dtype=mx.int32))
                rotate = self._rotary_for_rows(mx.array(positions, dtype=mx.int32))
            return super()._backbone(tokens, active[rows[0]].block, sigma, latent, noise, rows,
                                     write=write, rotate=rotate)
        finally:
            self._owners = ()
            self._attention_groups = ()
            self._restore_rows = None

    def _attend_group(self, slot, q, k, v, group, write):
        owners = [self._owners[row] for row in group.owner_rows]
        if owners[0].cache:
            histories = [owner.cache[slot] for owner in owners]
            pk, pv = (mx.concatenate(values) if len(values) > 1 else values[0]
                      for values in zip(*histories, strict=True))
            if group.cache_rows is not None:
                if len(histories) == 1:
                    shape = (q.shape[0], *pk.shape[1:])
                    pk, pv = mx.broadcast_to(pk, shape), mx.broadcast_to(pv, shape)
                else:
                    pk, pv = pk[group.cache_rows], pv[group.cache_rows]
            k, v = mx.concatenate((pk, k), axis=2), mx.concatenate((pv, v), axis=2)
        if write:
            for row, owner_row in enumerate(group.owner_rows):
                self._written[owner_row].append((k[row:row + 1], v[row:row + 1]))
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)

    def attend(self, slot, q, k, v, write):
        # Use each group's actual sequence length for attention. The surrounding
        # projections still see the complete batch in its original row order.
        if self._restore_rows is None:
            return self._attend_group(slot, q, k, v, self._attention_groups[0], write)
        output = []
        for group in self._attention_groups:
            indices = group.input_rows
            output.append(self._attend_group(slot, q[indices], k[indices], v[indices], group, write))
        return mx.concatenate(output)[self._restore_rows]

    def write_active(self, tokens, active, noise):
        self._written = [[] for _ in active]
        try:
            sigma = mx.zeros((len(active), 1))
            self._backbone(mx.array(tokens.numpy()), active, sigma, None, noise,
                           list(range(len(active))), write=True)
            mx.eval(self._written)
            for owner, cache in zip(active, self._written, strict=True):
                owner.cache = tuple(cache)
        finally:
            self._written = None


def _write_ready(engine, active):
    owners, tokens, noises = [], [], []
    for owner in active:
        if owner is None:
            continue
        if owner.commit is not None:
            xt, seed = owner.commit, owner.state
        elif owner.block < owner.first:
            start = owner.block * engine.B_sz
            xt, seed = owner.prompt[start:start + engine.B_sz], owner.prefix
        else:
            continue
        owners.append(owner)
        tokens.append(xt)
        noises.append(seed.noise(engine, 1))
    if owners:
        engine.write_active(torch.stack(tokens), owners, mx.concatenate(noises))
        for owner in owners:
            owner.block += 1
            owner.commit = None
            owner.state.stats.forward_passes += 1


@torch.no_grad()
def generate_requests(
    engine: ContinuousEngine,
    requests: Iterable[ContinuousRequest],
    *,
    batch_size: int,
    mode: str = "gated_of",
    early_stop: bool = False,
) -> list[ContinuousResult]:
    """Run a FIFO queue with at most batch_size resident requests.

    Each round pre-fills or commits one block per eligible slot, then jointly
    decodes one block for every ready request. Finished slots are available at
    the next round. Results follow submission order. Stats latency starts at
    admission and queue_s records the time before admission.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    kind, options = DECODE_PRESETS[mode]
    if kind != "gated_of":
        raise ValueError("continuous batching requires a gated order-free preset")
    requests = tuple(requests)
    for request in requests:
        if type(request.max_new_tokens) is not int or request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if any(not isinstance(seed, int) or not 0 <= seed < 2**32
               for seed in (request.seed, request.prefix_seed)):
            raise ValueError("seeds must be integers between 0 and 4294967295")
    engine.reset_cache()
    if not requests:
        return []

    start = perf_counter()
    block_size = engine.B_sz
    alphas = engine.inf.noise.alpha_t(torch.linspace(1.0, 0.0, block_size + 1))
    cols = torch.arange(block_size)
    active = [None] * min(batch_size, len(requests))
    results = [None] * len(requests)
    waiting = iter(enumerate(requests))
    while True:
        for slot, owner in enumerate(active):
            if owner is not None:
                continue
            for index, request in waiting:
                admitted = perf_counter()
                length = len(request.prompt_ids)
                budget = min(request.max_new_tokens, engine.max_seq - length)
                reason = "length" if budget == request.max_new_tokens else "context_length"
                if budget <= 0:
                    results[index] = ContinuousResult([], HybridStats(finish_reason=reason),
                                                      slot, admitted - start)
                    continue
                active[slot] = _Slot(
                    index, slot, admitted - start, admitted,
                    torch.tensor(request.prompt_ids, dtype=torch.long), length // block_size,
                    length + budget, _seeded(request.seed, reason),
                    _seeded(request.prefix_seed, None, prefix=True),
                )
                break
        if all(owner is None for owner in active):
            break
        _write_ready(engine, active)

        ready, jobs, blocks = [], [], []
        for owner in active:
            if owner is None or owner.block < owner.first:
                continue
            offset = owner.block * block_size
            begin = max(0, len(owner.prompt) - offset)
            stop = min(block_size, owner.end - offset)
            valid = (cols >= begin) & (cols < stop)
            xt = torch.full((block_size,), engine.inf.pad_id, dtype=torch.long)
            xt[:begin] = owner.prompt[offset:offset + begin]
            draws = torch.randint(engine.inf.vocab_size, (block_size,), generator=owner.state.generator)
            xt[valid] = draws[valid]
            jobs.append((len(ready), owner.state, _decode_block(engine, owner.state, xt, valid, alphas,
                                                               early_stop=early_stop, **options)))
            ready.append(owner)
            blocks.append((xt, begin, stop))

        _run_block(engine, ready, jobs)
        for owner, (xt, begin, stop) in zip(ready, blocks, strict=True):
            state = owner.state
            output = xt[begin:stop].tolist()
            if engine.inf.stop_id in output:
                output = output[:output.index(engine.inf.stop_id)]
                state.stats.finish_reason = "stop"
            state.tokens.extend(output)
            if state.stats.finish_reason == "stop" or (owner.block + 1) * block_size >= owner.end:
                state.stats.tokens = len(state.tokens)
                state.stats.elapsed_s = perf_counter() - owner.started
                results[owner.index] = ContinuousResult(state.tokens, state.stats, owner.slot, owner.queued)
                active[owner.slot] = None
            else:
                owner.commit = xt
    return results
