"""Experimental Core ML proposals with gated MLX verification.

Core ML sees the available GPU prefix while MLX extends its cache. The
prompt-aware option waits for the full prompt prefix before the first draft.
MLX verifies each draft at the actual block offset against its complete prefix.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from operator import index
from time import perf_counter

import mlx.core as mx
import numpy as np
import torch

from basil_infer.model import fresh_noise
from basil_infer.samplers import HybridStats
from device_sampler import _advance, _forward, _threshold_pair


@dataclass
class ANEDraftStats(HybridStats):
    ane_calls: int = 0
    ane_drafted: int = 0
    ane_accepted: int = 0
    ane_prefix_tokens: int = 0
    ane_cache_copy_s: float = 0.0
    ane_predict_s: float = 0.0
    ane_wait_s: float = 0.0
    ane_overlap_s: float = 0.0
    gpu_prefill_s: float = 0.0


@torch.no_grad()
def _propose(drafter, cache, noisy, block, alpha, start, end, count, generator, *, allow_partial_prefix):
    if cache is not None:
        drafter.load_cache(cache)
    predict_start = perf_counter()
    logits, _ = drafter.forward_logits(
        noisy, block, alpha, None, allow_partial_prefix=allow_partial_prefix, generator=generator,
    )
    predict_end = perf_counter()
    confidence, drawn = logits[0, start:end].softmax(dim=-1).max(dim=-1)
    order = torch.argsort(confidence, descending=True, stable=True)[:count]
    positions = (order + start).tolist()
    tokens = drawn[order].tolist()
    return positions, tokens, predict_start, predict_end


def _initial_tree(noisy, positions, tokens, alphas, open_count):
    """Construct each prefix of the speculative path without committing it."""
    count = len(positions)
    width = min(open_count, count + 1)
    nodes = np.broadcast_to(noisy.numpy(), (width, noisy.shape[1])).copy()
    for row, (position, token) in enumerate(zip(positions, tokens, strict=True), start=1):
        nodes[row:, position] = token
    state = np.zeros((4, noisy.shape[1]), dtype=np.int32)
    state[0] = noisy[0].numpy()
    state[2, :count] = positions
    state[3, :count] = tokens
    decision = mx.array([width, 0, count, 0, 0, 0], dtype=mx.int32)
    return mx.array(nodes, dtype=mx.int32), alphas[:width].reshape(width, 1), mx.array(state), decision


def _host_cache(gpu, drafter):
    if gpu.cache_len == drafter.cache_len:
        return None
    converted = [tuple(tensor.astype(mx.float16) for tensor in pair) for pair in gpu.cache]
    mx.eval(converted)
    return [tuple(np.array(tensor) for tensor in pair) for pair in converted]


@torch.no_grad()
def generate_ane_draft(
    gpu,
    drafter,
    prompt_ids,
    *,
    max_new_tokens=1024,
    ane_draft_k=4,
    prompt_aware=False,
    k_min=3,
    k_max=11,
    tau_of=0.80,
    max_gap=0.25,
    tau_draft=1.20,
    gamma_free=0.0,
    tau_free=0.0,
    max_free=6,
    early_stop=False,
    on_block=None,
):
    """Decode with a FastEngine or HybridEngine and a CPU_AND_NE CoreMLEngine.

    Core ML proposes positions and IDs once per eligible block. Every proposed
    ID must match the corresponding MLX verifier row, which also applies the
    confidence and entropy gates before allowing an out-of-order commit. The
    first rejected row supplies the continuation prediction and GPU latent.
    Set `prompt_aware` to prefill the prompt before drafting the first block.
    """
    begin = perf_counter()
    stats = ANEDraftStats()
    block_size = gpu.B_sz
    prompt_len = len(prompt_ids)
    budget = min(int(max_new_tokens), gpu.max_seq - prompt_len)
    stats.finish_reason = "length" if budget == max_new_tokens else "context_length"
    if budget <= 0:
        return [], stats

    k_min, k_max, max_free, ane_draft_k = map(index, (k_min, k_max, max_free, ane_draft_k))
    if min(k_min, k_max, max_free, ane_draft_k) < 0:
        raise ValueError("draft and free commit counts must be nonnegative")
    max_nodes = min(index(max(gpu.buckets, default=0)), block_size)
    if max_nodes < 1:
        raise ValueError("ANE drafting requires a positive GPU verifier bucket")
    if gpu.checkpoint != drafter.checkpoint or block_size != drafter.B_sz:
        raise ValueError("ANE drafter and GPU verifier must use the same checkpoint and block size")

    gpu.reset_cache()
    drafter.reset_cache()
    inf = gpu.inf
    end_pos = prompt_len + budget
    x0 = torch.full((1, gpu.max_seq), inf.pad_id, dtype=torch.long, device=gpu.device)
    x0[0, :prompt_len] = torch.tensor(prompt_ids, dtype=torch.long, device=gpu.device)
    timeline = torch.linspace(1.0, 0.0, block_size + 1, device=gpu.device)
    host_alphas = inf.noise.alpha_t(timeline)
    # Keep asynchronous recurrent draws out of the sampler's token RNG.
    draft_generator = torch.Generator(device="cpu")
    draft_generator.set_state(torch.get_rng_state())
    alphas = mx.array(host_alphas.numpy())
    zero_decision = mx.zeros((6,), dtype=mx.int32)
    cols = torch.arange(block_size, device=gpu.device)
    draft_options = mx.array([
        min(k_min, block_size), min(k_max, block_size), min(max_free, block_size),
        int(tau_free > 0 and gamma_free > 0), int(tau_draft > 0 and k_min < k_max),
    ])
    thresholds = mx.array([
        part
        for value in (tau_of, max_gap, tau_draft, tau_free, gamma_free)
        for part in _threshold_pair(value)
    ], dtype=mx.float32)
    generated = []
    next_prefix = ()
    first_block = prompt_len // block_size
    last_block = (end_pos - 1) // block_size
    if prompt_aware and first_block:
        prefill_start = perf_counter()
        stats.forward_passes += gpu.extend_cache(x0, first_block * block_size)
        stats.gpu_prefill_s += perf_counter() - prefill_start

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="basil-coreml-draft") as executor:
        for block in range(first_block, last_block + 1):
            lo, hi = block * block_size, (block + 1) * block_size
            start = max(prompt_len - lo, len(next_prefix))
            end = min(end_pos - lo, block_size)
            if next_prefix:
                x0[0, lo:lo + len(next_prefix)] = torch.tensor(next_prefix, device=gpu.device)
            valid = (cols >= start) & (cols < end)
            noisy = torch.where(valid[None], fresh_noise(inf, (1, block_size)), x0[:, lo:hi])

            future = None
            draft_count = min(ane_draft_k, max_nodes - 1, end - start)
            if draft_count and end - start > 1 and hi <= drafter.max_seq:
                copy_start = perf_counter()
                cache = _host_cache(gpu, drafter)
                stats.ane_cache_copy_s += perf_counter() - copy_start
                stats.ane_prefix_tokens += gpu.cache_len
                future = executor.submit(
                    _propose, drafter, cache, noisy, block,
                    host_alphas[:1].reshape(1, 1), start, end, draft_count, draft_generator,
                    allow_partial_prefix=not (prompt_aware and block == first_block),
                )

            prefill_start = prefill_end = perf_counter()
            if gpu.cache_len < lo:
                stats.forward_passes += gpu.extend_cache(x0, lo)
                prefill_end = perf_counter()
                stats.gpu_prefill_s += prefill_end - prefill_start

            external = future is not None
            initial = not external
            if initial:
                width = 1
                nodes = mx.array(noisy.numpy(), dtype=mx.int32)
                node_alphas = alphas[:1].reshape(1, 1)
                state, decision = nodes, zero_decision
            else:
                wait_start = perf_counter()
                positions, tokens, predict_start, predict_end = future.result()
                stats.ane_wait_s += perf_counter() - wait_start
                stats.ane_predict_s += predict_end - predict_start
                stats.ane_overlap_s += max(0.0, min(prefill_end, predict_end) - max(prefill_start, predict_start))
                stats.ane_calls += 1
                stats.ane_drafted += len(tokens)
                nodes, node_alphas, state, decision = _initial_tree(noisy, positions, tokens, alphas, end - start)
                width = nodes.shape[0]

            block_options = mx.array([start, end, inf.stop_id])
            latent = None
            while width:
                predictions, latents = _forward(gpu, nodes[:width], block, node_alphas[:width], latent)
                stats.forward_passes += 1
                if not initial:
                    stats.total_tree_nodes += width
                state, decision, nodes, node_alphas = _advance(
                    inputs=[*predictions, state, decision, block_options, draft_options, thresholds, alphas],
                    template=[("BlockSize", block_size), ("MaxNodes", max_nodes),
                              ("Initial", initial), ("EarlyStop", early_stop)],
                    grid=(1, 1, 1),
                    threadgroup=(1, 1, 1),
                    output_shapes=[(4, block_size), (6,), (max_nodes, block_size), (max_nodes, 1)],
                    output_dtypes=[mx.int32, mx.int32, mx.int32, mx.float32],
                )
                width, free, _, accepted, prior_free, prior_draft = decision.tolist()
                if not initial:
                    stats.verify_iters += 1
                    stats.total_accepted += prior_free + accepted
                    stats.total_free_commits += max(0, prior_free - 1)
                    stats.total_draft_k += prior_draft
                    if external:
                        stats.ane_accepted += accepted
                        external = False
                initial = False
                if width:
                    latent = latents[accepted:accepted + 1]

            if free:
                stats.verify_iters += 1
                stats.total_accepted += free
                stats.total_free_commits += free - 1

            committed = state[0].tolist()
            x0[0, lo:hi] = torch.tensor(committed, dtype=torch.long, device=gpu.device)
            output = committed[max(0, prompt_len - lo):end]
            if inf.stop_id in output:
                generated.extend(output[:output.index(inf.stop_id)])
                stats.finish_reason = "stop"
                break
            generated.extend(output)
            if on_block is not None and block < last_block:
                continuation = on_block(tuple(generated))
                if not continuation.continue_generation:
                    stats.finish_reason = "cancelled"
                    break
                next_prefix = continuation.next_prefix
                if len(next_prefix) >= min(block_size, end_pos - hi) or inf.stop_id in next_prefix:
                    raise ValueError("fixed prefix must leave room for sampling and cannot contain EOS")

    stats.tokens = len(generated)
    stats.elapsed_s = perf_counter() - begin
    return generated, stats
