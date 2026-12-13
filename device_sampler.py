"""Opt-in gated order-free sampler with MLX-resident verification and draft state."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np
import torch

from basil_infer.model import fresh_noise
from basil_infer.samplers import BlockDecision, HybridStats

if TYPE_CHECKING:
    from fast_mlx import FastEngine


# One invocation handles a single block. The short serial scans keep the same
# tie order and first-rejection semantics as the host sampler.
_advance = mx.fast.metal_kernel(
    name="basil_gated_advance",
    input_names=[
        "drawn", "scores", "entropy", "state", "previous",
        "block_options", "draft_options", "thresholds", "alphas",
    ],
    output_names=["next_state", "decision", "nodes", "node_alphas"],
    header="""
    // Keep a residual for sums and differences used by the host's double
    // precision gates. Metal operates on single precision values.
    inline float2 basil_add(float2 value, float term) {
        float high = value.x + term;
        float part = high - value.x;
        float low = ((value.x - (high - part)) + (term - part)) + value.y;
        float rounded = high + low;
        return float2(rounded, low - (rounded - high));
    }

    inline bool basil_at_most(float2 value, float2 limit) {
        return value.x < limit.x || (value.x == limit.x && value.y <= limit.y);
    }

    inline bool basil_stop(thread const int* tokens, thread const bool* frozen,
                           int start, int end, int stop_id) {
        for (int col = start; col < end && frozen[col]; ++col) {
            if (tokens[col] == stop_id) return true;
        }
        return false;
    }
    """,
    source="""
    int start = block_options[0], end = block_options[1], stop_id = block_options[2];
    int tokens[BlockSize];
    bool frozen[BlockSize];
    for (int col = 0; col < BlockSize; ++col) {
        tokens[col] = state[col];
        frozen[col] = !Initial && state[BlockSize + col];
    }

    // Starting from the free commits already staged in state, keep the longest
    // accepted draft prefix. Its length selects the next prediction and latent.
    int accepted = 0;
    const int prior_free = Initial ? 0 : previous[1];
    const int prior_draft = Initial ? 0 : previous[2];
    for (int row = 0; row < prior_draft; ++row) {
        const int draft_pos = state[2 * BlockSize + row];
        const int draft_tok = state[3 * BlockSize + row];
        const int offset = row * BlockSize;
        int best_pos = -1;
        float best_score = -INFINITY;
        for (int col = start; col < end; ++col) {
            if (!frozen[col] && (best_pos < 0 || scores[offset + col] > best_score)) {
                best_pos = col;
                best_score = scores[offset + col];
            }
        }
        if (drawn[offset + draft_pos] != draft_tok) break;
        if (best_pos != draft_pos) {
            const float2 tau_of = float2(thresholds[0], thresholds[1]);
            const float2 max_gap = float2(thresholds[2], thresholds[3]);
            const float2 gap = basil_add(float2(best_score, 0), -scores[offset + draft_pos]);
            if (!basil_at_most(float2(entropy[offset + draft_pos], 0), tau_of)
                    || !basil_at_most(gap, max_gap)) break;
        }
        tokens[draft_pos] = draft_tok;
        frozen[draft_pos] = true;
        ++accepted;
    }

    // Stable insertion sort of the currently open columns by descending
    // confidence. If all drafts filled the block, the selected row is unused.
    const int offset = accepted * BlockSize;
    int rank[BlockSize];
    int open = 0;
    if (!EarlyStop || !basil_stop(tokens, frozen, start, end, stop_id)) {
        for (int col = start; col < end; ++col) {
            if (frozen[col]) continue;
            int index = open++;
            while (index > 0 && scores[offset + col] > scores[offset + rank[index - 1]]) {
                rank[index] = rank[index - 1];
                --index;
            }
            rank[index] = col;
        }
    }

    int free_count = 0, draft_count = 0, width = 0;
    if (open > 0) {
        const float2 tau_free = float2(thresholds[6], thresholds[7]);
        const float2 gamma_free = float2(thresholds[8], thresholds[9]);
        free_count = 1;
        if (draft_options[3]) {
            float largest = entropy[offset + rank[0]];
            float2 remaining_sum = float2(0);
            if (basil_at_most(float2(largest, 0), tau_free)) {
                while (free_count < min(open, draft_options[2])) {
                    const float value = entropy[offset + rank[free_count]];
                    if (!basil_at_most(float2(value, 0), tau_free)) break;
                    // Accumulate all entropies except the largest.
                    const float2 next_sum = basil_add(remaining_sum, min(largest, value));
                    if (!basil_at_most(next_sum, gamma_free)) break;
                    largest = max(largest, value);
                    remaining_sum = next_sum;
                    ++free_count;
                }
            }
        }
        for (int j = 0; j < free_count; ++j) {
            const int col = rank[j];
            tokens[col] = drawn[offset + col];
            frozen[col] = true;
        }

        const int remaining = open - free_count;
        if (remaining && (!EarlyStop || !basil_stop(tokens, frozen, start, end, stop_id))) {
            const int k_min = draft_options[0], k_max = draft_options[1];
            const float2 tau_draft = float2(thresholds[4], thresholds[5]);
            draft_count = k_max;
            if (draft_options[4]) {
                int low_entropy = 0;
                while (low_entropy < min(k_max, remaining)
                        && basil_at_most(float2(entropy[offset + rank[free_count + low_entropy]], 0),
                                         tau_draft)) {
                    ++low_entropy;
                }
                draft_count = max(k_min, min(k_max, low_entropy + 1));
            }
            draft_count = min(min(draft_count, MaxNodes - 1), remaining);
            width = min(draft_count + 1, remaining);
        }
    }

    for (int col = 0; col < BlockSize; ++col) {
        next_state[col] = tokens[col];
        next_state[BlockSize + col] = frozen[col];
    }
    for (int j = 0; j < draft_count; ++j) {
        const int col = rank[free_count + j];
        next_state[2 * BlockSize + j] = col;
        next_state[3 * BlockSize + j] = drawn[offset + col];
    }
    const int step = end - start - open + free_count;
    for (int row = 0; row < width; ++row) {
        if (row) {
            const int col = rank[free_count + row - 1];
            tokens[col] = drawn[offset + col];
        }
        for (int col = 0; col < BlockSize; ++col) {
            nodes[row * BlockSize + col] = tokens[col];
        }
        node_alphas[row] = alphas[min(step + row, BlockSize - 1)];
    }

    decision[0] = width;
    decision[1] = free_count;
    decision[2] = draft_count;
    decision[3] = accepted;
    decision[4] = prior_free;
    decision[5] = prior_draft;
    """,
)


@dataclass
class DeviceStats(HybridStats):
    """Host reads and logical payload sizes for decisions and block output IDs."""

    decision_reads: int = 0
    decision_bytes: int = 0
    token_reads: int = 0
    token_bytes: int = 0

    @property
    def host_reads(self) -> int:
        return self.decision_reads + self.token_reads

    @property
    def host_bytes(self) -> int:
        return self.decision_bytes + self.token_bytes


def _threshold_pair(value: float) -> tuple[float, float]:
    high = float(np.float32(value))
    return high, value - high if math.isfinite(high) else 0.0


def _initial_width(n_open, max_nodes, *, k_min, k_max, max_free, free_gate, draft_gate, early_stop):
    if n_open == 1:
        return 0
    if early_stop:
        return None
    min_draft = max(1, k_min) if draft_gate else k_max
    max_free = max(1, min(n_open, max_free)) if free_gate else 1
    smallest = min(n_open - max_free, min_draft + 1, max_nodes)
    largest = min(n_open - 1, k_max + 1, max_nodes)
    return smallest if smallest == largest else None


def _forward(engine, tokens, block, alpha, latent):
    sigma = -mx.log(alpha).astype(mx.bfloat16)
    hidden, latent = engine.backbone(tokens, block * engine.B_sz, sigma, latent)
    return engine.reduce_logits(engine.linear("output", hidden)), latent


@torch.no_grad()
def generate_device(
    engine: FastEngine,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 1024,
    k_min: int = 3,
    k_max: int = 11,
    tau_of: float = 0.80,
    max_gap: float = 0.25,
    tau_draft: float = 1.20,
    gamma_free: float = 0.0,
    tau_free: float = 0.0,
    max_free: int = 6,
    early_stop: bool = False,
    on_block: Callable[[tuple[int, ...]], BlockDecision] | None = None,
) -> tuple[list[int], HybridStats]:
    """Decode with FastEngine and keep predictions and verifier state on Metal."""
    t0 = time.perf_counter()
    stats = DeviceStats()
    inf = engine.inf
    block_size = engine.B_sz
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), engine.max_seq - p_len)
    stats.finish_reason = "length" if budget == max_new_tokens else "context_length"
    if budget <= 0:
        return [], stats

    k_min, k_max, max_free = index(k_min), index(k_max), index(max_free)
    if min(k_min, k_max, max_free) < 0:
        raise ValueError("draft and free commit counts must be nonnegative")
    max_nodes = min(index(max(engine.buckets, default=0)), block_size)
    if max_nodes < 1:
        raise ValueError("device sampling requires a positive verifier bucket")

    engine.reset_cache()
    end_pos = p_len + budget
    x0 = mx.concatenate([mx.array(prompt_ids, dtype=mx.int32),
                         mx.full((engine.max_seq - p_len,), inf.pad_id, dtype=mx.int32)])[None]
    first_block = p_len // block_size
    last_block = (end_pos - 1) // block_size
    prompt_target = first_block * block_size
    parallel_min = getattr(engine, "min_parallel_tokens", None)
    if prompt_target and parallel_min is not None and prompt_target >= parallel_min:
        prefix = torch.tensor([prompt_ids[:prompt_target]], dtype=torch.long, device=engine.device)
        stats.forward_passes += engine.extend_cache(prefix, prompt_target)

    # The host sampler uses Torch's schedule and uniform token RNG. MLX still
    # draws the backbone noise from its own stream using the same batch shapes.
    ts = torch.linspace(1.0, 0.0, block_size + 1, device=engine.device)
    alphas = mx.array(inf.noise.alpha_t(ts).numpy())
    zero_sigma = mx.zeros((1, 1))
    cols = mx.arange(block_size)
    free_gate = tau_free > 0 and gamma_free > 0
    draft_gate = tau_draft > 0 and k_min < k_max
    draft_options = mx.array([min(k_min, block_size), min(k_max, block_size),
                              min(max_free, block_size), int(free_gate), int(draft_gate)])
    thresholds = mx.array([part for value in (tau_of, max_gap, tau_draft, tau_free, gamma_free)
                           for part in _threshold_pair(value)], dtype=mx.float32)
    initial_decision = mx.zeros((6,), dtype=mx.int32)
    generated: list[int] = []
    next_prefix: tuple[int, ...] = ()

    for block in range(first_block, last_block + 1):
        lo, hi = block * block_size, (block + 1) * block_size
        while engine.cache_len < lo:
            start = engine.cache_len
            engine.backbone(x0[:, start:start + block_size], start, zero_sigma, write=True)
            engine.cache_len += block_size
            stats.forward_passes += 1
            # Materialize long prompt prefills in pieces. The final cache fill
            # can execute with this block's first forward.
            if engine.cache_len < lo:
                mx.eval(engine.cache)

        if next_prefix:
            x0[:, lo:lo + len(next_prefix)] = mx.array(next_prefix, dtype=mx.int32)
        start = max(p_len - lo, len(next_prefix))
        end = min(end_pos - lo, block_size)
        noise = mx.array(fresh_noise(inf, (1, block_size)).numpy(), dtype=mx.int32)
        tokens = mx.where((cols >= start) & (cols < end), noise, x0[:, lo:hi])
        block_options = mx.array([start, end, inf.stop_id])

        def advance(predictions, state, previous, *, initial=False):
            return _advance(
                inputs=[*predictions, state, previous, block_options, draft_options, thresholds, alphas],
                template=[("BlockSize", block_size), ("MaxNodes", max_nodes),
                          ("Initial", initial), ("EarlyStop", early_stop)],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(4, block_size), (6,), (max_nodes, block_size), (max_nodes, 1)],
                output_dtypes=[mx.int32, mx.int32, mx.int32, mx.float32],
            )

        predictions, latent = _forward(engine, tokens, block, alphas[:1].reshape(1, 1), None)
        stats.forward_passes += 1
        state, decision, nodes, node_alphas = advance(predictions, tokens, initial_decision, initial=True)

        # When gates can change the verifier width, read only the initial
        # width and free count. Each verifier returns its own accounting and
        # the next plan in a single read.
        width = _initial_width(end - start, max_nodes, k_min=k_min, k_max=k_max, max_free=max_free,
                               free_gate=free_gate, draft_gate=draft_gate, early_stop=early_stop)
        if width == 0:
            # The only statically terminal case has one open position.
            n_free = 1
        elif width is None:
            width, n_free = decision[:2].tolist()
            stats.decision_reads += 1
            stats.decision_bytes += 2 * decision.itemsize

        while width:
            predictions, latents = _forward(engine, nodes[:width], block, node_alphas[:width], latent)
            stats.forward_passes += 1
            stats.total_tree_nodes += width
            state, decision, nodes, node_alphas = advance(predictions, state, decision)
            width, n_free, _, accepted, prior_free, prior_draft = decision.tolist()
            stats.decision_reads += 1
            stats.decision_bytes += decision.nbytes
            stats.verify_iters += 1
            stats.total_accepted += prior_free + accepted
            stats.total_free_commits += prior_free - 1
            stats.total_draft_k += prior_draft
            if width:
                latent = latents[accepted:accepted + 1]

        if n_free:
            stats.verify_iters += 1
            stats.total_accepted += n_free
            stats.total_free_commits += n_free - 1

        x0[:, lo:hi] = state[:1]
        block_output = state[0, max(p_len - lo, 0):end]
        committed = block_output.tolist()
        stats.token_reads += 1
        stats.token_bytes += block_output.nbytes
        if inf.stop_id in committed:
            generated.extend(committed[:committed.index(inf.stop_id)])
            stats.finish_reason = "stop"
            break
        generated.extend(committed)
        if on_block is not None and block < last_block:
            decision = on_block(tuple(generated))
            if not decision.continue_generation:
                stats.finish_reason = "cancelled"
                break
            next_prefix = decision.next_prefix
            if len(next_prefix) >= min(block_size, end_pos - hi) or inf.stop_id in next_prefix:
                raise ValueError("fixed prefix must leave room for sampling and cannot contain EOS")

    stats.tokens = len(generated)
    stats.elapsed_s = time.perf_counter() - t0
    return generated, stats
