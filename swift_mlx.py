"""Swift gated order-free sampling with the existing fused BF16 MLX forward."""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
import time
from collections.abc import Callable
from functools import lru_cache
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
import torch

from basil_infer.model import fresh_noise
from basil_infer.samplers import BlockDecision, HybridStats
from device_sampler import _forward

_Int = ct.c_int32
_IntPtr = ct.POINTER(_Int)
_FloatPtr = ct.POINTER(ct.c_float)
_Forward = ct.CFUNCTYPE(_Int, _IntPtr, _FloatPtr, _Int, _Int, _IntPtr, _FloatPtr, _FloatPtr)
_STATS = (
    "forward_passes", "verify_iters", "total_accepted", "total_free_commits",
    "total_draft_k", "total_tree_nodes",
)


@lru_cache
def _library():
    source = Path(__file__).with_suffix(".swift")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = Path.home() / "Library" / "Caches" / "basil-swift"
    target = cache / f"basil-swift-{digest}.dylib"
    if not target.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / target.name
            result = subprocess.run(
                ["swiftc", "-O", "-emit-library", "-o", str(output), str(source)],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(f"Failed to compile Basil's Swift sampler: {result.stderr.strip()}")
            os.replace(output, target)

    lib = ct.CDLL(str(target))
    decode = lib.basil_swift_decode_block
    decode.argtypes = [_IntPtr, *([_Int] * 8), *([ct.c_double] * 5), _Int, _FloatPtr, _IntPtr, _Forward]
    decode.restype = _Int
    return lib


@torch.no_grad()
def generate_swift(
    engine,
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
    """Use Swift for block sampling while keeping the existing MLX graph and RNG."""
    t0 = time.perf_counter()
    stats = HybridStats()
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
        raise ValueError("Swift sampling requires a positive verifier bucket")

    decode_block = _library().basil_swift_decode_block
    engine.reset_cache()
    end_pos = p_len + budget
    x0 = torch.full((1, engine.max_seq), inf.pad_id, dtype=torch.long, device=engine.device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=engine.device)
    first_block = p_len // block_size
    last_block = (end_pos - 1) // block_size
    ts = torch.linspace(1.0, 0.0, block_size + 1, device=engine.device)
    alphas = np.ascontiguousarray(inf.noise.alpha_t(ts).numpy(), dtype=np.float32)
    alphas_ptr = alphas.ctypes.data_as(_FloatPtr)
    block_stats = (_Int * len(_STATS))()
    generated: list[int] = []
    next_prefix: tuple[int, ...] = ()
    latents = None
    error = None

    @_Forward
    def forward(tokens_ptr, alpha_ptr, rows, previous_row, drawn_ptr, scores_ptr, entropy_ptr):
        nonlocal latents, error
        try:
            shape = (rows, block_size)
            tokens = mx.array(np.ctypeslib.as_array(tokens_ptr, shape=(rows * block_size,)).reshape(shape))
            alpha = mx.array(np.ctypeslib.as_array(alpha_ptr, shape=(rows,)).reshape(rows, 1))
            latent = None if previous_row < 0 else latents[previous_row:previous_row + 1]
            predictions, latents = _forward(engine, tokens, block, alpha, latent)
            mx.eval(predictions, latents)
            if previous_row < 0 and hasattr(engine, "cache_evaluated"):
                engine.cache_evaluated()
            for ptr, values in zip((drawn_ptr, scores_ptr, entropy_ptr), predictions, strict=True):
                np.copyto(np.ctypeslib.as_array(ptr, shape=(rows * block_size,)).reshape(shape), np.asarray(values))
            return 0
        except BaseException as exc:
            # ctypes cannot propagate exceptions raised inside a callback.
            error = exc
            return -1

    for block in range(first_block, last_block + 1):
        lo, hi = block * block_size, (block + 1) * block_size
        if engine.cache_len < lo:
            stats.forward_passes += engine.extend_cache(x0, lo)

        if next_prefix:
            x0[0, lo:lo + len(next_prefix)] = torch.tensor(next_prefix, dtype=torch.long, device=engine.device)
        output_start = max(p_len - lo, 0)
        start = max(output_start, len(next_prefix))
        end = min(end_pos - lo, block_size)
        tokens = np.full(block_size, inf.pad_id, dtype=np.int32)
        source = x0[0, lo:hi].numpy()
        tokens[:len(source)] = source
        noise = fresh_noise(inf, (1, block_size)).numpy()[0]
        tokens[start:end] = noise[start:end]

        status = decode_block(
            tokens.ctypes.data_as(_IntPtr), block_size, start, end, inf.stop_id,
            max_nodes, min(k_min, block_size), min(k_max, block_size), min(max_free, block_size),
            tau_of, max_gap, tau_draft, gamma_free, tau_free, early_stop,
            alphas_ptr, block_stats, forward,
        )
        if error is not None:
            raise error
        if status:
            raise RuntimeError(f"Swift sampler failed with status {status}")
        for field, count in zip(_STATS, block_stats, strict=True):
            setattr(stats, field, getattr(stats, field) + count)

        x0[0, lo:hi] = torch.from_numpy(tokens[:len(source)])
        committed = tokens[output_start:end].tolist()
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
