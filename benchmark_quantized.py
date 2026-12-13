"""Measure isolated MLX memory, then interleave warm quantized and BF16 trials."""
import gc
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import torch

from basil_infer import generate
from basil_mlx import MLXEngine
from benchmark_quality import EXPANDED_CASES
from compare_mlx import compare
from quantized_mlx import QuantizedEngine


def build(bits):
    return QuantizedEngine(bits) if bits else MLXEngine()


def footprint(bits):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    start = perf_counter()
    engine = build(bits)
    mx.synchronize()
    load = perf_counter() - start
    if bits:
        assert len(engine.packed) == 56 and engine.w["output.weight"].dtype == mx.bfloat16
    loaded = mx.get_active_memory()
    load_peak = mx.get_peak_memory()
    mx.reset_peak_memory()
    torch.manual_seed(42)
    mx.random.seed(42)
    answer, _ = generate(engine, EXPANDED_CASES[1].input, max_new_tokens=128, think=False)
    mx.synchronize()
    return dict(load_seconds=load, pack_seconds=getattr(engine, "pack_seconds", 0),
                loaded_bytes=loaded, load_peak_bytes=load_peak,
                request_peak_bytes=mx.get_peak_memory(), answer=answer)


if __name__ == "__main__":
    variants = {"bf16": None, "int8": 8, "int4": 4}
    memory = {name: footprint(bits) for name, bits in variants.items()}
    print(memory)
    Path(__file__).with_suffix(".json").write_text(json.dumps(memory, indent=2) + "\n")
    compare({name: (build(bits), "gated_of") for name, bits in variants.items()},
            EXPANDED_CASES, Path(__file__).with_suffix(".jsonl"))
