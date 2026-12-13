"""Opt-in Metal logit reduction and paired MLX decoder benchmark."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from basil_mlx import MLXEngine
from compare_mlx import compare, smoke_cases


TILE_WIDTH = 1024
SIMD_WIDTH = 32

reduce_tiles = mx.fast.metal_kernel(
    name="basil_reduce_logit_tiles",
    input_names=["logits"],
    output_names=["peak", "total", "weighted", "index"],
    source="""
    uint tile = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    uint start = (tile % TilesPerRow) * TileWidth;
    uint end = min(start + TileWidth, uint(Width));
    uint row_offset = (tile / TilesPerRow) * Width;
    float local_peak = -INFINITY;
    uint first = Width;
    for (uint col = start + lane; col < end; col += 32) {
        float logit = float(logits[row_offset + col]);
        if (logit > local_peak) {
            local_peak = logit;
            first = col;
        }
    }
    float tile_peak = simd_max(local_peak);
    uint tile_first = simd_min(local_peak == tile_peak ? first : uint(Width));
    float sum = 0;
    float moment = 0;
    for (uint col = start + lane; col < end; col += 32) {
        float delta = float(logits[row_offset + col]) - tile_peak;
        // A difference of finite BF16 logits can overflow in FP32. Its
        // zero exponential contributes zero to the first moment.
        float mass = exp(delta);
        sum += mass;
        if (mass > 0) {
            moment += mass * delta;
        }
    }
    sum = simd_sum(sum);
    moment = simd_sum(moment);
    if (lane == 0) {
        peak[tile] = tile_peak;
        total[tile] = sum;
        weighted[tile] = moment;
        index[tile] = tile_first;
    }
    """,
)


def reduce_logits(logits):
    """Return first argmax, top-token probability and entropy for finite logits."""
    width = logits.shape[-1]
    tiles = (width + TILE_WIDTH - 1) // TILE_WIDTH
    tile_shape = (*logits.shape[:-1], tiles)
    peak, total, weighted, index = reduce_tiles(
        inputs=[logits],
        template=[("Width", width), ("TilesPerRow", tiles), ("TileWidth", TILE_WIDTH)],
        grid=(logits.size // width * tiles * SIMD_WIDTH, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[tile_shape] * 4,
        output_dtypes=[mx.float32] * 3 + [mx.int32],
    )
    # Change each tile's reference from its local maximum to the row maximum.
    delta = peak - mx.max(peak, axis=-1, keepdims=True)
    scale = mx.exp(delta)
    mass = mx.sum(scale * total, axis=-1)
    moment = mx.sum(mx.where(scale > 0, scale * (weighted + delta * total), 0), axis=-1)
    first = mx.min(mx.where(delta == 0, index, width), axis=-1)
    return first, 1 / mass, mx.log(mass) - moment / mass


class MetalReductionEngine(MLXEngine):
    def reduce_logits(self, logits):
        return reduce_logits(logits)


def verify():
    """Exercise ties within and across tiles, offset invariance and tail tiles."""
    rng = np.random.default_rng(42)
    for width in (1, 31, 1024, 1025, 8193, 65536):
        rows = rng.normal(0, 5, (2, 32, width)).astype(np.float32)
        rows[0, 0] = 1000
        rows[0, 1] = -1000
        rows[0, 1, [min(5, width - 1), min(37, width - 1), width - 1]] = 1000
        rows[0, 2] = -3e38
        rows[0, 2, [min(7, width - 1), width - 1]] = 3e38
        rows[0, 3] = 3e38
        rows[0, 4, -1] = 1000
        x = mx.array(rows).astype(mx.bfloat16)
        actual = tuple(np.array(value) for value in reduce_logits(x))

        fp32 = np.array(x.astype(mx.float32))
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = fp32 - fp32.max(axis=-1, keepdims=True)
            weights = np.exp(shifted)
            weighted = np.where(weights > 0, weights * shifted, 0).sum(axis=-1)
        mass = weights.sum(axis=-1)
        expected = fp32.argmax(axis=-1), 1 / mass, np.log(mass) - weighted / mass
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(actual[2], expected[2], atol=3e-5, rtol=2e-6)
        print(f"Verified vocabulary width {width}", flush=True)


def measure_reducers(output):
    eager = MLXEngine.reduce_logits
    reducers = {"base": lambda x: eager(None, x), "metal": reduce_logits}
    mx.random.seed(42)
    with Path(output).open("w") as stream:
        for batch in (1, 4, 8, 12):
            x = (mx.random.normal((batch, 32, 65536)) * 5).astype(mx.bfloat16)
            mx.eval(x)
            for reduce in reducers.values():
                mx.eval(reduce(x))
            measurements = {name: [] for name in reducers}
            names = list(reducers)
            for repeat in range(12):
                first = repeat % len(names)
                for name in names[first:] + names[:first]:
                    mx.synchronize()
                    active = mx.get_active_memory()
                    mx.reset_peak_memory()
                    start = perf_counter()
                    mx.eval(reducers[name](x))
                    mx.synchronize()
                    elapsed_ms = (perf_counter() - start) * 1000
                    peak_delta = mx.get_peak_memory() - active
                    measurements[name].append((elapsed_ms, peak_delta))
            for name, runs in measurements.items():
                report = dict(variant=name, batch=batch, rows=batch * 32, vocab=65536,
                              trials=len(runs), median_ms=median(ms for ms, _ in runs),
                              peak_extra_bytes=max(peak for _, peak in runs))
                print(json.dumps(report), file=stream, flush=True)
                print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--reducers-only", action="store_true")
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    verify()
    measure_reducers(args.output_dir / "metal_reduction_micro.jsonl")
    if not args.reducers_only:
        compare({"base": (MLXEngine(), "gated_of"), "metal": (MetalReductionEngine(), "gated_of")},
                smoke_cases(), args.output_dir / "metal_reduction_decode.jsonl",
                seeds=(42, 43, 44, 45))


if __name__ == "__main__":
    main()
