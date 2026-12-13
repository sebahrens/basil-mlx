"""Compare on-device verifier state with the original Float32 host bridge."""
from pathlib import Path

import mlx.core as mx
import torch

from basil_infer.samplers import _select_latent
from basil_mlx import MLXEngine
from compare_mlx import compare, smoke_cases


class NativeEngine(MLXEngine):
    native_latent = True


if __name__ == "__main__":
    rows = mx.arange(12 * 32 * 4).reshape(12, 32, 4)
    for index in (0, 3, 11):
        selected = _select_latent(None, rows, index)
        assert mx.array_equal(selected, rows[index:index + 1]).item()
        buf = torch.empty((1, 32, 4))
        assert torch.equal(_select_latent(buf, torch.tensor(rows.tolist()), index),
                           torch.tensor(selected.tolist()))
    results = compare({"host": (MLXEngine(), "gated_of"), "native": (NativeEngine(), "gated_of")},
                      smoke_cases(), Path(__file__).with_suffix(".jsonl"), seeds=(42, 43))
    for host, native in zip(results["host"], results["native"]):
        assert host["answer"] == native["answer"]
        assert host["passes"] == native["passes"]
    # Each verifier row was returned as float32, each verifier call received
    # one selected row as float32. Count just verifier outputs as a lower bound.
    print("Avoided verifier output bytes", sum(r["nodes"] for r in results["host"]) * 32 * 2048 * 4)
