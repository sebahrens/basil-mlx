"""Opt-in compiled BF16 inference with on-device latents and Metal reduction."""
from pathlib import Path

from basil_mlx import MLXEngine
from compiled_mlx import CompiledEngine
from metal_reduction import reduce_logits


class FastEngine(CompiledEngine):
    native_latent = True
    reduce_logits = staticmethod(reduce_logits)

    def __init__(self, *, checkpoint="base"):
        super().__init__(checkpoint=checkpoint)


if __name__ == "__main__":
    from benchmark_quality import EXPANDED_CASES
    from compare_mlx import compare

    compare({"baseline": (MLXEngine(), "gated_of"), "fast": (FastEngine(), "gated_of")},
            EXPANDED_CASES, Path(__file__).with_suffix(".jsonl"), seeds=(42, 43))
