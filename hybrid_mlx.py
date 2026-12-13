"""Compiled BF16 inference with block-masked parallel prompt prefill."""

from basil_mlx import MLXEngine
from fast_mlx import FastEngine
from parallel_prefill import ParallelPrefillEngine


class HybridEngine(ParallelPrefillEngine, FastEngine):
    """Use one cache for eager masked prefill and compiled single-block passes."""

    min_parallel_tokens = 256

    def rotary(self, offset, length, dtype):
        if self._prefill_mask is not None:
            return MLXEngine.rotary(self, offset, length, dtype)
        return super().rotary(offset, length, dtype)

    def transform(self, slot, prefix, x, mods, rotate, write):
        # The eager block calls the mask-aware attention hook. Rotary must
        # return the matching callable for those same masked passes.
        if self._prefill_mask is not None:
            return MLXEngine.transform(self, slot, prefix, x, mods, rotate, write)
        return super().transform(slot, prefix, x, mods, rotate, write)
