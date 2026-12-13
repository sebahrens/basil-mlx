"""Opt-in scheduling for MLX's clean block cache writes and noisy forwards."""

import mlx.core as mx

from deep_fused_mlx import DeepFusedEngine
from fused_mlx import FusedEngine


class ScheduleMixin:
    """Chain ordinary MLX cache writes into the next forward as graph inputs.

    Place this before an engine using MLXEngine's block prefill and forward.
    """

    _max_pending_blocks = 4

    def reset_cache(self):
        super().reset_cache()
        self._pending_cache_blocks = 0

    def extend_cache(self, x0, target_len):
        count = 0
        while self.cache_len < target_len:
            # Bound the size of the lazy graph during longer prompt prefills.
            if self._pending_cache_blocks >= self._max_pending_blocks:
                mx.eval(self.cache)
                self._pending_cache_blocks = 0
            start = self.cache_len
            tokens = mx.array(x0[:, start:start + self.B_sz].numpy())
            self.backbone(tokens, start, mx.zeros((1, 1)), write=True)
            self.cache_len += self.B_sz
            self._pending_cache_blocks += 1
            count += 1
        return count

    def forward_block(self, tokens, index, alpha, latent):
        # The noisy forward reads each slot and materializes the pending writes
        # when it evaluates the host predictions and recurrent latent.
        result = super().forward_block(tokens, index, alpha, latent)
        self.cache_evaluated()
        return result

    def cache_evaluated(self):
        self._pending_cache_blocks = 0


class ScheduledEngine(ScheduleMixin, FusedEngine):
    """Fused BF16 transformer with scheduled cache writes."""

    def __init__(self, *, checkpoint="base"):
        super().__init__(checkpoint=checkpoint, fuse_adaln=True)


class ScheduledDeepEngine(ScheduleMixin, DeepFusedEngine):
    """Combine bounded cache scheduling with the BF16 residual and GELU kernels."""
