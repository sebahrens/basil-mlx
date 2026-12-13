"""Core ML prompt prefill with a one-time KV transfer to MLX FastEngine."""

from types import MappingProxyType

import mlx.core as mx
import numpy as np

from fast_mlx import FastEngine


class AnePrefillEngine(FastEngine):
    """Prefill the initial complete prompt blocks through Core ML CPU_AND_NE.

    The samplers submit that prefix in a single cache extension after reset.
    Core ML processes up to its compiled prefix capacity. FastEngine handles
    any remaining prompt blocks, decode, and subsequent cache writes.
    """

    device_placement = MappingProxyType({
        "prompt_prefill": "Core ML CPU_AND_NE",
        "prefill_noise": "MLX RNG",
        "kv_transfer": "Core ML FP16 to MLX BF16",
        "prompt_beyond_coreml_capacity": "MLX GPU",
        "decode": "MLX GPU",
        "decode_cache_writes": "MLX GPU",
        "sampler": "CPU",
    })

    def __init__(self, *, checkpoint="base", cache_dir=None):
        super().__init__(checkpoint=checkpoint)
        self._coreml_cache_dir = cache_dir
        self._coreml = None

    def reset_cache(self):
        super().reset_cache()
        self._prefill_finished = False

    @staticmethod
    def _sample_recurrent_noise(shape):
        # Advance the same random stream as the compiled MLX backbone. Core ML
        # applies the checkpoint's recurrent-noise scale in its own precision.
        noise = mx.random.normal(shape, dtype=mx.bfloat16)
        return np.array(noise.astype(mx.float16))

    def _prefill_backend(self):
        if self._coreml is None:
            from coreml_basil import CoreMLEngine

            engine = CoreMLEngine(
                checkpoint=self.checkpoint.name, cache_dir=self._coreml_cache_dir,
                compute_units="CPU_AND_NE",
            )
            if tuple(engine.schedule) != tuple(self.schedule):
                raise RuntimeError("Core ML and MLX checkpoint schedules differ")
            engine.sample_recurrent_noise = self._sample_recurrent_noise
            self._coreml = engine
        return self._coreml

    def placement_report(self):
        """Return the requested device split and the Core ML prefill compute plan."""
        return {
            "device_placement": dict(self.device_placement),
            "coreml": self._prefill_backend().placement_report(include_output=False),
        }

    def _bridge_cache(self, coreml, target_len):
        template = self.empty_cache[0]
        expected = (*template.shape[:2], target_len, template.shape[3])
        source = coreml.cache
        if coreml.cache_len != target_len or len(source) != len(self.schedule):
            raise RuntimeError("Core ML prefill returned an incomplete cache")
        cache = []
        for slot, pair in enumerate(source):
            if pair is None or len(pair) != 2 or any(
                tensor.shape != expected or tensor.dtype != np.float16 for tensor in pair
            ):
                raise RuntimeError(f"Invalid Core ML KV cache at execution slot {slot}")
            cache.append(tuple(mx.array(tensor).astype(template.dtype) for tensor in pair))
        mx.eval(cache)
        return cache

    def extend_cache(self, x0, target_len):
        if target_len <= self.cache_len:
            return 0
        if (
            target_len % self.B_sz or target_len > self.max_seq
            or x0.ndim != 2 or x0.shape[0] != 1 or target_len > x0.shape[1]
        ):
            raise ValueError("cache extension needs complete clean blocks within the context limit")
        if self._prefill_finished:
            return super().extend_cache(x0, target_len)

        coreml = self._prefill_backend()
        coreml_len = min(target_len, coreml.prefix_capacity)
        try:
            passes = coreml.extend_cache(x0[:, :coreml_len], coreml_len)
            cache = self._bridge_cache(coreml, coreml_len)
        finally:
            coreml.reset_cache()
        self.cache = cache
        self.cache_len = coreml_len
        self._prefill_finished = True
        if coreml_len < target_len:
            passes += super().extend_cache(x0, target_len)
        return passes

    def forward_block(self, tokens, index, alpha, latent):
        result = super().forward_block(tokens, index, alpha, latent)
        # A prompt shorter than one block starts decoding with an empty cache.
        self._prefill_finished = True
        return result
