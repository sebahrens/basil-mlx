"""Run the pinned TSD parity matrix independently of the base checkpoint."""

import os
import unittest

import mlx.core as mx
import numpy as np
import torch

import test_parity
from basil_infer.model import X0KVCache


@unittest.skipUnless(os.environ.get("HF_HUB_OFFLINE") == "1", "Requires the pinned TSD snapshot cached")
class TSDParity(test_parity.CachedBlockParity):
    checkpoint = "tsd"

    def checked_prefix(self):
        prompt = "Count the words in this sentence: " + "the sky is blue today " * 11
        for think in (True, False):
            tokens = self.engine.inf.build_prompt(prompt, reserve=32, think=think)
            self.assertEqual(tokens, self.reference.build_prompt(prompt, reserve=32, think=think))
            self.assertEqual(len(tokens) % self.engine.B_sz, 0)
        self.assertEqual(len(tokens), 96)
        return torch.tensor([tokens])

    def check_cache(self, cache):
        self.assertEqual(self.engine.cache_len, cache.length)
        if not cache.length:
            self.assertTrue(all(pair is None for pair in self.engine.cache))
            return
        self.assertEqual(len(self.engine.cache), len(cache.slots))
        # Clean slots reached 0.035 RMS and 0.711 max absolute error.
        for slot, (actual, expected) in enumerate(zip(self.engine.cache, cache.slots, strict=True)):
            for name, mx_tensor, torch_tensor in zip(("key", "value"), actual, expected, strict=True):
                actual_tensor = torch.from_numpy(np.array(mx_tensor.astype(mx.float32)))
                self.assert_error(f"cache slot {slot} {name}", actual_tensor, torch_tensor.float(),
                                  max_abs=0.9, rms=0.045)

    def compare_outputs(self, actual, expected):
        logits, top, confidence, entropy, latent = actual
        ref_logits, ref_top, ref_confidence, ref_entropy, ref_latent = expected
        # Observed largest RMS errors were 0.320 (logits), 0.016 (confidence),
        # 0.166 (entropy) and 0.597 (latent) across the twelve BF16 scenarios.
        self.assert_error("logits", logits, ref_logits, max_abs=4.5, rms=0.38)
        self.assert_error("confidence", confidence, ref_confidence, max_abs=0.12, rms=0.022)
        self.assert_error("entropy", entropy, ref_entropy, max_abs=1.0, rms=0.2)
        self.assert_error("latent", latent, ref_latent, max_abs=40.0, rms=0.75)
        self.assertTrue(torch.equal(top.long(), logits.argmax(dim=-1)))
        self.assertGreaterEqual((top == ref_top).float().mean().item(), 0.8)
        # The 65 differing top decisions in the measured run had a Torch
        # top-logit gap of at most 0.375. Reject confident disagreements.
        ref_at_mlx_top = ref_logits.gather(-1, top.long().unsqueeze(-1)).squeeze(-1)
        top_gap = ref_logits.amax(dim=-1) - ref_at_mlx_top
        self.assertLessEqual(top_gap.max().item(), 0.45)

    @torch.inference_mode()
    def test_cached_blocks(self):
        block = self.engine.B_sz
        prefix_tokens = self.checked_prefix()
        tokens = torch.randint(0, self.reference.vocab_size, (1, block),
                               generator=self.generator).repeat(4, 1)
        for row in range(1, 4):
            tokens[row, :row] = prefix_tokens[0, -block:-block + row]
        alpha = self.reference.noise.alpha_t(torch.tensor([[0.25], [0.28], [0.31], [0.34]]))

        cache = X0KVCache()
        for prefix in (0, 32, 96):
            while cache.length < prefix:
                target = cache.length + block
                noise = self.noise(1)
                with self.torch_noise(noise):
                    self.reference.extend_x0_cache(prefix_tokens, target, cache)
                with self.mlx_noise(noise):
                    self.assertEqual(self.engine.extend_cache(prefix_tokens, target), 1)
            self.check_cache(cache)
            index = prefix // block
            for rows in (1, 4):
                latent = None
                for latent_on in (False, True):
                    with self.subTest(prefix=prefix, rows=rows, latent=latent_on):
                        noise = self.noise(rows)
                        expected = self.torch_forward(tokens[:rows], index, alpha[:rows], latent, cache, noise)
                        actual = self.mlx_forward(tokens[:rows], index, alpha[:rows], latent, noise)
                        self.compare_outputs(actual, expected)
                        # Feed both engines the same selected draft latent on the next pass.
                        chosen = rows // 2
                        latent = expected[-1][chosen:chosen + 1].bfloat16()

        first, second = (self.engine.schedule.index((2, iteration)) for iteration in (0, 1))
        self.engine.cache[first], self.engine.cache[second] = (
            self.engine.cache[second], self.engine.cache[first]
        )
        with self.assertRaisesRegex(AssertionError, "key RMS error"):
            self.check_cache(cache)


if __name__ == "__main__":
    unittest.main()
