"""Hybrid prefill and compiled decode checks, with cached-checkpoint smoke tests."""

import os
import unittest
from unittest.mock import patch

import mlx.core as mx
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from basil_mlx import CHECKPOINTS
from compiled_mlx import transformer
from hybrid_mlx import HybridEngine
from parallel_prefill import compare_cache, fixed_noise


class RecordingHybrid(HybridEngine):
    """Exercise chunk scheduling and rollback without loading model weights."""

    def __init__(self):
        self.B_sz = 32
        self.max_seq = 512
        self.mask_bytes = 64 * 1024
        self.schedule = [(0, 0)]
        self.chunks = []
        self.fail_at = None
        self.reset_cache()

    def backbone(self, tokens, offset, sigma, latent=None, write=False):
        self.cache[0] = (tokens, tokens)
        self.chunks.append((offset, self._prefill_mask.shape, self._prefill_mask.nbytes))
        if self.fail_at == offset:
            raise RuntimeError("interrupted prefill")


class HybridPrefillTests(unittest.TestCase):
    def test_checkpoint_is_forwarded(self):
        checkpoint = CHECKPOINTS["tsd"]
        with (
            patch("basil_mlx.snapshot_download", side_effect=LocalEntryNotFoundError("offline")) as download,
            self.assertRaisesRegex(RuntimeError, checkpoint.revision),
        ):
            HybridEngine(checkpoint="tsd")
        self.assertEqual(download.call_args.args, (checkpoint.repo_id,))
        self.assertEqual(download.call_args.kwargs["revision"], checkpoint.revision)

    def test_mask_budget_and_partial_chunk(self):
        engine = RecordingHybrid()
        tokens = torch.zeros((1, 320), dtype=torch.long)

        self.assertEqual(engine.extend_cache(tokens, 320), 2)
        self.assertEqual(engine.extend_cache(tokens, 320), 0)
        self.assertEqual(engine.cache_len, 320)
        self.assertEqual(
            engine.chunks, [(0, (192, 192), 192 * 192), (192, (128, 320), 128 * 320)]
        )
        self.assertTrue(all(nbytes <= engine.mask_bytes for _, _, nbytes in engine.chunks))
        self.assertIsNone(engine._prefill_mask)
        engine.reset_cache()
        self.assertEqual(engine.cache_len, 0)
        self.assertEqual(engine.cache, [None])
        self.assertIsNone(engine._prefill_mask)

    def test_invalid_short_target_leaves_the_cache_empty(self):
        engine = RecordingHybrid()
        tokens = torch.zeros((1, 32), dtype=torch.long)
        for target in (31, 64):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "complete block"):
                engine.extend_cache(tokens, target)
        self.assertEqual(engine.chunks, [])
        self.assertEqual(engine.cache_len, 0)

    def test_failed_chunk_can_be_retried(self):
        engine = RecordingHybrid()
        tokens = torch.arange(512)[None, :]
        engine.fail_at = 128

        with self.assertRaisesRegex(RuntimeError, "interrupted prefill"):
            engine.extend_cache(tokens, 512)
        self.assertEqual(engine.cache_len, 128)
        self.assertEqual(engine.cache[0][0].tolist(), [list(range(128))])
        self.assertIsNone(engine._prefill_mask)

        engine.fail_at = None
        self.assertEqual(engine.extend_cache(tokens, 512), 3)
        self.assertEqual(engine.cache_len, 512)


@unittest.skipUnless(os.environ.get("HF_HUB_OFFLINE") == "1", "Requires the cached base checkpoint")
class HybridInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = HybridEngine()

    def setUp(self):
        self.engine.reset_cache()
        self.addCleanup(self.engine.reset_cache)

    def tokens(self, length):
        return torch.randint(
            self.engine.inf.vocab_size, (1, length), generator=torch.Generator().manual_seed(101)
        )

    def test_short_prefill_and_decode_use_the_compiled_transformer(self):
        engine = self.engine
        length = engine.min_parallel_tokens - engine.B_sz
        tokens = self.tokens(length + engine.B_sz)
        blocks = length // engine.B_sz
        alpha = engine.inf.noise.alpha_t(torch.ones(1, 1))
        with (
            patch.object(engine, "_make_mask", side_effect=AssertionError("unexpected prefill mask")),
            patch("compiled_mlx.transformer", wraps=transformer) as compiled,
        ):
            self.assertEqual(engine.extend_cache(tokens, length), blocks)
            self.assertEqual(compiled.call_count, blocks * len(engine.schedule))
            top, confidence, entropy, latent = engine.forward_block(tokens[:, length:], blocks, alpha, None)
            self.assertEqual(compiled.call_count, (blocks + 1) * len(engine.schedule))
        self.assertEqual(top.shape, (1, engine.B_sz))
        self.assertTrue(torch.isfinite(confidence).all() and torch.isfinite(entropy).all())
        self.assertIsInstance(latent, mx.array)
        self.assertEqual(engine.cache_len, length)

    def test_masked_chunk_preserves_earlier_blocks_when_future_tokens_change(self):
        engine = self.engine
        start = engine.B_sz
        end = start + engine.chunk_tokens
        length = end + engine.B_sz
        tokens = self.tokens(length)
        changed = tokens.clone()
        changed[:, end - engine.B_sz:end] = (changed[:, end - engine.B_sz:end] + 1) % engine.inf.vocab_size
        noise = mx.random.normal((1, length, engine.hidden_size), dtype=mx.bfloat16)
        mx.eval(noise)

        earlier = []
        for batch in (tokens, changed):
            engine.reset_cache()
            with fixed_noise(noise), patch.object(engine, "_make_mask", wraps=engine._make_mask) as mask:
                self.assertEqual(engine.extend_cache(batch, start), 1)
                self.assertEqual(engine.extend_cache(batch, length), 2)
                mask.assert_called_once_with(start, end)
            self.assertEqual(engine.cache_len, length)
            self.assertTrue(all(tensor.shape[2] == length for pair in engine.cache for tensor in pair))
            self.assertIsNone(engine._prefill_mask)
            earlier.append([
                tuple(tensor[:, :, :end - engine.B_sz] for tensor in pair) for pair in engine.cache
            ])
        errors = compare_cache(*earlier)
        self.assertEqual(errors["key"]["max_abs"], 0)
        self.assertEqual(errors["value"]["max_abs"], 0)


if __name__ == "__main__":
    unittest.main()
