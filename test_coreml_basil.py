"""Cache tests and optional pinned-checkpoint validation for the Core ML runner."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from basil_infer import generate
from basil_infer.model import BasilConfig
from coreml_basil import CoreMLEngine


class RecordingCoreML(CoreMLEngine):
    def __init__(self):
        self.config = BasilConfig(vocab_size=64, dim=8, n_heads=2, block_size=4)
        self.B_sz = self.config.block_size
        self.hidden_size = self.config.dim
        self._hidden_shape = (1, self.B_sz, self.hidden_size)
        self._head_dim = self.hidden_size // self.config.n_heads
        self.prefix_capacity = 8
        self.max_seq = self.prefix_capacity + self.B_sz
        self.schedule = [(0, None), (1, None)]
        self._empty_kv = np.zeros((1, 2, self.prefix_capacity, self._head_dim), dtype=np.float16)
        self.calls = []
        self.reset_cache()

    def _run_row(self, tokens, offset, sigma, latent, *, collect_kv=False, generator=None):
        self.calls.append((offset, self.cache_len, sigma, latent, generator))
        if not collect_kv:
            h = np.broadcast_to(tokens[..., None], (1, self.B_sz, self.hidden_size))
            c = np.zeros((1, 1, self.config.cond_dim), dtype=np.float16)
            return h, c, []
        slots = []
        for slot, _ in enumerate(self.schedule):
            k = np.broadcast_to(tokens[:, None, :, None] + slot, (1, 2, self.B_sz, self._head_dim))
            slots.append((k.astype(np.float16), -k.astype(np.float16)))
        return None, None, slots

    def _model(self, component):
        assert component == "output"

        class Output:
            def predict(self, inputs):
                logits = np.zeros((1, 4, 64), dtype=np.float16)
                ids = inputs["hidden"][..., 0, None].astype(np.int32)
                np.put_along_axis(logits, ids, 4, axis=-1)
                return {"logits": logits}

        return Output()


class CoreMLCacheTests(unittest.TestCase):
    def test_prefill_extends_cache_by_complete_blocks_in_slot_order(self):
        engine = RecordingCoreML()
        x0 = torch.arange(12)[None]
        self.assertEqual(engine.extend_cache(x0, 8), 2)
        self.assertEqual(engine.extend_cache(x0, 8), 0)
        self.assertEqual([(offset, cached) for offset, cached, *_ in engine.calls], [(0, 0), (4, 4)])
        for slot, (k, v) in enumerate(engine.cache):
            np.testing.assert_equal(k[0, 0, :, 0], np.arange(8) + slot)
            np.testing.assert_equal(k, -v)
        with self.assertRaisesRegex(ValueError, "complete clean blocks"):
            engine.extend_cache(x0, 12)
        self.assertEqual(engine.cache_len, 8)

    def test_prediction_inputs_own_contiguous_numpy_storage(self):
        engine = RecordingCoreML()
        tokens = torch.arange(8, dtype=torch.int32).reshape(2, 4).numpy()[1:]
        latent = np.ones((1, 4, 8), dtype=np.float16)[..., ::2]
        with patch.object(engine, "_model") as model:
            engine._predict("stem", {"tokens": tokens, "latent": latent})

        args = model.return_value.predict.call_args.args[0]
        self.assertEqual(args["tokens"].dtype, np.int32)
        self.assertEqual(args["latent"].dtype, np.float32)
        for name, original in (("tokens", tokens), ("latent", latent)):
            array = args[name]
            self.assertIsNone(array.base)
            self.assertTrue(array.flags.owndata and array.flags.c_contiguous)
            np.testing.assert_equal(array, original)

    def test_prefill_can_retry_after_a_failed_block(self):
        engine = RecordingCoreML()
        x0 = torch.arange(8)[None]
        run_row = engine._run_row
        outcomes = [run_row(x0[:, :4].numpy(), 0, 0.0, None, collect_kv=True), RuntimeError("prediction failed")]
        engine.calls.clear()
        with patch.object(engine, "_run_row", side_effect=outcomes), self.assertRaisesRegex(RuntimeError, "failed"):
            engine.extend_cache(x0, 8)
        self.assertEqual(engine.cache_len, 4)
        self.assertEqual(engine.extend_cache(x0, 8), 1)
        np.testing.assert_equal(engine.cache[0][0][0, 0, :, 0], np.arange(8))

    def test_cache_transfer_rejects_invalid_slots_before_replacing_live_prefix(self):
        engine = RecordingCoreML()
        engine.extend_cache(torch.arange(8)[None], 4)
        k, v = engine.cache[0]
        with self.assertRaisesRegex(ValueError, "dtype float16"):
            engine.load_cache([(k, v), (k, v.astype(np.float32))])
        self.assertEqual(engine.cache_len, 4)
        np.testing.assert_equal(engine.cache[0][0], k)
        engine.load_cache([(k, v), (k, v)])
        np.testing.assert_equal(engine.cache[1][0], k)
        engine.reset_cache()
        self.assertEqual(engine.cache, [None, None])

    def test_draft_offset_and_rng_are_forwarded_separately_from_prefix_length(self):
        engine = RecordingCoreML()
        inputs = torch.arange(8).reshape(2, 4)
        latent = torch.full((1, 4, 8), 2, dtype=torch.float32)
        rng = torch.Generator().manual_seed(43)
        with self.assertRaisesRegex(ValueError, "clean tokens for block"):
            engine.forward_logits(inputs, 1, 0.5, latent)
        logits, next_latent = engine.forward_logits(
            inputs, 1, [0.5, 0.25], latent, allow_partial_prefix=True, generator=rng,
        )
        self.assertEqual(engine.cache_len, 0)
        self.assertEqual(next_latent.shape, (2, 4, 8))
        self.assertEqual(logits.argmax(dim=-1).tolist(), inputs.tolist())
        self.assertEqual([(offset, cached) for offset, cached, *_ in engine.calls], [(4, 0), (4, 0)])
        self.assertEqual([call[2] for call in engine.calls], (-torch.tensor([0.5, 0.25]).log()).tolist())
        self.assertTrue(all(call[3].shape == (1, 4, 8) and call[4] is rng for call in engine.calls))
        before = torch.get_rng_state()
        engine.sample_recurrent_noise((1, 4, 8), generator=rng)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))


@unittest.skipUnless(os.environ.get("BASIL_TEST_COREML") == "1", "Requires Core ML and the pinned checkpoint")
class CoreMLCheckpointTests(unittest.TestCase):
    def test_prefill_then_decode_and_report_placement(self):
        engine = CoreMLEngine()
        x0 = torch.arange(2 * engine.B_sz)[None]
        self.assertEqual(engine.extend_cache(x0, engine.B_sz), 1)
        for pair in engine.cache:
            for array in pair:
                self.assertEqual(array.shape, (1, 32, 32, 64))
                self.assertEqual(array.dtype, np.float16)
                self.assertTrue(np.isfinite(array).all())
        top, confidence, entropy, latent = engine.forward_block(x0[:, engine.B_sz:], 1, torch.tensor(0.5), None)
        self.assertEqual(top.shape, (1, engine.B_sz))
        self.assertTrue(torch.isfinite(confidence).all() and torch.all(confidence > 0))
        self.assertTrue(torch.isfinite(entropy).all())
        self.assertEqual(latent.shape, (1, engine.B_sz, engine.hidden_size))
        self.assertTrue(torch.isfinite(latent).all())
        rows = x0[:, engine.B_sz:].expand(2, -1)
        logits, latent = engine.forward_logits(rows, 1, torch.tensor([0.5, 0.7]), latent)
        self.assertEqual(logits.shape, (2, engine.B_sz, engine.config.vocab_size))
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(latent).all())
        report = engine.placement_report()
        self.assertEqual(report["compute_units"], "CPU_AND_NE")
        layers = [plan for name, plan in report["models"].items() if name.startswith("layer-")]
        self.assertEqual(len(layers), 14)
        self.assertTrue(all("GPU" not in plan["preferred_ops"] for plan in layers))
        self.assertTrue(all(plan["preferred_ops"].get("ANE", 0) for plan in layers))

        torch.manual_seed(42)
        text, stats = generate(engine, "What is 2+2?", max_new_tokens=4, think=False)
        self.assertIsInstance(text, str)
        self.assertGreater(stats.forward_passes, 0)
        self.assertIn(stats.finish_reason, ("length", "stop"))


if __name__ == "__main__":
    unittest.main()
