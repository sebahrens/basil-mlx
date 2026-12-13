"""Exercise continuous refill, row-local state, and ragged MLX cache packing."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import torch

from continuous_mlx import ContinuousEngine, ContinuousRequest, generate_requests
from quality_batch import BatchEngine


class ControlledEngine:
    B_sz = 4
    max_seq = 32
    buckets = (1, 4)
    inf = SimpleNamespace(vocab_size=10000, stop_id=0, pad_id=1,
                          noise=SimpleNamespace(alpha_t=lambda values: values))

    def __init__(self, requests, endings):
        self.requests = tuple(requests)
        self.endings = endings

    def reset_cache(self):
        self.writes = []
        self.predictions = []
        self.draws = {}
        self.keys = {}
        for index, request in enumerate(self.requests):
            self.draws[index] = torch.Generator().manual_seed(request.seed)
            self.keys[index, False] = mx.random.split(mx.random.key(request.seed))[1]
            self.keys[index, True] = mx.random.split(mx.random.key(request.prefix_seed))[0]

    def make_noise(self, count, key):
        return mx.broadcast_to(key, (count, 2))

    def _check_noise(self, index, prefix, actual):
        key = (index, prefix)
        self.keys[key], expected = mx.random.split(self.keys[key])
        if actual.tolist() != expected.tolist():
            raise AssertionError("used a different request's recurrent draw")

    def _check_owner(self, owner):
        request = self.requests[owner.index]
        if owner.prompt.tolist() != request.prompt_ids:
            raise AssertionError("used a different request's prompt")
        if owner.cache != ((owner.index, owner.block) if owner.block else ()):
            raise AssertionError("used a different request's cache or block position")
        return request.seed

    def write_active(self, tokens, active, noise):
        writes = []
        for row, owner in enumerate(active):
            seed = self._check_owner(owner)
            prefix = owner.block < owner.first
            offset = owner.block * self.B_sz
            expected = (owner.prompt[offset:offset + self.B_sz] if prefix else owner.commit)
            torch.testing.assert_close(tokens[row], expected)
            self._check_noise(owner.index, prefix, noise[row])
            writes.append((seed, owner.block, prefix))
            owner.cache = (owner.index, owner.block + 1)
        self.writes.append(writes)

    def predict(self, tokens, active, alpha, latent, noise, rows):
        seeds, owners, record = [], [], []
        for index, row in enumerate(rows):
            owner = active[row]
            seed = self._check_owner(owner)
            if not index or row != rows[index - 1]:
                self._check_noise(owner.index, False, noise[index])
            offset = owner.block * self.B_sz
            begin = max(0, len(owner.prompt) - offset)
            stop = min(self.B_sz, owner.end - offset)
            if latent is None:
                expected = torch.randint(self.inf.vocab_size, (self.B_sz,), generator=self.draws[owner.index])
                torch.testing.assert_close(tokens[index, begin:stop], expected[begin:stop])
                torch.testing.assert_close(tokens[index, :begin], owner.prompt[offset:offset + begin])
            elif latent[index].item() != owner.index:
                raise AssertionError("used a different request's verifier latent")
            seeds.append(seed)
            owners.append(owner.index)
            record.append((seed, owner.block))
        self.predictions.append((latent is not None, record))

        ids = torch.tensor(seeds)
        predicted = ids[:, None].repeat(1, self.B_sz)
        for index, row in enumerate(rows):
            owner = active[row]
            if owner.block == self.endings[seeds[index]]:
                begin = max(0, len(owner.prompt) - owner.block * self.B_sz)
                predicted[index, begin] = self.inf.stop_id
        confidence = torch.arange(self.B_sz, 0, -1, dtype=torch.float32).repeat(len(rows), 1)
        return predicted, confidence, torch.ones_like(confidence), mx.array(owners)[:, None, None]


class ContinuousTest(unittest.TestCase):
    requests = (
        ContinuousRequest([7, 8, 9, 10], 17, 16),
        ContinuousRequest(list(range(20, 27)), 18, 16, prefix_seed=2),
        ContinuousRequest([31, 32], 19, 16),
        ContinuousRequest(list(range(40, 53)), 20, 16, prefix_seed=3),
    )
    endings = {17: 1, 18: 3, 19: 2, 20: 4}

    def setUp(self):
        prior = mx.default_device()
        self.addCleanup(mx.set_default_device, prior)
        mx.set_default_device(mx.cpu)

    def run_requests(self, requests, width, *, early_stop=True):
        engine = ControlledEngine(requests, self.endings)
        return engine, generate_requests(engine, requests, batch_size=width, early_stop=early_stop)

    def test_refill_groups_mixed_positions_after_eos(self):
        engine, results = self.run_requests(self.requests, 2)
        self.assertEqual([r.slot for r in results], [0, 1, 0, 1])
        self.assertGreater(results[2].queue_s, results[0].queue_s)
        self.assertEqual([r.tokens for r in results], [[], [18] * 5, [19] * 6, [20] * 3])
        self.assertTrue(all(r.stats.finish_reason == "stop" for r in results))
        self.assertIn((False, [(19, 0), (18, 2)]), engine.predictions)
        self.assertIn((True, [(19, 0)] + [(18, 2)] * 3), engine.predictions)
        self.assertIn([(19, 1, False), (20, 0, True)], engine.writes)

    def test_results_match_alone_in_different_lane_orders(self):
        def comparable(result):
            return (result.tokens, result.stats.finish_reason, result.stats.forward_passes,
                    result.stats.total_tree_nodes, result.stats.total_accepted)

        for early_stop in (False, True):
            expected = {request.seed: comparable(self.run_requests([request], 1, early_stop=early_stop)[1][0])
                        for request in self.requests}
            for width in (1, 2, 3, 4, 6):
                for requests in (self.requests, self.requests[::-1]):
                    with self.subTest(width=width, early_stop=early_stop, first=requests[0].seed):
                        _, results = self.run_requests(requests, width, early_stop=early_stop)
                        self.assertEqual([comparable(r) for r in results],
                                         [expected[request.seed] for request in requests])

    def test_equal_prompts_and_generation_seeds_keep_distinct_prefix_state(self):
        requests = (ContinuousRequest([11] * 6, 19, 8, prefix_seed=7),
                    ContinuousRequest([11] * 6, 19, 8, prefix_seed=11))
        _, results = self.run_requests(requests, 2)
        self.assertEqual([r.tokens for r in results], [[19, 19], [19, 19]])
        self.assertEqual([r.stats.finish_reason for r in results], ["stop", "stop"])

    def test_request_and_context_caps(self):
        requests = (ContinuousRequest([11] * 32, 17, 2),
                    ContinuousRequest([13] * 31, 18, 6),
                    ContinuousRequest([12] * 2, 19, 3))
        _, results = self.run_requests(requests, 2)
        self.assertEqual([r.stats.finish_reason for r in results], ["context_length", "context_length", "length"])
        self.assertEqual([r.stats.tokens for r in results], [0, 1, 3])
        self.assertEqual([r.tokens for r in results], [[], [18], [19] * 3])

    def test_empty_and_invalid_request_options(self):
        engine = ControlledEngine((), {})
        self.assertEqual(generate_requests(engine, [], batch_size=5), [])
        for width in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                generate_requests(engine, [], batch_size=width)
        for request in (ContinuousRequest([], 0, 0), ContinuousRequest([], -1, 1),
                        ContinuousRequest([], 0, 1, prefix_seed=2**32)):
            with self.assertRaises(ValueError):
                generate_requests(engine, [request], batch_size=1)

    def test_mixed_cache_rope_and_verifier_row_selection(self):
        engine = ContinuousEngine.__new__(ContinuousEngine)
        engine.B_sz, engine.schedule = 2, [0]
        engine.w = {"tok_embeddings.embedding": mx.zeros(1), "rotary_emb.inv_freq": mx.array([0.5, 1.5])}
        engine.reset_cache()
        previous = mx.full((1, 1, 4, 4), 6.0)
        active = [SimpleNamespace(block=0, cache=()), SimpleNamespace(block=2, cache=((previous, previous),))]
        fresh = mx.broadcast_to(mx.array([2.0, 10.0, 18.0])[:, None, None, None], (3, 1, 2, 4))

        def run_backbone(backend, tokens, block, sigma, latent, noise, rows, *, write, rotate):
            backend._rows = mx.array(rows)
            rotated = rotate(fresh)
            expected = mx.concatenate([backend.rotary(index * backend.B_sz, backend.B_sz, fresh.dtype)(
                fresh[row:row + 1]) for row, index in enumerate((2, 0, 2))])
            self.assertTrue(mx.array_equal(rotated, expected).item())
            zeros = mx.zeros_like(fresh)
            return backend.attend(0, zeros, zeros, fresh, write)

        with patch.object(BatchEngine, "_backbone", autospec=True, side_effect=run_backbone):
            result = engine._backbone(None, active, None, None, None, [1, 0, 1], write=False)
        self.assertTrue(mx.allclose(result[:, 0, 0, 0], mx.array([28 / 6, 10.0, 10.0])).item())
        self.assertEqual(engine.joint_passes, 1)
        self.assertEqual(engine.mixed_block_passes, 1)

    def test_mixed_cache_write_preserves_unpadded_history_by_owner(self):
        engine = ContinuousEngine.__new__(ContinuousEngine)
        engine.B_sz, engine.schedule = 2, [0]
        engine.w = {"tok_embeddings.embedding": mx.zeros(1), "rotary_emb.inv_freq": mx.array([0.5, 1.5])}
        engine.reset_cache()
        previous = mx.full((1, 1, 4, 4), 6.0)
        active = [SimpleNamespace(block=0, cache=()), SimpleNamespace(block=2, cache=((previous, previous),)),
                  SimpleNamespace(block=0, cache=())]
        fresh = mx.broadcast_to(mx.array([2.0, 10.0, 18.0])[:, None, None, None], (3, 1, 2, 4))

        def run_backbone(backend, tokens, block, sigma, latent, noise, rows, *, write, rotate):
            backend._rows = mx.array(rows)
            return backend.attend(0, mx.zeros_like(fresh), fresh, fresh, write)

        with patch.object(BatchEngine, "_backbone", autospec=True, side_effect=run_backbone):
            engine.write_active(torch.zeros((3, 2), dtype=torch.long), active, None)

        expected = [[2, 2], [6, 6, 6, 6, 10, 10], [18, 18]]
        for owner, values in zip(active, expected, strict=True):
            for kv in owner.cache[0]:
                self.assertEqual(kv[0, 0, :, 0].tolist(), values)


if __name__ == "__main__":
    unittest.main()
