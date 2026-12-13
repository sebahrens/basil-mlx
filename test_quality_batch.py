"""Candidate scheduling tests with deterministic, instrumented backend rows."""
import unittest
from types import SimpleNamespace

import mlx.core as mx
import torch

from quality_batch import _seeded, generate_candidates


class ControlledEngine:
    B_sz = 4
    hidden_size = 1
    buckets = (1, 4)
    max_seq = 32
    inf = SimpleNamespace(vocab_size=10000, stop_id=0, pad_id=1,
                          noise=SimpleNamespace(alpha_t=lambda values: values))

    def __init__(self, endings):
        self.endings = {}
        self.expected_keys = {}
        for seed, block in endings.items():
            row = _seeded(seed, "length")
            marker = int(torch.randint(self.inf.vocab_size, (self.B_sz,), generator=row.generator)[0])
            self.endings[marker] = block
            self.expected_keys[marker] = row.key

    def reset_cache(self):
        self.cache = []
        self.trace = []
        self.writes = []
        self.keys = self.expected_keys.copy()

    def make_noise(self, count, key):
        return mx.broadcast_to(key, (count, 2))

    def _verify_noise(self, marker, draw):
        self.keys[marker], expected = mx.random.split(self.keys[marker])
        if draw.tolist() != expected.tolist():
            raise AssertionError("candidate used a neighbor's recurrent draw")

    def write_block(self, tokens, block, noise, rows):
        self.writes.append((block, rows.copy()))
        if block == 0:
            self.cache = [None]
        else:
            identities = tokens[:, 0].tolist()
            for index, (marker, row) in enumerate(zip(identities, rows, strict=True)):
                if len(self.cache) != 1 and self.cache[row] != marker:
                    raise AssertionError("cache write picked a different candidate's prior row")
                self._verify_noise(marker, noise[index])
            self.cache = identities

    def predict(self, tokens, block, alpha, latent, noise, rows):
        if latent is None:
            identities = tokens[:, 0].tolist() if block == 1 else [self.cache[row] for row in rows]
        else:
            identities = [row[0][0] for row in latent.tolist()]
        offset = 0
        while offset < len(rows):
            row, marker = rows[offset], identities[offset]
            last = offset + 1
            while last < len(rows) and rows[last] == row:
                last += 1
            for i in range(offset, last):
                if identities[i] != marker:
                    raise AssertionError("mixed verifier latents")
                if block > 1 and self.cache[row] != marker:
                    raise AssertionError("prediction picked another candidate's cache")
            self._verify_noise(marker, noise[offset])
            offset = last
        self.trace.append((block, tuple(rows), latent is not None))
        ids = torch.tensor(identities)
        predicted = ids[:, None].repeat(1, self.B_sz)
        for i, marker in enumerate(identities):
            if block == self.endings[marker]:
                predicted[i, 0] = self.inf.stop_id
        # Lower-confidence drafts still get proposed and verified.
        confidence = torch.arange(self.B_sz, 0, -1, dtype=torch.float32).repeat(len(rows), 1)
        entropy = torch.ones_like(confidence)
        return predicted, confidence, entropy, mx.array(ids.numpy())[:, None, None]


class BatchTest(unittest.TestCase):
    endings = {17: 2, 18: 1, 19: 3, 20: 4}

    def generate(self, seeds, *, early_stop=True):
        engine = ControlledEngine(self.endings)
        output = generate_candidates(engine, [7, 8, 9, 10], seeds=seeds, max_new_tokens=16,
                                     early_stop=early_stop)
        return engine, output

    def test_batch_sizes_and_staggered_completion(self):
        expected = {}
        for seed in self.endings:
            _, result = self.generate([seed])
            tokens, stats = result[0]
            expected[seed] = (tokens, stats.total_tree_nodes, stats.finish_reason)
        for seeds in ([17], [17, 18], [17, 18, 19, 20], [20, 19, 18, 17]):
            with self.subTest(seeds=seeds):
                engine, result = self.generate(seeds)
                actual = [(tokens, stats.total_tree_nodes, stats.finish_reason)
                          for tokens, stats in result]
                self.assertEqual(actual, [expected[seed] for seed in seeds])
                self.assertEqual([len(tokens) for tokens, _ in result],
                                 [(self.endings[seed] - 1) * 4 for seed in seeds])
                self.assertEqual(engine.trace[0][1], tuple(range(len(seeds))))
        engine, _ = self.generate([17, 18, 19, 20])
        self.assertEqual(engine.writes, [(0, [0]), (1, [0, 2, 3]), (2, [1, 2]), (3, [1])])
        block1_verifiers = [rows for block, rows, verify in engine.trace if block == 1 and verify]
        self.assertEqual(block1_verifiers, [(0, 0, 0, 2, 2, 2, 3, 3, 3)])

    def test_eos_without_early_stop(self):
        _, result = self.generate([18, 19], early_stop=False)
        self.assertEqual([len(tokens) for tokens, _ in result], [0, 8])
        self.assertEqual([stats.finish_reason for _, stats in result], ["stop", "stop"])
        self.assertGreater(result[0][1].total_tree_nodes, 0)

    def test_context_limit(self):
        engine = ControlledEngine(self.endings)
        [(tokens, stats)] = generate_candidates(engine, [1] * 32, seeds=[17], max_new_tokens=4)
        self.assertEqual(tokens, [])
        self.assertEqual(stats.finish_reason, "context_length")
        self.assertEqual(engine.trace, [])


if __name__ == "__main__":
    unittest.main()
