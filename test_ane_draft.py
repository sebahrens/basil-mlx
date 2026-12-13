"""Exercise speculative commits against the real Metal verifier with fake logits."""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch

from ane_draft import generate_ane_draft


class GPU:
    checkpoint = "test"
    B_sz = 4
    max_seq = 16
    buckets = (1, 4)
    device = torch.device("cpu")
    inf = SimpleNamespace(
        pad_id=1, stop_id=0, vocab_size=16, device=device,
        noise=SimpleNamespace(alpha_t=lambda t: 1.1 - t),
    )

    def __init__(self, wait_for_draft=None, release_draft=None):
        self.wait_for_draft = wait_for_draft
        self.release_draft = release_draft
        self.forwards = []

    def reset_cache(self):
        self.cache_len = 0
        self.cache = [None]

    def extend_cache(self, x0, target_len):
        if self.wait_for_draft is not None:
            if not self.wait_for_draft.wait(timeout=5):
                raise AssertionError("GPU prefill started without a concurrent draft")
            self.release_draft.set()
        self.cache = [(mx.full((1, 1, target_len, 1), 2, dtype=mx.bfloat16),) * 2]
        blocks = (target_len - self.cache_len) // self.B_sz
        self.cache_len = target_len
        return blocks

    def forward(self, tokens, block, alpha, latent):
        if self.cache_len != block * self.B_sz:
            raise AssertionError("verification ran without the complete prefix")
        batch = tokens.shape[0]
        self.forwards.append((tokens.tolist(), None if latent is None else latent.tolist()))
        output = mx.broadcast_to(mx.arange(20, 24)[None], (batch, 4))
        scores = mx.broadcast_to(mx.array([[1.0, 0.9, 0.8, 0.7]]), (batch, 4))
        latents = mx.arange(10, 10 + batch).reshape(batch, 1, 1)
        return (output, scores, mx.zeros((batch, 4))), latents


class CoreML:
    checkpoint = "test"
    B_sz = 4
    max_seq = 12

    def __init__(self, started=None, release=None, wrong=False):
        self.started = started
        self.release = release
        self.wrong = wrong
        self.calls = []

    def reset_cache(self):
        self.cache_len = 0

    def load_cache(self, cache):
        if cache[0][0].dtype != np.float16:
            raise AssertionError("Core ML K/V was not transferred as FP16")
        self.cache_len = cache[0][0].shape[2]

    def forward_logits(self, tokens, block, alpha, latent, *, allow_partial_prefix, generator):
        self.calls.append((block, self.cache_len, allow_partial_prefix))
        torch.randn((8,), generator=generator)
        if self.started is not None:
            self.started.set()
            if not self.release.wait(timeout=5):
                raise AssertionError("draft ran before GPU prefill could make progress")
        logits = torch.zeros((1, 4, 64))
        for col in range(4):
            token = 63 if self.wrong and col == 1 else 20 + col
            logits[0, col, token] = 10 - col
        return logits, None


class ANEDraftTest(TestCase):
    def test_overlaps_prefill_and_copies_available_prefix(self):
        started, releasable = Event(), Event()
        gpu, drafter = GPU(started, releasable), CoreML(started, releasable)
        with patch("ane_draft._forward", side_effect=GPU.forward):
            tokens, stats = generate_ane_draft(gpu, drafter, [7, 8, 9, 10, 11], max_new_tokens=7)

        self.assertEqual(tokens, [21, 22, 23, 20, 21, 22, 23])
        self.assertEqual(drafter.calls, [(1, 0, True), (2, 4, True)])
        self.assertEqual((stats.ane_calls, stats.ane_drafted, stats.ane_accepted), (2, 6, 6))
        self.assertEqual(stats.ane_prefix_tokens, 4)
        self.assertGreater(stats.ane_overlap_s, 0)
        self.assertEqual(stats.total_accepted, 7)

    def test_prompt_aware_draft_uses_the_full_first_prefix_and_overlaps_later_blocks(self):
        gpu, drafter = GPU(), CoreML()
        start_second_draft = Event()
        finish_second_prefill = Event()
        extend_cache = gpu.extend_cache
        forward_logits = drafter.forward_logits

        def extend(x0, target_len):
            if target_len == 8 and not start_second_draft.wait(timeout=5):
                raise AssertionError("second prefill did not overlap its draft")
            blocks = extend_cache(x0, target_len)
            if target_len == 8:
                finish_second_prefill.set()
            return blocks

        def propose(tokens, block, alpha, latent, **kwargs):
            if block == 2:
                start_second_draft.set()
                if not finish_second_prefill.wait(timeout=5):
                    raise AssertionError("second draft did not overlap its prefill")
            return forward_logits(tokens, block, alpha, latent, **kwargs)

        with (
            patch("ane_draft._forward", side_effect=GPU.forward),
            patch.object(gpu, "extend_cache", side_effect=extend),
            patch.object(drafter, "forward_logits", side_effect=propose),
        ):
            tokens, stats = generate_ane_draft(
                gpu, drafter, [7, 8, 9, 10, 11], max_new_tokens=7, prompt_aware=True,
            )
        self.assertEqual(tokens, [21, 22, 23, 20, 21, 22, 23])
        self.assertEqual(drafter.calls, [(1, 4, False), (2, 4, True)])
        self.assertEqual(stats.ane_prefix_tokens, 8)
        self.assertGreater(stats.ane_overlap_s, 0)

    def test_rejects_wrong_id_and_carries_the_first_rejected_rows_latent(self):
        gpu, drafter = GPU(), CoreML(wrong=True)
        with patch("ane_draft._forward", side_effect=GPU.forward):
            tokens, stats = generate_ane_draft(gpu, drafter, [], max_new_tokens=4, k_min=0, k_max=0)

        self.assertEqual(tokens, [20, 21, 22, 23])
        self.assertEqual((stats.ane_drafted, stats.ane_accepted), (3, 1))
        self.assertEqual(gpu.forwards[0][0][2][1], 63)
        self.assertEqual(gpu.forwards[1][1], [[[11]]])
        self.assertTrue(all(63 not in row for rows, _ in gpu.forwards[1:] for row in rows))

    def test_falls_back_to_gpu_beyond_draft_context(self):
        gpu, drafter = GPU(), CoreML()
        drafter.max_seq = 4
        with patch("ane_draft._forward", side_effect=GPU.forward):
            tokens, stats = generate_ane_draft(gpu, drafter, [7, 8, 9, 10], max_new_tokens=4)
        self.assertEqual(tokens, [20, 21, 22, 23])
        self.assertEqual(drafter.calls, [])
        self.assertEqual(stats.ane_calls, 0)
        self.assertEqual(stats.total_accepted, 4)

    def test_recurrent_draft_draws_preserve_the_gpu_token_noise_stream(self):
        with patch("ane_draft._forward", side_effect=GPU.forward), torch.random.fork_rng():
            torch.manual_seed(14)
            generate_ane_draft(GPU(), CoreML(), [], max_new_tokens=8)
            with_draft = torch.get_rng_state()
            torch.manual_seed(14)
            generate_ane_draft(GPU(), CoreML(), [], max_new_tokens=8, ane_draft_k=0)
            without_draft = torch.get_rng_state()
        self.assertTrue(torch.equal(with_draft, without_draft))
