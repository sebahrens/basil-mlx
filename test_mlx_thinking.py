"""Exercise the CLI and aligned tokenizer with a scripted sampler."""

from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from basil_infer import samplers
from basil_infer.model import BasilConfig, BasilInference, BasilModel
from basil_mlx import ChatTokenizer, REVISION, main
from basil_infer.model import resolve_checkpoint_dir


class ThinkingCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = resolve_checkpoint_dir("Rhine-AI/basil-1b", revision=REVISION)
        config = BasilConfig.from_json(path / "config.json")
        tokenizer = ChatTokenizer(path / "tokenizer", config.special_tokens)
        with torch.device("meta"):
            model = BasilModel(config)
        cls.inf = BasilInference(model, tokenizer, device="cpu")

    def run_cli(self, args, prompts, *, think, cap=False):
        events = []
        tokenizer = self.inf.tokenizer
        block_size = self.inf.align_block
        engine = SimpleNamespace(inf=self.inf)
        answer = "4"
        if think and not cap:
            output_ids = tokenizer.target_ids("Add the two numbers.", answer)[:-1]
        elif cap:
            output_ids = [tokenizer.ids["think"]] + tokenizer.encode_text("\nReasoning only")
        else:
            output_ids = tokenizer.encode_text(answer)
        pending = iter(prompts)

        def sample(actual_engine, prompt_ids, *, max_new_tokens, **_):
            self.assertIs(actual_engine, engine)
            self.assertEqual(max_new_tokens, 64)
            prompt = next(pending)
            events.append(("prompt", prompt))
            rendered = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            if not think:
                rendered += "<think>\n\n</think>\n\n"
            expected = tokenizer.tokenizer.encode(rendered, add_special_tokens=False).ids
            self.assertGreater(block_size, 0)
            expected = [tokenizer.pad_id] * (-len(expected) % block_size) + expected
            self.assertEqual(prompt_ids, expected)
            return output_ids, samplers.HybridStats(
                tokens=len(output_ids), finish_reason="length" if cap else "stop",
            )

        stdout = StringIO()
        with (
            patch("basil_mlx.make_engine", return_value=engine) as load,
            patch("basil_mlx.mx.random.seed", side_effect=lambda seed: events.append(("mlx", seed))),
            patch("basil_mlx.torch.manual_seed", side_effect=lambda seed: events.append(("torch", seed))),
            patch("basil_infer.samplers.generate_gated_orderfree", side_effect=sample),
            patch("sys.stdin", StringIO("\n".join(prompts))),
            redirect_stdout(stdout),
        ):
            main(args)

        load.assert_called_once_with("baseline", checkpoint="base")
        expected_events = []
        for prompt in prompts:
            if "--seed" in args:
                expected_events.extend([("mlx", 17), ("torch", 17)])
            expected_events.append(("prompt", prompt))
        self.assertEqual(events, expected_events)
        return stdout.getvalue().splitlines()

    def test_positional_uses_aligned_template_and_prints_final_answer(self):
        for flags, think in (([], False), (["--think"], True)):
            with self.subTest(think=think):
                answer, timing = self.run_cli([*flags, "What is 2 + 2?"], ["What is 2 + 2?"], think=think)
                self.assertEqual(answer, "4")
                self.assertIn(" tokens in ", timing)

    def test_stdin_reuses_engine_and_reseeds_each_aligned_request(self):
        prompts = ["What is 2 + 2?", "What is 1 + 3?", "What is 2 + 2?"]
        for flags, think in (([], False), (["--think"], True)):
            with self.subTest(think=think):
                rows = self.run_cli(["--stdin", "--seed", "17", *flags], prompts, think=think)
                first, second, last = map(json.loads, rows)
                self.assertIn("load_s", first)
                self.assertNotIn("load_s", second)
                self.assertNotIn("load_s", last)
                if think:
                    self.assertTrue(first["text"].startswith("<think>"))
                    self.assertEqual([row["final_answer"] for row in (first, second, last)], ["4"] * 3)
                else:
                    self.assertEqual(first["text"], "4")
                    self.assertNotIn("final_answer", first)
                for key in ("text", "tokens", "finish_reason"):
                    self.assertEqual(first[key], last[key])

    def test_incomplete_reasoning_has_no_final_answer(self):
        [row] = self.run_cli(["--stdin", "--think"], ["What is 2 + 2?"], think=True, cap=True)
        record = json.loads(row)
        self.assertEqual(record["finish_reason"], "length")
        self.assertEqual(record["final_answer"], "")
