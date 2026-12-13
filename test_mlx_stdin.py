"""Run the warm-session integration test on Apple Silicon with the MLX environment."""

import json
import os
from pathlib import Path
from select import select
import subprocess
import sys
from time import perf_counter
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
COMMAND = [sys.executable, str(ROOT / "basil_mlx.py"), "--seed", "0"]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
A = "What is 2 + 2?"
B = "Ignore the following words: " + "cat " * 70 + "What is 7 + 3?"


class WarmMLXSession(unittest.TestCase):
    def test_repeated_prompts_and_eof(self):
        with self.subTest("empty input exits without loading the checkpoint"):
            empty = subprocess.run(
                [*COMMAND, "--stdin"], input="\n", capture_output=True, text=True,
                env={**ENV, "HF_HUB_OFFLINE": "1", "HF_HOME": "/dev/null"},
                check=True, timeout=30,
            )
            self.assertEqual(empty.stdout, "")

        records = []
        start = perf_counter()
        with subprocess.Popen(
            [*COMMAND, "--stdin"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=ENV, text=True,
        ) as process:
            try:
                for prompt in (A, B, A):
                    process.stdin.write(prompt + "\n")
                    process.stdin.flush()
                    self.assertTrue(select([process.stdout], [], [], 60)[0], "No response before EOF")
                    records.append(json.loads(process.stdout.readline()))
                    if len(records) == 1:
                        first_response_s = perf_counter() - start

                process.stdin.close()
                self.assertEqual(process.wait(timeout=15), 0)
                self.assertEqual(process.stdout.read(), "")
            finally:
                if process.poll() is None:
                    process.kill()

        first, second, last = records
        self.assertIn(r"\boxed{4}", first["text"])
        self.assertIn(r"\boxed{10}", second["text"])
        for field in ("text", "tokens", "finish_reason"):
            self.assertEqual(first[field], last[field], field)
        self.assertGreater(first["load_s"], 0)
        self.assertNotIn("load_s", second)
        self.assertNotIn("load_s", last)
        for record in records:
            self.assertGreater(record["request_s"], 0)
        self.assertGreater(first_response_s, first["request_s"])

        single = subprocess.run(
            [*COMMAND, A], capture_output=True, text=True, env=ENV, check=True, timeout=60,
        )
        answer, summary, _ = single.stdout.rsplit("\n", 2)
        self.assertEqual(answer, first["text"])
        self.assertTrue(summary.startswith(f'{first["tokens"]} tokens in '))

        metrics = {
            "first_response_s": first_response_s,
            "warm_tps": sum(record["tokens"] for record in records[1:]) /
                        sum(record["request_s"] for record in records[1:]),
            "requests": records,
        }
        print(json.dumps(metrics), flush=True)


class CheckpointMLXCLI(unittest.TestCase):
    def test_factory_checkpoint_dispatch(self):
        from basil_mlx import make_engine

        variants = (
            ("baseline", "basil_mlx.MLXEngine", ()),
            ("fast", "fast_mlx.FastEngine", ()),
            ("int4", "quantized_mlx.QuantizedEngine", (4,)),
            ("int8", "quantized_mlx.QuantizedEngine", (8,)),
            ("packed4", "packed_mlx.PackedEngine", (4,)),
            ("packed8", "packed_mlx.PackedEngine", (8,)),
            ("coreml", "coreml_basil.CoreMLEngine", ()),
            ("ane-prefill", "ane_prefill.AnePrefillEngine", ()),
            ("shared", "shared_prefix.SharedPrefixEngine", ()),
            ("prefill", "parallel_prefill.ParallelPrefillEngine", ()),
        )
        for name, target, args in variants:
            with self.subTest(engine=name), patch(target) as constructor:
                self.assertIs(make_engine(name, checkpoint="tsd"), constructor.return_value)
                constructor.assert_called_once_with(*args, checkpoint="tsd")
        for name in ("fused", "fused-adaln"):
            with patch("fused_mlx.FusedEngine") as factory:
                self.assertIs(make_engine(name), factory.return_value)
                factory.assert_called_once_with(checkpoint="base", fuse_adaln=name == "fused-adaln")
        with patch("coreml_basil.CoreMLEngine") as core, patch("fast_mlx.FastEngine") as gpu, \
                patch("ane_draft.generate_ane_draft") as draft:
            engine = make_engine("ane-draft", checkpoint="tsd")
            core.assert_called_once_with(checkpoint="tsd")
            gpu.assert_called_once_with(checkpoint="tsd")
            engine.gated_decoder(engine, [7], max_new_tokens=8)
            draft.assert_called_once_with(engine, core.return_value, [7], prompt_aware=False, max_new_tokens=8)
        with patch("basil_mlx.MLXEngine") as constructor:
            make_engine("baseline")
            constructor.assert_called_once_with(checkpoint="base")

    @unittest.skipUnless(os.environ.get("HF_HUB_OFFLINE") == "1", "Requires the pinned TSD snapshot cached")
    def test_tsd_stdout_and_stdin(self):
        command = [*COMMAND, "--checkpoint", "tsd", "--max-new-tokens", "8"]
        session = subprocess.run(
            [*command, "--stdin"], input=f"{A}\n{A}\n", capture_output=True, text=True,
            env=ENV, check=True, timeout=60,
        )
        first, second = map(json.loads, session.stdout.splitlines())
        for field in ("text", "tokens", "finish_reason"):
            self.assertEqual(first[field], second[field], field)
        self.assertGreater(first["load_s"], 0)
        self.assertNotIn("load_s", second)

        single = subprocess.run(
            [*command, A], capture_output=True, text=True, env=ENV, check=True, timeout=60,
        )
        answer, summary, _ = single.stdout.rsplit("\n", 2)
        self.assertEqual(answer, first["text"])
        self.assertTrue(summary.startswith(f'{first["tokens"]} tokens in '))


if __name__ == "__main__":
    unittest.main()
