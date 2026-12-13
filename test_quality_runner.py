import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from quality_data import QualityCase
from quality_report import report
from quality_runner import run_arm


CASES = [
    QualityCase("gsm8k", case_id, "development", {"answer": str(i)}, f"sample-{i}")
    for i, case_id in enumerate(("one", "two", "three"))
]


class QualityRunnerTest(unittest.TestCase):
    def test_interruption_resume_and_paired_report(self):
        graded = []
        measured = []
        interrupt = True

        def measure(engine, prompt, *, think, seed, **options):
            measured.append((think, seed, prompt))
            if interrupt and prompt == "two":
                raise KeyboardInterrupt
            return {
                "answer": prompt,
                "finish_reason": "length" if prompt == "two" and think else "stop",
                "seconds": 0.25,
                "peak_bytes": 100,
                "tokens": 5,
                "reasoning_tokens": int(think),
                "answer_tokens": 5 - int(think),
                "accepted": 5,
                "passes": 3,
                "nodes": 7,
            }

        def grade(case, answer):
            graded.append(answer)
            if answer == "three":
                return {"status": "infrastructure_error", "correct": False, "prediction": None}
            return {"status": "correct", "correct": True, "prediction": answer}

        modules = {
            "quality_gsm8k": SimpleNamespace(__file__=__file__, prompt=lambda case: case.case_id, grade=grade),
            "quality_metrics": SimpleNamespace(__file__=__file__, measure=measure),
        }
        engine = SimpleNamespace(checkpoint=SimpleNamespace(repo_id="fixture", revision="abc"))
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", modules), \
                patch("quality_runner.load_cases", return_value=CASES):
            root = Path(directory)
            thinking = root / "think-42.jsonl"
            controls = dict(arm="think", budget=12, think=True)
            with self.assertRaises(KeyboardInterrupt):
                run_arm(engine, "gsm8k", root, thinking, **controls)
            with thinking.open("ab") as stream:
                stream.write(b'{"unfinished":')
            interrupt = False
            rows = run_arm(engine, "gsm8k", root, thinking, **controls)
            self.assertEqual([row["case_id"] for row in rows], ["one", "two", "three"])
            self.assertEqual(measured.count((True, 42, "one")), 1)
            self.assertNotIn("two", graded)
            self.assertIsNone(rows[2]["correct"])
            self.assertEqual(rows[2]["status"], "infrastructure_error")
            self.assertEqual(len(thinking.read_text().splitlines()), 4)
            with self.assertRaisesRegex(ValueError, "incompatible resume"):
                run_arm(engine, "gsm8k", root, thinking, **{**controls, "budget": 13})

            no_think_files = []
            for seed in (42, 43):
                path = root / f"control-{seed}.jsonl"
                no_think_files.append(path)
                run_arm(engine, "gsm8k", root, path, arm="control", think=False, budget=12, seed=seed)

            second_think = root / "think-43.jsonl"
            run_arm(engine, "gsm8k", root, second_think, **controls, seed=43)
            # Simulate a stopped run with the first two cases committed.
            lines = second_think.read_text().splitlines(keepends=True)
            second_think.write_text("".join(lines[:3]))
            result, = report([thinking, second_think, *no_think_files], draws=20)
            self.assertEqual(result["seeds"], [42, 43])
            self.assertEqual(result["arms"]["think"]["missing"], 1)
            self.assertEqual(result["arms"]["think"]["accuracy"], 0.5)
            self.assertEqual(result["arms"]["think"]["infrastructure_errors"], 1)
            pairs = result["pairs"]["think"]
            self.assertEqual(pairs["matched_pairs"], 5)
            self.assertEqual(pairs["eligible_pairs"], 4)
            self.assertEqual(pairs["unique_paired_cases"], 2)
            self.assertEqual(pairs["accuracy_delta"], -0.5)
            self.assertEqual(json.loads(thinking.read_text().splitlines()[1])["reference"], {"answer": "0"})


if __name__ == "__main__":
    unittest.main()
