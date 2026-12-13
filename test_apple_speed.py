"""Check the committed Apple experiments without loading weights or running inference."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest

from benchmark_apple_speed import ARMS, validate
from benchmark_coreml import validate as validate_coreml
from benchmark_speed_tasks import summarize

ROOT = Path(__file__).parent / "benchmarks"


def rows(name):
    return list(map(json.loads, (ROOT / f"speed_{name}.jsonl").read_text().splitlines()))


class SpeedArchive(unittest.TestCase):
    def test_paired_matrix_and_scores(self):
        with redirect_stdout(StringIO()):
            for trial in ARMS:
                with self.subTest(trial=trial):
                    validate(trial, rows("gates" if trial == "speed" else trial))
            validate_coreml(rows("coreml") + rows("prompt"))
            summarize([ROOT / f"speed_tasks{suffix}.jsonl" for suffix in ("", "075", "_fused075")])

    def test_fusion_preserves_answers_at_fixed_gates(self):
        for trial, reference, fused in (("kernels", "cap1", "fused"),
                                        ("combined", "gate100", "fused100"),
                                        ("combined", "gate100", "adaln100"),
                                        ("selected", "gate075", "adaln075")):
            data = rows(trial)
            def answers(name):
                return {(r["case"], r["seed"]): (r["answer"], r["tokens"], r["finish_reason"])
                        for r in data if r["variant"] == name}
            self.assertEqual(answers(reference), answers(fused))
        self.assertEqual({r["case_id"]: r["answer_sha256"] for r in rows("tasks075")},
                         {r["case_id"]: r["answer_sha256"] for r in rows("tasks_fused075")})

    def test_rejects_duplicate_or_misgraded_request(self):
        data = rows("selected")
        with self.assertRaises(ValueError):
            validate("selected", data[:-1] + [data[0]])
        data[0]["correct"] = not data[0]["correct"]
        with self.assertRaises(ValueError):
            validate("selected", data)
