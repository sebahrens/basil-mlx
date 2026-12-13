import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quality_baseline import archive, PROFILES
from quality_data import QualityCase
from quality_runner import signature


class ArchiveTest(unittest.TestCase):
    def test_reservation_and_incomplete_pair(self):
        cases = [QualityCase("gsm8k", p, p, {"text": "private"}, p)
                 for p in ("development", "confirmation")]
        with tempfile.TemporaryDirectory() as tmp, patch("quality_baseline.load_cases", return_value=cases):
            root = Path(tmp)
            for arm, (think, budget) in PROFILES.items():
                controls = dict(suite="gsm8k", arm=arm, think=think, budget=budget, seed=42,
                                checkpoint="Rhine-AI/basil-1b", revision="rev", mode="gated_of",
                                partition="all")
                manifest = dict(type="manifest", schema=1, engine="FastEngine", **controls,
                                scorer_sha256="test", measurement_sha256="test", device="test",
                                cases={c.case_id: c.sample_sha256 for c in cases})
                manifest["run_id"] = signature(manifest)
                path = root / f"gsm8k-{arm}.jsonl"
                with path.open("w") as output:
                    print(json.dumps(manifest), file=output)
                    for c in cases:
                        hit = c.partition == "confirmation"
                        row = dict(**controls, type="result", run_id=manifest["run_id"], case_id=c.case_id,
                                   case_partition=c.partition, sample_sha256=c.sample_sha256, reference=c.data,
                                   prompt="private", tokens=1, reasoning_tokens=0, answer_tokens=1,
                                   seconds=1, peak_bytes=1, finish_reason="stop", correct=hit,
                                   status="correct" if hit else "wrong")
                        print(json.dumps(row), file=output)
            result = archive("gsm8k", root, root, root)
            self.assertEqual(result["paired"]["eligible_pairs"], 1)
            self.assertEqual(result["arms"]["control"]["accuracy"], 0)
            body = gzip.decompress((root / "gsm8k.jsonl.gz").read_bytes())
            self.assertNotIn(b"private", body)
            self.assertEqual(len(body.splitlines()), 6)
            path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
            with self.assertRaisesRegex(ValueError, "0 of 2"):
                archive("gsm8k", root, root, root)
