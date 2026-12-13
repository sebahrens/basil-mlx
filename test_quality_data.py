import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from quality_data import MANIFEST, load_cases


class QualityDataTest(unittest.TestCase):
    def test_offline_partitions_and_checksum(self):
        rows = [
            {"unique_id": f"test/math/{number}.json", "problem": f"Question {number}", "answer": str(number)}
            for number in range(5)
        ]
        payload = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        spec = {
            **MANIFEST["suites"]["math500"],
            "count": len(rows),
            "sha256": sha256(payload).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(MANIFEST["suites"], math500=spec):
            path = Path(directory) / spec["filename"]
            path.write_bytes(payload)
            all_cases = load_cases("math500", directory)
            development = load_cases("math500", directory, "development")
            confirmation = load_cases("math500", directory, "confirmation")
            self.assertEqual([case.data for case in all_cases], rows)
            self.assertEqual(all_cases, load_cases("math500", directory))
            self.assertEqual((len(development), len(confirmation)), (4, 1))
            development_ids = {case.case_id for case in development}
            confirmation_ids = {case.case_id for case in confirmation}
            self.assertFalse(development_ids & confirmation_ids)
            self.assertEqual(development_ids | confirmation_ids, {case.case_id for case in all_cases})
            path.write_bytes(payload + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_cases("math500", directory)


if __name__ == "__main__":
    unittest.main()
