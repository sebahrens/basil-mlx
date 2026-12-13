"""Download pinned public benchmark fixtures and load verified cases offline.

Install pyarrow==23.0.1 to read the Parquet artifacts, then run
`python quality_data.py download DATASET_DIR` and
`python quality_data.py verify DATASET_DIR`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MANIFEST = json.loads(Path(__file__).with_name("quality_datasets.json").read_text(encoding="utf-8"))
SUITES = tuple(MANIFEST["suites"])
PARTITIONS = ("development", "confirmation")


@dataclass(frozen=True)
class QualityCase:
    suite: str
    case_id: str
    partition: str
    data: dict
    sample_sha256: str


def _checked_bytes(path, spec):
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"missing {path}; run quality_data.py download first") from exc
    if sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return payload


def _read_rows(path, spec):
    verified = _checked_bytes(path, spec)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in verified.splitlines()]

    from io import BytesIO

    import pyarrow.parquet as parquet

    return parquet.read_table(BytesIO(verified)).to_pylist()


def _case_id(suite, row, spec):
    source_id = row[spec["id_field"]]
    if suite == "gsm8k":
        source_id = sha256(source_id.encode("utf-8")).hexdigest()
    return f"{suite}:{source_id}"


def _sample_sha256(row):
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _development_ids(ids):
    rule = MANIFEST["partition"]
    salt = rule["salt"]
    ranked = sorted(ids, key=lambda case_id: (sha256(f"{salt}:{case_id}".encode()).digest(), case_id))
    count = len(ranked) * rule["development_numerator"] // rule["development_denominator"]
    return set(ranked[:count])


def load_cases(suite: str, dataset_dir: str | Path, partition: str = "all") -> list[QualityCase]:
    """Read a complete pinned test split, optionally filtering by local partition."""
    if partition not in ("all", *PARTITIONS):
        raise ValueError(f"unknown partition {partition!r}")
    spec = MANIFEST["suites"][suite]
    rows = _read_rows(Path(dataset_dir) / spec["filename"], spec)
    if len(rows) != spec["count"]:
        raise ValueError(f"{suite}: expected {spec['count']} rows, found {len(rows)}")

    ids = [_case_id(suite, row, spec) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{suite}: duplicate case IDs")
    development = _development_ids(ids)
    cases = [
        QualityCase(
            suite, case_id, "development" if case_id in development else "confirmation",
            row, _sample_sha256(row),
        )
        for case_id, row in zip(ids, rows, strict=True)
    ]
    return [case for case in cases if partition in ("all", case.partition)]


def download_suite(suite: str, dataset_dir: str | Path) -> None:
    """Download only the pinned test artifact and atomically install verified bytes."""
    spec = MANIFEST["suites"][suite]
    target = Path(dataset_dir) / spec["filename"]
    if target.is_file():
        _checked_bytes(target, spec)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}/{spec['artifact']}"
    with urlopen(url, timeout=60) as response:
        payload = response.read()
    if sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {url}")
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        staged = Path(temp.name)
        try:
            temp.write(payload)
            temp.close()
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)


def summarize(cases):
    """Count cases and fingerprint the ID-to-content pairs within each partition."""
    summary = {}
    for partition in PARTITIONS:
        rows = sorted(
            f"{case.case_id} {case.sample_sha256}\n" for case in cases if case.partition == partition
        )
        summary[partition] = {"count": len(rows), "sha256": sha256("".join(rows).encode()).hexdigest()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "verify"))
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--suite", choices=SUITES, action="append")
    args = parser.parse_args()
    for suite in args.suite or SUITES:
        if args.command == "download":
            download_suite(suite, args.dataset_dir)
        summary = summarize(load_cases(suite, args.dataset_dir))
        if summary != MANIFEST["suites"][suite]["partitions"]:
            raise ValueError(f"{suite}: sample or partition fingerprints changed")
        print(json.dumps({"suite": suite, **summary}))


if __name__ == "__main__":
    main()
