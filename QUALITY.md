# Reproducing the Apple quality baselines

Use Python 3.12 on Apple Silicon. The code suites require macOS Seatbelt. The runner records infrastructure errors if isolation is unavailable. The resident-memory watchdog samples periodically, so a process can briefly exceed the memory allowance.

```bash
python -m pip install -r requirements-quality.txt
export PYTHONPATH=.:src
python quality_data.py download ../datasets
python quality_data.py verify ../datasets
for suite in humaneval mbpp gsm8k math500; do
  python quality_baseline.py "$suite" ../datasets ../runs
  python quality_baseline.py "$suite" ../datasets ../runs --archive baseline_results
done
```

The first call per suite resumes two seed-42 FastEngine runs using BF16 gated order-free decoding. [The smoke sweep](SWEEP.md) selected direct 128 and thinking 768. The second call rejects missing cases or mismatched controls and writes a development summary and a compressed JSONL archive. Each arm begins with a manifest. Rejoin case IDs against the pinned data to recover omitted prompts and references. Full raw runs in the local runs directory include those fields.

Use development rows only for error analysis. Keep confirmation outcomes out of all configuration decisions. Caps and invalid answers count as misses. Read accuracy alongside the denominator, unsupported count and infrastructure errors. Paired intervals bootstrap case IDs shared by both scored arms. Latencies include generation, omit weight loading and grading, and include the first request. Never sum peak memory across requests.
