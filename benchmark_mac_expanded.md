# Paired Basil-1B quality on Apple Silicon

MPS FP32 ancestral and MLX BF16 gated order-free each answered 12 of 30 requests correctly. MPS reached the 128-token cap on 10 requests and MLX on 8. Median warm latency was 3.796 s on MPS and 0.822 s on MLX.

The suite uses 15 unique prompts with seeds 42 and 43. Nine prompts are new, covering arithmetic, multi-step reasoning across generation blocks, and Python snippets with known integer output. Both backends received identical input token IDs and generation budgets. Backend order alternated every pair, so each configuration ran first on 15 of the 30 pairs. Each backend received one warmup per seed. Timings include prompt encoding and generation, synchronized before and after each request.

Tests ran on an Apple M3 Ultra with macOS 27.2.1, PyTorch 2.10.0, MLX 0.32.5, and Basil-1B revision `4a6f256d268118832c62fa6e27aa2df9c3d3bd75`. The comparison covers the complete backend, precision, and sampler configurations.

| Task | Unique prompts | MPS correct / all | MPS correct / completed | MPS capped | MLX correct / all | MLX correct / completed | MLX capped | MLX − MPS accuracy, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 5 | 8/10 | 8/9 | 1 | 8/10 | 8/10 | 0 | 0 pp [−30, +30] |
| Reasoning | 6 | 4/12 | 4/4 | 8 | 4/12 | 4/4 | 8 | 0 pp [−25, +25] |
| Code output | 4 | 0/8 | 0/7 | 1 | 0/8 | 0/8 | 0 | 0 pp [0, 0] |
| All tasks | 15 | 12/30 | 12/20 | 10 | 12/30 | 12/22 | 8 | 0 pp [−13.3, +13.3] |

Both configurations answered 10 pairs correctly, and each was alone in answering 2 pairs correctly. Intervals use 10,000 percentile bootstrap resamples of unique prompts, keeping both seeds and both configurations together. The four code prompts had no correct responses, so their observed bootstrap delta stays at zero in every resample.

| Backend | Min | P25 | Median | P75 | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS FP32 ancestral | 1.045 s | 1.419 s | 3.796 s | 4.339 s | 4.384 s | 4.607 s |
| MLX BF16 gated order-free | 0.220 s | 0.332 s | 0.822 s | 0.956 s | 1.152 s | 1.457 s |

The [paired JSONL](benchmarks/benchmark_mac_expanded.jsonl) contains every response, exact submitted text and tokens, finish reason, extracted answer, and warm latency. The report command also emits each configuration’s prompt-bootstrap accuracy interval and the latency distribution by task. Run from the Basil repository root after the Apple Silicon Quickstart.

```bash
PYTHONPATH=src .venv/bin/python benchmark_mac.py --expanded > expanded.jsonl
.venv/bin/python report_benchmark_quality.py expanded.jsonl
```

Replaying the original [six-prompt run](benchmarks/benchmark_mac.jsonl) with `benchmark_mac.py --replay benchmarks/benchmark_mac.jsonl` gives 8/10 completed numeric matches and two capped requests per backend. The replay reconstructs exact prompt text from the original benchmark and infers caps from the recorded 128-token length. New runs record termination directly from generation.
