# MLX decoder presets on the expanded quality suite

`gated_of` had the lowest median warm latency at 0.880 s per request. `prefix_eb` and `lossless` each answered one more prompt correctly. All three hit the token cap on the same four prompts.

| Preset | Correct / completed | Capped | Median | Median paired change vs. `gated_of` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gated_of` | 6/11 | 4 | 0.880 s | 0.000 s | 10.896 s |
| `prefix_eb` | 7/11 | 4 | 0.957 s | +0.180 s | 13.686 s |
| `lossless` | 7/11 | 4 | 2.025 s | +1.130 s | 26.015 s |

The only scoring difference was “What is 15 percent of 240?” `gated_of` returned 32, while `prefix_eb` and `lossless` returned 36. Each alternative produced byte-for-byte identical answers to `gated_of` on 8 of 15 prompts. `prefix_eb` and `lossless` matched each other on 11 of 15 answers and on all 15 correctness and cap outcomes.

| Preset | Verification rows | Drafted positions | Verification iterations | Forward passes |
| --- | ---: | ---: | ---: | ---: |
| `gated_of` | 1,313 | 1,101 | 263 | 344 |
| `prefix_eb` | 1,492 | 1,101 | 447 | 528 |
| `lossless` | 3,708 | 1,877 | 495 | 579 |

Verification rows count the candidate states evaluated, including extra Mix-Order branches when present. Forward passes count cache extensions and initial block evaluations as well as verification batches. All presets committed 1,344 positions before truncating decoded results at their stop tokens.

The comparison used the stock BF16 MLX engine on an Apple M3 Ultra with macOS 27.2.1, MLX 0.32.5, PyTorch 2.10.0, and Basil-1B revision `4a6f256d268118832c62fa6e27aa2df9c3d3bd75`. Each preset completed an untimed compatibility request before measurement. The presets share MLX GPU forward passes and CPU PyTorch sampler bookkeeping and run without CUDA. The 15 expanded prompts ran with seed 42, a 128-token budget, identical input token IDs, and rotating preset order. The checkpoint was shared across all presets and the run used synchronized, warm timings.

The [45 paired JSONL rows](benchmarks/benchmark_presets.jsonl) include raw outputs, caps, work counters, and individual latencies. Run from the Basil repository root after the Apple Silicon Quickstart.

```bash
PYTHONPATH=src .venv/bin/python benchmark_presets.py --output presets.jsonl
.venv/bin/python benchmark_presets.py --verify benchmarks/benchmark_presets.jsonl
```
