# Swift sampling, Metal scheduling and INT8

These experiments use the pinned Basil-1B base checkpoint on an Apple M3 Ultra with macOS 27.2.1, Python 3.12, MLX 0.32.5 and Torch 2.10. The default engine and decoding preset are unchanged.

## Run locally

After [setup](README.md#quickstart), use the same prompt and seed across engines. The Swift sampler requires Xcode Command Line Tools. Its first use compiles a local optimized library under `~/Library/Caches/basil-swift`.

```bash
export PYTHONPATH=.:src
args=(--seed 42 --draft-cap 1 --free-threshold 0.75 --max-free 16 --max-new-tokens 128)
python basil_mlx.py --engine fused-adaln "${args[@]}" 'What is 17 times 23?'
python basil_mlx.py --engine fused-adaln --swift-sampler "${args[@]}" 'What is 17 times 23?'
python basil_mlx.py --engine scheduled "${args[@]}" 'What is 17 times 23?'
python basil_mlx.py --engine deep "${args[@]}" 'What is 17 times 23?'
python basil_mlx.py --engine scheduled-deep --swift-sampler "${args[@]}" 'What is 17 times 23?'
python basil_mlx.py --engine fused8 "${args[@]}" 'What is 17 times 23?'
```

The commands use the default gated sampler. For the 1.25 or 1.50 experiments, replace 0.75 in the array and add `--early-stop`. The threshold changes the entropy limits on immediate commits. Raising it can lock in mistakes. Early stopping exits a block once the stop token and all preceding positions are frozen.

## BF16 runtime changes at fixed decoding settings

The [engine trial](benchmarks/native_engines.jsonl) holds the decoder at 0.75 with one draft and at most 16 immediate commits. Each row covers 24 prompts at seeds 42 and 43. The control uses the earlier fused QKV and adaptive layer normalization kernels. Rates are total emitted tokens divided by total warm request seconds. The timer includes prompt formatting, prefill, decoding and synchronization. Model loading, the initial warmup and grading are excluded. Rows rotate within each prompt and seed. Small differences can reflect run noise.

| BF16 implementation | Tokens/s | Median seconds | Correct / 48 | Exact vs control |
|---|---:|---:|---:|---:|
| Fused AdaLN control | 163.24 | 0.471 | 20 | 48 |
| Swift sampler | 169.32 | 0.447 | 20 | 48 |
| Scheduled cache | 161.77 | 0.478 | 20 | 48 |
| Residual fusion | 163.90 | 0.467 | 20 | 48 |
| Residual and grouped modulation | 164.93 | 0.459 | 20 | 48 |
| Residual and GELU lookup | 166.78 | 0.453 | 20 | 48 |
| Deep fusion with all three | 165.42 | 0.471 | 20 | 48 |

Swift improved throughput by 3.7% in this comparison. All seven arms processed 1,908 verifier rows, capped 13 responses and agreed on every answer. The lazy cache scheduling change alone was slightly slower.

- **Swift** runs the confidence sort, entropy gates, draft construction, verification and stop decisions inside a compiled per-block loop. It calls the existing MLX graph through a Python callback. Python also handles tokenization, random token draws and cache extension. This tests moving the sampler into Swift while retaining the same GPU kernels.
- **Scheduling** lets MLX chain clean cache writes into the next forward. It forces evaluation after at most four pending blocks to bound the lazy graph.
- **Residual fusion** folds the MLP bias, gate and residual into the following layer normalization kernel. Recurrence boundaries still materialize the residual.
- **Grouped modulation** combines the conditioning projections into one operation. **GELU lookup** fuses bias addition and activation using a table computed from MLX's GELU approximation over all 65,536 BF16 bit patterns. Each individual run includes residual fusion. The deep engine enables all three.
- **Combined** uses Swift sampling, bounded scheduling and the deep engine. The [combined trial](benchmarks/native_combined.jsonl) uses the same cases and seeds in a separate run.

The combined run reached 170.29 tokens/s at 0.75 (20/48) and 197.54 at 1.25 with early stopping (18/48). Both had 13 capped responses. The corresponding controls were measured separately.

The [final paired run](benchmarks/native_selected.jsonl) combines Swift with the residual and GELU kernels, keeping the original scheduling and separate conditioning projections. At 1.25 with early stopping it reached **201.55 tokens/s** versus **195.72** for the same policy on the fused AdaLN control. All 48 answers matched, with 18 correct and 13 capped. Compared with the 0.75 policy, two fewer answers were correct. The [development follow-up](benchmarks/native_selected_tasks.jsonl) reuses the saved 1.25 control.

```bash
python basil_mlx.py --engine lookup --swift-sampler --draft-cap 1 --free-threshold 1.25 \
  --early-stop --max-free 16 --max-new-tokens 128 --seed 42 'What is 17 times 23?'
```

## Effect of changing the decoder and precision

| [BF16 policy trial](benchmarks/native_policy.jsonl) | Tokens/s | Correct / 48 | Capped | Exact vs control |
|---|---:|---:|---:|---:|
| 0.75 control | 170.50 | 20 | 13 | 48 |
| 0.75 with early stopping | 170.01 | 20 | 13 | 48 |
| 1.25 with early stopping | 197.90 | 18 | 13 | 22 |
| 1.50 with early stopping | 203.35 | 15 | 14 | 17 |

Early stopping saved two verifier rows out of 1,908. At 1.50 the verifier processed 1,582 rows. The speed gain came with five fewer correct answers.

| [Precision trial](benchmarks/native_precision.jsonl) | Tokens/s | Correct / 48 | Capped | Exact vs BF16 |
|---|---:|---:|---:|---:|
| BF16 control | 168.23 | 20 | 13 | 48 |
| Packed INT8, 0.75 | 187.05 | 22 | 12 | 31 |
| Fused INT8, 0.75 | 197.78 | 22 | 12 | 31 |
| Fused INT8, 1.25 with early stopping | 225.62 | 16 | 12 | 15 |

INT8 is weight-only quantization for four transformer projections per layer, in affine groups of 64. The embeddings, vocabulary readout, activations and cache remain BF16. Fusion preserved every packed INT8 answer at 0.75 and raised throughput by 5.7%. The short-question scorer requires a matching final number and a stopped answer. Capped responses count as misses.

## Math and coding checks

The [development trial](benchmarks/native_tasks.jsonl) uses 12 prompts each from GSM8K, MATH-500, HumanEval and MBPP, seed 42 and the same 128-token cap as the short questions. The [combined follow-up](benchmarks/native_combined_tasks.jsonl) reuses the same prompts. Code answers are graded in the existing macOS sandbox. Logs store hashes and statuses. No confirmation examples were used.

| Configuration | Tokens/s | Correct / 48 | GSM8K | MATH-500 | HumanEval | MBPP | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 control | 160.75 | 11 | 3 | 0 | 4 | 4 | 17 |
| BF16 1.25 | 187.50 | 11 | 4 | 0 | 3 | 4 | 18 |
| BF16 1.50 | 191.47 | 9 | 3 | 0 | 2 | 4 | 18 |
| Fused INT8 0.75 | 189.24 | 12 | 4 | 0 | 4 | 4 | 14 |
| Fused INT8 1.25 | 217.27 | 9 | 3 | 0 | 2 | 4 | 17 |
| Combined BF16 0.75 | 162.43 | 11 | 3 | 0 | 4 | 4 | 17 |
| Combined BF16 1.25 | 188.71 | 11 | 4 | 0 | 3 | 4 | 18 |
| Swift and GELU lookup BF16 1.25 | 193.09 | 11 | 4 | 0 | 3 | 4 | 18 |

The final Swift run matched all 48 answer hashes for the corresponding BF16 1.25 control. It fell short of 200 tokens/s on this suite.

INT8 at 0.75 gained one GSM8K answer, with 28/48 outputs identical to BF16. That small sample and the high number of capped answers limit conclusions about general quality. All configurations remain experimental.

## Reproduce or verify

Use the [quality setup](QUALITY.md) for the task datasets. Each trial writes a fresh file. The engine trial keeps several models resident simultaneously, so allocator peaks cover the whole process. Archived verification checks pairing and rescoring of short questions, and validates the task records without executing model-generated code again.

```bash
mkdir -p runs
for trial in engines policy precision combined selected tasks combined-tasks selected-tasks; do
  python benchmark_native.py "$trial" "runs/native_${trial//-/_}.jsonl" --datasets ../datasets
done
python -m unittest test_native
```
