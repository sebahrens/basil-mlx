# Basil-1B Apple Silicon speed experiments

The 150 tokens/s target is for a single warm request stream on an M3 Ultra. These are experiments on the pinned base model. The CLI default remains `baseline` and the recommended starting point remains `--engine fast`.

## Run a faster configuration

After [setup](README.md#quickstart), run this in the activated environment.

```bash
export PYTHONPATH=.:src
python basil_mlx.py --engine fused-adaln --draft-cap 1 --free-threshold 0.75 \
  --max-free 16 --max-new-tokens 128 --seed 42 'What is 17 times 23?'
```

Basil revises a block of 32 positions together. The gated sampler commits some low-entropy predictions immediately, then checks speculative tokens with additional model rows. A draft cap of one allows one speculative token plus the verifier row. The two entropy checks bound each immediate prediction and the sum excluding the largest entropy. The standard preset uses 0.15 for both and allows up to six immediate commits. Relaxing the checks saves passes but can freeze mistakes. The 1.0 setting reduced total verifier rows from 4,278 to 1,768 across 48 requests. Only 20 answers matched the unmodified fast decoder exactly.

Use `--free-threshold` (0–2) and `--max-free` (1–32) with gated decoding on fast, packed or fused engines. These controls are incompatible with adaptive drafting and device sampling. Changing the draft limit alone can also change output.

## Paired GPU results

Apple M3 Ultra, macOS 27.2.1, MLX 0.32.5, Torch 2.10, Python 3.12. Each row uses 24 numeric prompts at seeds 42 and 43, direct generation capped at 128 tokens. Timings include prompt formatting, prefill, decoding and synchronization after warmup. Throughput divides total emitted tokens by total request seconds. The scorer requires a stopped answer with a matching final number. Capped answers count as misses. Comparisons are paired within each file. Repeated controls show timing variation. Peak MLX memory includes all resident arms.

| [Draft width](benchmarks/speed_narrow.jsonl) | Tokens/s | Correct / 48 | Capped |
|---|---:|---:|---:|
| 3 | 110.10 | 21 | 13 |
| 2 | 110.17 | 18 | 14 |
| 1 | 117.80 | 21 | 12 |

At width three and six immediate commits, [thresholds 0.15, 0.30 and 0.50](benchmarks/speed_threshold.jsonl) produced 111.05, 115.33 and 118.33 tokens/s with 21, 20 and 19 correct respectively.

| [Fast decoder](benchmarks/speed_gates.jsonl) | Tokens/s | Correct / 48 | Capped |
|---|---:|---:|---:|
| Standard | 105.47 | 19 | 13 |
| Width 1 | 118.60 | 21 | 12 |
| Width 1, threshold 0.75, limit 16 | 161.16 | 20 | 13 |
| Width 1, threshold 1.00, limit 16 | 168.70 | 21 | 12 |

| [Width 1, standard gates](benchmarks/speed_kernels.jsonl) | Tokens/s | Correct / 48 | Capped | Exact vs fast |
|---|---:|---:|---:|---:|
| fast | 119.59 | 21 | 12 | 48 |
| fused | 124.13 | 21 | 12 | 48 |
| packed4 | 130.15 | 20 | 14 | 10 |
| packed8 | 135.55 | 19 | 12 | 29 |

| [Width 1, threshold 1.00, limit 16](benchmarks/speed_combined.jsonl) | Tokens/s | Correct / 48 | Capped | Exact vs fast at these gates |
|---|---:|---:|---:|---:|
| fast | 169.62 | 21 | 12 | 48 |
| fused | 175.25 | 21 | 12 | 48 |
| fused-adaln | 176.48 | 21 | 12 | 48 |
| packed4 | 186.66 | 17 | 15 | 10 |
| packed8 | 194.53 | 19 | 13 | 22 |

`fused` combines QKV layout, rotary embedding and cache append in Metal. `fused-adaln` also combines normalization, conditioning and a gated residual. The small difference between them may be timing noise. `packed4` and `packed8` compile transformer blocks with affine weight quantization in groups of 64. Embeddings, vocabulary projection and cache remain BF16. All are optional values of `--engine`.

The [selected 0.75 configuration](benchmarks/speed_selected.jsonl) reached **166.05 tokens/s** with `fused-adaln` and **161.21** with `fast`. All 48 outputs matched between these two arms. Each scored 20/48, with 13 capped. Most of the speed gain over standard fast comes from sampling fewer rows.

## Independent development questions

Twelve questions per suite were selected by a deterministic hash of the pinned development IDs. Each used seed 42, direct generation and a 128-token limit. The [standard and 1.00 arms](benchmarks/speed_tasks.jsonl) alternated order. The [0.75 arm](benchmarks/speed_tasks075.jsonl) and [fused 0.75 arm](benchmarks/speed_tasks_fused075.jsonl) ran separately on the same inputs. Follow-up comparisons reuse the standard control, so machine conditions can affect small timing differences.

| Decoder | Tokens/s | Correct / 48 | GSM8K | MATH-500 | HumanEval | MBPP | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard fast | 104.73 | 11 | 3 | 0 | 3 | 5 | 16 |
| Fast, width 1, 0.75, limit 16 | 156.73 | 11 | 3 | 0 | 4 | 4 | 17 |
| Fused AdaLN, width 1, 0.75, limit 16 | 163.46 | 11 | 3 | 0 | 4 | 4 | 17 |
| Fast, width 1, 1.00, limit 16 | 166.36 | 9 | 2 | 0 | 3 | 4 | 18 |

At 0.75, fusion matched all 48 answer hashes from the fast engine at the same gate. Only 19/48 hashes matched standard fast. One HumanEval win offset one MBPP loss. The high cap rate and small sample leave quality uncertain, especially for longer reasoning. These development scores informed configuration selection. The confirmation partition was untouched.

## Continuous batching

On [30 paired requests](benchmarks/continuous_mlx.jsonl), four slots raised aggregate throughput from 101.73 to 121.90 tokens/s. Median active throughput per request fell from 108.50 to 33.15 tokens/s. Median time including queueing fell from 5.71 to 5.34 seconds. Exact token sequences agreed on 19/30, numeric correctness fell from 13 to 11, and both hit the cap eight times. This comparison uses the serial candidate sampler with independent token and prefix seeds.

```python
from continuous_mlx import ContinuousEngine, ContinuousRequest, generate_requests

engine = ContinuousEngine()
questions = ["What is 2 + 2?", "What is 17 times 23?"]
requests = [ContinuousRequest(engine.inf.build_prompt(q, 128, think=False), 42, 128)
            for q in questions]
for result in generate_requests(engine, requests, batch_size=4):
    print(engine.inf.decode(result.tokens))
```

The scheduler refills slots at block boundaries and returns results in input order.

## Core ML and the Neural Engine

These optional paths require Apple Silicon, macOS 15 or later, Xcode Command Line Tools and the standard Apple environment. Install the extra dependencies and select an engine.

```bash
python -m pip install -r requirements-coreml.txt
python basil_mlx.py --engine coreml --draft-cap 1 --seed 42 --max-new-tokens 64 'What is 2 + 2?'
```

The first run creates about 2.6 GB of compiled models under `~/Library/Caches/basil-coreml`. Set `BASIL_COREML_CACHE_DIR` to a trusted local directory to relocate this cache. It also contains a native prediction library built locally with clang. Coremltools 9.0 warns about Torch 2.10. Conversion uses the MIL graph builder. Native Objective-C inference copies inputs to Core ML-owned arrays and outputs back synchronously. This fixed a crash when the Python prediction bridge released arrays after returning.

The [compute plan](benchmarks/speed_coreml.plan.json) for CPU_AND_NE preferred the Neural Engine for all 14 transformer layers and the recurrent projection, CPU for the stem, and a mix for the vocabulary head. These are scheduler preferences. We did not trace actual per-operation residency. Full Core ML runs one row at a time, with CPU sampling and logit reduction. Its context is 256 cached positions plus a 32-token block. The CLI rejects larger prompt-plus-output budgets.

| [Six prompts, seed 42, 64 tokens](benchmarks/speed_coreml.jsonl) | Tokens/s | Correct / 6 | Capped |
|---|---:|---:|---:|
| fast, GPU and host sampler | 111.93 | 2 | 3 |
| coreml, CPU and Neural Engine allowed | 17.93 | 0 | 4 |
| ane-prefill, Core ML prompt and GPU decode | 85.96 | 2 | 3 |
| GPU and Metal sampler | 107.61 | 2 | 3 |
| ane-draft, parallel proposal and GPU verification | 99.74 | 1 | 4 |
| [ane-prompt, first proposal uses prompt](benchmarks/speed_prompt.jsonl) | 97.24 | 1 | 4 |

All arms used width one and standard gates. These short trials check feasibility. Full Core ML emitted a stray closing think tag ahead of the correct 4 on the first question, which the strict direct scorer rejected. The MLX memory counter excludes native allocations.

`ane-prefill` transfers up to 256 prompt positions as FP16 K/V to BF16 MLX. The GPU processes the rest. `ane-draft` overlaps proposals with GPU prefix extension, so the first proposal lacks prompt context. The verifier accepted 0/10 tokens. Waiting for the first complete prefix with `ane-prompt` improved this to 2/10 but increased waiting from 0.37 to 0.50 seconds across six requests. Both use the GPU beyond the drafter’s context. All Core ML paths require gated decoding.

## Would a native host loop help?

A [separate instrumented run](benchmarks/speed_profile.jsonl) of the 0.75 fused configuration on 24 prompts at seed 42 spent 9.607 of 9.907 seconds in explicit `mx.eval` calls. These calls include scheduling, execution and waits. The forward and cache columns include evaluation time. Time outside those two methods was 0.081 seconds. At unchanged evaluation time, removing all other work would take 1,743 tokens from 175.9 to 181.4 tokens/s. That estimate applies only to host overhead outside evaluation. A native engine that changes command scheduling, kernel fusion or the number of passes could change evaluation time as well. The [follow-up Swift sampler and Metal tests](NATIVE_SPEED.md) measure this directly for Swift. Rust remains untested.

## Reproduce

Use fresh output filenames. Each speed script supports `--verify` for archived rows. For the development questions install the [quality dependencies and pinned datasets](QUALITY.md). Code grading requires macOS Seatbelt. Task logs retain case IDs and answer hashes, so verification checks pairing and recorded statuses. Regrading requires generation.

```bash
mkdir -p runs
for trial in narrow threshold speed kernels combined selected; do
  python benchmark_apple_speed.py "$trial" "runs/$trial.jsonl"
done
python benchmark_speed_tasks.py ../datasets runs/tasks.jsonl
python benchmark_speed_tasks.py ../datasets runs/tasks075.jsonl --candidate gate075 --candidate-only
python benchmark_speed_tasks.py ../datasets runs/tasks_fused075.jsonl --candidate adaln075 --candidate-only
python benchmark_speed_tasks.py ../datasets runs/tasks.jsonl --verify runs/tasks075.jsonl runs/tasks_fused075.jsonl
python benchmark_continuous.py --output runs/continuous.jsonl
python benchmark_coreml.py runs/coreml.jsonl
python benchmark_coreml.py runs/coreml.jsonl --prompt-arm runs/prompt.jsonl
python profile_apple_speed.py runs/profile.jsonl
```
