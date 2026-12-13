---
base_model:
- Rhine-AI/basil-1b
- Rhine-AI/basil-1b-tsd
tags:
- mlx
- apple-silicon
- diffusion
- inference
---

# Basil-1B for Apple Silicon

**[GitHub · Code and issues](https://github.com/sebahrens/basil-mlx)** · **[Hugging Face · Model card and files](https://huggingface.co/platon2001/basil-mlx)** · [Latest benchmarks](https://github.com/sebahrens/basil-mlx/blob/main/NATIVE_SPEED.md)

Run [Rhine AI Lab’s Basil-1B](https://github.com/Rhine-AI-Lab/basil) locally on an Apple Silicon Mac. This independent port uses MLX and Metal for GPU inference. A PyTorch runner also supports MPS and CPU.

**Start with `--engine fast`** for a simple GPU setup. On an 80-core M3 Ultra, the experimental Swift sampler with BF16 Metal kernels reached **201.55 tokens/s** on short questions and **193.09 tokens/s** on math and code. Fused INT8 at the more conservative 0.75 threshold scored highest on both small test sets. [Compare speed and answer quality](#speed-and-answer-quality) before choosing a configuration.

Setup fetches the upstream Python source. The first run downloads the [base checkpoint](https://huggingface.co/Rhine-AI/basil-1b) separately, about 2 GB. You can use either repository as your checkout.

## Quickstart

You’ll need Git and native ARM64 Python 3.12. Run these commands in Terminal.

```bash
git clone https://github.com/sebahrens/basil-mlx.git
cd basil-mlx
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-apple.txt
python setup_basil.py
export PYTHONPATH=.:src
python basil_mlx.py --engine fast --seed 42 --max-new-tokens 128 'What is 2 + 2? Give only the final number.'
```

The example printed `\boxed{4}` followed by a token count and elapsed time on the test Mac. The first call also loads weights and compiles kernels. To clone from Hugging Face instead, use `git clone https://huggingface.co/platon2001/basil-mlx` for the first command.

In a new Terminal session, return to the checkout and restore the environment.

```bash
cd basil-mlx
source .venv/bin/activate
export PYTHONPATH=.:src
```

## Choose a runner

| Goal | Command or option |
| --- | --- |
| Short interactive answers | `python basil_mlx.py --engine fast "Your question"` |
| More room for reasoning | Add `--think --max-new-tokens 768` |
| Compare eager MLX | Use `--engine baseline`, the default when omitted |
| Try the [TSD checkpoint](https://huggingface.co/Rhine-AI/basil-1b-tsd) | Add `--checkpoint tsd --mode prefix_eb`. This downloads a second checkpoint. |
| Run the 32-step PyTorch reference | `python basil_mac.py "Your question"` selects MPS when available and falls back to CPU. Add `--device cpu` to force CPU. |

### Try the latest runners

The Swift sampler handles token selection and verification. The model still runs on the GPU through MLX. Install Xcode Command Line Tools for `swiftc`. The first Swift run compiles a local library. The INT8 runner uses packed transformer weights with BF16 activations and cache.

```bash
# BF16 with Swift sampling and fused residual and GELU kernels
python basil_mlx.py --engine lookup --swift-sampler --draft-cap 1 \
  --free-threshold 1.25 --max-free 16 --early-stop --seed 42 \
  --max-new-tokens 128 'What is 17 times 23?'

# Fused INT8 with the more conservative threshold
python basil_mlx.py --engine fused8 --draft-cap 1 --free-threshold 0.75 \
  --max-free 16 --seed 42 --max-new-tokens 128 'What is 17 times 23?'
```

Basil predicts 32 positions together. A higher entropy threshold lets it commit more tokens before checking the next draft. This can save passes and lock in mistakes. The faster settings remain opt-in.

### Try the Mac optimizations

Run `python setup_basil.py` again if upgrading from the first release. These options keep the original defaults intact.

```bash
# Fast decoding with parallel prefill for long prompts.
python basil_mlx.py --engine hybrid --stdin --max-new-tokens 128 < prompts.txt

# Adjust speculative width using recent verifier decisions.
python basil_mlx.py --engine fast --adaptive-draft 'What is 15 percent of 240?'

# Keep verification and draft construction on the Apple GPU.
python basil_mlx.py --engine fast --device-sampler 'What is 17 times 23?'
```

Each line of `prompts.txt` should contain one complete prompt. Use either `--adaptive-draft` or `--device-sampler` with `--engine fast` or `--engine hybrid` and the default Gated-OF decoder. Choose at most one of `--draft-cap`, `--adaptive-draft` and `--device-sampler`. See the [speed and quality comparisons](MAC_TUNING.md) for tradeoffs.

### Keep the model warm

Use `--stdin` to load the model once and handle one independent prompt per line.

```bash
printf '%s\n' 'What is 4 times 7?' 'What is 19 minus 6?' | python basil_mlx.py --engine fast --stdin --seed 42 --max-new-tokens 128
```

Each nonempty line produces a JSON record with `text`, `tokens`, `finish_reason` and `request_s`. The first record also includes `load_s`. With `--think`, use `final_answer` for the extracted answer. A `length` finish means the output hit the token cap and may be incomplete.

## Speed and answer quality

We measured warm, single-request throughput on an Apple M3 Ultra with an 80-core GPU, Python 3.12.13, MLX 0.32.5 and PyTorch 2.10.0. Each suite had 48 requests with a 128-token cap. Short questions used 24 prompts at two seeds. Math and code used 12 development questions each from GSM8K, MATH-500, HumanEval and MBPP. Capped answers count as misses.

| Runner and entropy threshold | Short tokens/s | Correct / 48 | Math and code tokens/s | Correct / 48 |
| --- | ---: | ---: | ---: | ---: |
| BF16 fused AdaLN, 0.75 | 170.50 | 20 | 160.75 | 11 |
| BF16 fused AdaLN, 1.25 | 197.90 | 18 | 187.50 | 11 |
| BF16 Swift + GELU lookup, 1.25 | 201.55 | 18 | 193.09 | 11 |
| Fused INT8, 0.75 | 197.78 | 22 | 189.24 | 12 |
| Fused INT8, 1.25 | 225.62 | 16 | 217.27 | 9 |

These rows come from separate trials. In the paired short-question comparison at 1.25, Swift with the lookup kernel improved throughput from 195.72 to 201.55 tokens/s and preserved all 48 answers. Most of the gain over the 0.75 BF16 runner came from relaxing the threshold. The fastest INT8 setting lost six short answers and three math and code answers compared with INT8 at 0.75.

See the [native benchmark report](https://github.com/sebahrens/basil-mlx/blob/main/NATIVE_SPEED.md) for individual kernel timings, raw records and reproduction commands. The [earlier Apple experiments](https://github.com/sebahrens/basil-mlx/blob/main/APPLE_SPEED.md) cover continuous batching and the Core ML Neural Engine prototypes.

### Earlier eager and fast comparison

The [paired speed comparison](https://github.com/sebahrens/basil-mlx/blob/main/benchmarks/fast_mlx.jsonl) used 15 short numeric-answer prompts, two seeds and a 128-token cap. Warm timings exclude model loading.

| MLX engine | Throughput | Median latency | Correct | Hit cap |
| --- | ---: | ---: | ---: | ---: |
| Eager | 102.35 tokens/s | 0.808 s | 12/30 | 8/30 |
| Fast | 110.73 tokens/s | 0.751 s | 12/30 | 8/30 |

Both engines produced identical answers on all 30 requests. In a separate [reasoning sweep](https://github.com/sebahrens/basil-mlx/blob/main/SWEEP.md) at the **same 768-token cap**, direct generation scored 16/30 in 0.84 seconds per request on average. Thinking scored 24/30 in 1.31 seconds. These small tests give a starting point for choosing settings. Check accuracy and latency on your own prompts before deploying.

- [Reproduce the Apple benchmarks](https://github.com/sebahrens/basil-mlx/blob/main/APPLE_BENCHMARKS.md)
- [Explore batched candidate generation](https://github.com/sebahrens/basil-mlx/blob/main/quality_batch.md)
- [Run GSM8K, MATH-500, HumanEval and MBPP evaluations](https://github.com/sebahrens/basil-mlx/blob/main/QUALITY.md)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python cannot import `basil_infer` | Run `python setup_basil.py` from the checkout and export `PYTHONPATH=.:src` in the current shell. |
| MLX cannot install | Run `python -c 'import platform; print(platform.machine(), platform.python_version())'` inside the virtual environment. Expect `arm64` and Python 3.12.x. |
| Setup reports an unexpected `src` directory | Preserve local changes by moving that directory aside, then rerun setup. |
| Thinking produces an empty answer | Increase `--max-new-tokens` from the default 64. Reasoning and the final answer share the budget. |

For reproducible issues, [open a GitHub issue](https://github.com/sebahrens/basil-mlx/issues) with your Mac chip, macOS version, Python version, command and a non-sensitive example.

## Source and attribution

Rhine AI Lab at the University of Basel developed Basil. [The setup script](https://github.com/sebahrens/basil-mlx/blob/main/setup_basil.py) fetches the inference source at [commit e3a743a](https://github.com/Rhine-AI-Lab/basil/tree/e3a743a21e294576e3daacb8799cbf51a4f2185c), applies the [Apple compatibility patch](https://github.com/sebahrens/basil-mlx/blob/main/apple.patch) locally and verifies the resulting Python files. The [MLX runner](https://github.com/sebahrens/basil-mlx/blob/main/basil_mlx.py) pins both checkpoint revisions. Refer to the upstream projects for terms covering their source, models and datasets.
