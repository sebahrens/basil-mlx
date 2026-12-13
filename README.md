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

**[GitHub · Code and issues](https://github.com/sebahrens/basil-mlx)** · **[Hugging Face · Model card and files](https://huggingface.co/platon2001/basil-mlx)** · [Benchmarks](https://github.com/sebahrens/basil-mlx/blob/main/APPLE_BENCHMARKS.md)

Run [Rhine AI Lab’s Basil-1B](https://github.com/Rhine-AI-Lab/basil) locally on an Apple Silicon Mac. This independent port uses MLX and Metal for GPU inference. A PyTorch runner also supports MPS and CPU.

**Start with `--engine fast`.** It reached **110.73 tokens/s** on an M3 Ultra across 30 warm requests. It combines compiled transformer blocks, GPU-resident latent state and a Metal kernel for vocabulary reduction.

**For a faster experiment**, try `--engine fused-adaln --draft-cap 1 --free-threshold 0.75 --max-free 16`. On the M3 Ultra it reached **166.05 tokens/s** on short questions and **163.46 tokens/s** on 48 separate math and code tasks. The latter scored 11/48, tying standard fast but solving different problems. The [paired speed and quality report](APPLE_SPEED.md) also covers packed weights, continuous batching and the Core ML Neural Engine prototypes.

The [Swift and Metal experiments](NATIVE_SPEED.md) compare native sampling, cache scheduling, additional BF16 kernels and fused 8-bit inference. At the same 0.75 setting, `--engine fused8` reached 197.78 tokens/s on short questions and 189.24 on math and code. Changing precision changed some answers.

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

Each line of `prompts.txt` should contain one complete prompt. Use either new sampler option with `--engine fast` or `--engine hybrid` and the default Gated-OF decoder. Choose at most one of `--draft-cap`, `--adaptive-draft` and `--device-sampler`. See the [speed and quality comparisons](MAC_TUNING.md) for tradeoffs.

### Keep the model warm

Use `--stdin` to load the model once and handle one independent prompt per line.

```bash
printf '%s\n' 'What is 4 times 7?' 'What is 19 minus 6?' | python basil_mlx.py --engine fast --stdin --seed 42 --max-new-tokens 128
```

Each nonempty line produces a JSON record with `text`, `tokens`, `finish_reason` and `request_s`. The first record also includes `load_s`. With `--think`, use `final_answer` for the extracted answer. A `length` finish means the output hit the token cap and may be incomplete.

## Speed and answer quality

Measured on an Apple M3 Ultra with Python 3.12.13, MLX 0.32.5 and PyTorch 2.10.0. The [paired speed comparison](https://github.com/sebahrens/basil-mlx/blob/main/benchmarks/fast_mlx.jsonl) used 15 short numeric-answer prompts, two seeds and a 128-token cap. Warm timings exclude model loading.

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
