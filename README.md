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

Run [Rhine AI Lab’s Basil-1B](https://github.com/Rhine-AI-Lab/basil) on a Mac with MLX. The fast engine combines compiled transformer blocks, GPU-resident latent state and a Metal kernel for vocabulary reduction. A PyTorch runner supports MPS and CPU.

This independent port ships code and benchmark records. It fetches the original inference source and model weights separately. Find the same release on [GitHub](https://github.com/sebahrens/basil-mlx) and [Hugging Face](https://huggingface.co/platon2001/basil-mlx).

## Quickstart

Use an Apple Silicon Mac, native arm64 Python 3.12 and Git. Allow roughly 2 GB for the first checkpoint download, plus space for the Python environment.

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

The example returned `\boxed{4}` on an M3 Ultra. In a new shell, activate the environment and export PYTHONPATH again. The first request includes model loading and compilation.

## Choose a runner

```bash
# Keep the model warm. Each input line produces one JSON record.
printf '%s\n' 'What is 4 times 7?' 'What is 19 minus 6?' | python basil_mlx.py --engine fast --stdin --seed 42

# Allow extra tokens for native reasoning.
python basil_mlx.py --engine fast --think --max-new-tokens 768 'How many minutes are in 2.5 days?'

# Try the alternative checkpoint and decoder.
python basil_mlx.py --engine fast --checkpoint tsd --mode prefix_eb 'What is 15 squared?'

# Reference sampling with automatic MPS selection and CPU fallback.
python basil_mac.py --max-new-tokens 32 'What is 2 + 2? Give only the final number.'
```

Use `--engine fast` explicitly. Omitting it selects eager MLX. Other experimental paths include INT4, INT8, shared prefixes and parallel prefill. The reference runner accepts `--device cpu`. The supplied MLX dependency set targets Apple Silicon.

## Measurements

On an M3 Ultra, the fast engine generated **110.73 tokens/s** across 30 warm short requests, compared with 102.35 for eager MLX. Both produced identical answers on those requests. Both scored 12/30, with eight capped outputs. These timings depend on prompt length, decoder and hardware.

The [reasoning sweep](SWEEP.md) scored 24/30 with thinking at 768 tokens, compared with 12/30 for direct answers at 128. Both the token cap and reasoning setting changed. Check generated code before running it.

- [Apple benchmark results and reproduction commands](APPLE_BENCHMARKS.md)
- [Batched candidate generation](quality_batch.md)
- [Quality evaluation setup](QUALITY.md)
- [Raw measurements](https://github.com/sebahrens/basil-mlx/tree/main/benchmarks)

## Source and attribution

Basil was developed by Rhine AI Lab at the University of Basel. The setup script checks out the inference sources from [commit e3a743a](https://github.com/Rhine-AI-Lab/basil/tree/e3a743a21e294576e3daacb8799cbf51a4f2185c), applies `apple.patch` locally and verifies the resulting Python files. It leaves a modified local source directory untouched. The [base](https://huggingface.co/Rhine-AI/basil-1b) and [TSD](https://huggingface.co/Rhine-AI/basil-1b-tsd) checkpoints are pinned in `basil_mlx.py`. Refer to the original projects for terms covering their source, models and datasets.
