# Basil-1B on Apple M3 Ultra

Tested on macOS 27.2.1 with Python 3.12.13, MLX 0.32.5 and PyTorch 2.10.0.
All trials used the pinned base checkpoint, batch size one request, thinking disabled
and a 128-token budget unless specified. The [setup guide](README.md#quickstart)
covers installation.

## Comparing runners

The [expanded comparison](benchmark_mac_expanded.md) used 15 numeric-answer problems
and two seeds. FP32 MPS ancestral decoding took 95.63 seconds and eager BF16 MLX
Gated-OF took 21.92 seconds. Both scored 12/30. MPS reached the length cap 10 times
and MLX eight times. Across unique prompts, the paired 95% bootstrap interval for the
accuracy difference spans −13.3 to +13.3 percentage points. Both scored zero on the
four Python-output questions across two seeds. These data support timing conclusions
much more strongly than accuracy claims.

The [controlled comparison](benchmarks/benchmark_controlled.jsonl) isolates changes on six prompts
at seed 42. Median warm time was 3.718 s for MPS FP32 ancestral, 2.187 s for MPS FP32
Gated-OF, 1.791 s for MPS BF16 Gated-OF and 0.846 s for MLX BF16 Gated-OF.
Correct counts were 4, 4, 3 and 4 out of six, with 1, 1, 2 and 1 capped respectively.

## Combined fast engine

The [30 paired warm runs](benchmarks/fast_mlx.jsonl) combined compiled blocks, GPU-resident
verifier latents and Metal reduction. Eager MLX took 21.641 s at 102.35 tokens/s,
and the combined path took 20.003 s at 110.73 tokens/s. Median latency moved from
0.808 to 0.751 s. All 30 decoded answers matched exactly, including the eight capped
responses. Both scored 12/30. The first invocation can be slower due to compilation.

The separate [draft-cap sweep](benchmarks/benchmark_draft_width.jsonl) used eager MLX at seed 42.
Caps 3, 5, 7 and 11 took 0.751, 0.834, 0.864 and 0.880 s median, with 7, 6, 5 and 6
correct out of 15. Four answers hit the cap in each arm. Cap 3 reduced verifier rows
per accepted position from 0.977 to 0.874 versus cap 11. Its total time advantage
was smaller, 10.629 vs 10.897 s. The combined fast-engine comparison used cap 11.

## Individual changes

Time columns below are totals for the same requests within each row. Warm timing
excludes loading. Each row has its own baseline. Trials run at different times and
with different seed counts, so compare within a row. Quality counts include capped
answers in the denominator. A matching answer means identical decoded text.

| Trial | Requests | Eager → candidate | Output checks |
| --- | ---: | ---: | --- |
| [Compiled blocks](benchmarks/compiled_mlx_requests.jsonl) | 12 | 8.075 → 7.663 s | 12 matched, 8 correct each. Initial compilation took 1.375 s in the block test. |
| [GPU latent state](benchmarks/benchmark_latent.jsonl) | 12 | 8.127 → 8.048 s | 12 matched, 8 correct each. Avoided at least 257 MB of host conversions. |
| [Metal vocabulary reduction](benchmarks/metal_reduction_decode.jsonl) | 24 | 17.213 → 16.940 s | 24 matched, 14 correct each. At 384 rows the isolated reduction used 0.92 MiB extra versus 384 MiB. |
| [Shared prefix](benchmarks/shared_prefix_requests.jsonl) | 12 | Median 0.797 → 0.813 s | 12 matched. At 4,096 prefix tokens and 12 branches, [29 attention calls](benchmarks/shared_prefix_attention.jsonl) took 44.02 → 22.89 ms. |
| [Bounded cache](benchmarks/benchmark_chunked_cache.jsonl) | 6 | 4.225 → 4.241 s | 6 matched. Median 4,096-token prefill fell from 2.797 to 2.469 s. |
| [Block-masked prefill](parallel_prefill.md) | 3 | Median 0.590 → 0.429 s | 2 matched. 1 → 2 correct on long lookups. At 512 tokens prefill took 246 → 94 ms, using 221 → 538 MiB extra. |
| [Conditioning table](benchmarks/benchmark_tables.jsonl) | 12 | 8.112 → 8.303 s | 10 matched, 8 correct each. Table build took 73 ms and 11.6 MB. |
| [Native RoPE](benchmarks/benchmark_tables.jsonl) | 12 | 8.112 → 8.174 s | 10 matched, 8 correct each. Long-offset RMS error below 0.0032. |
| [Committed EOS](benchmarks/benchmark_early_stop.jsonl) | 12 | 8.041 → 8.081 s | 12 matched, 8 correct each. Both required 250 passes. |
| [INT8](benchmarks/benchmark_quantized.jsonl) | 15 | 10.955 → 10.307 s | 10 matched, 6 correct and 4 capped each. |
| [INT4](benchmarks/benchmark_quantized.jsonl) | 15 | 10.955 → 9.953 s | 2 matched, 6 correct each. Caps increased from 4 to 5. |

Quantization reduced [loaded model memory](benchmarks/benchmark_quantized.json) from 2.00 GB
to 1.34 GB at eight bits and 0.99 GB at four bits. Both start from BF16, so load
peaks still reach about 2 GB. Interleaved trials hold several models in memory.
Use the isolated measurements for memory planning.

[Warm stdin](benchmarks/mlx_stdin_results.jsonl) delivered its first response in 1.96 s including
process startup. The repeated question matched the standalone answer across an
intervening longer prompt. [Preset trials](benchmark_presets.md) measured 0.880 s
median for Gated-OF, 0.957 s for Prefix-EB and 2.025 s for lossless. The latter two
answered one additional arithmetic question correctly out of 15.

## Reproduction

Run from the checkout with the Apple environment active. These commands write fresh
results, so use a separate checkout to preserve archived measurements.

```bash
export PYTHONPATH=src
python -m unittest test_benchmark_quality test_parity test_mlx_stdin
python benchmark_mac.py --expanded > expanded.jsonl
python report_benchmark_quality.py expanded.jsonl
python benchmark_controlled.py > controlled.jsonl
python benchmark_presets.py --output presets.jsonl
python benchmark_draft_width.py --output drafts.jsonl
python benchmark_quantized.py
python benchmark_tables.py
python benchmark_latent.py
python fast_mlx.py
```

The [profiler](profile_mlx.py) separates synchronized component measurements from
warm request medians. [Parity tests](test_parity.py) control the Torch and MLX
recurrent noise and reject a deliberately corrupted cache. The complete-output
scorer checks final numeric answers and records truncation separately. Seeded
Torch and MLX inference can draw different noise even at the same seed.
