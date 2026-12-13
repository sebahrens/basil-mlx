# Mac decoder experiments

These controls are opt-in. Run `python setup_basil.py` after upgrading from the original release. It updates only the sampler in an unmodified previous installation. A locally changed Python source tree is left untouched.

## Draft width

The normal Gated-OF decoder proposes up to 11 tokens. A smaller limit reduces work when the verifier rejects a draft early. Try `--draft-cap 3` for a fixed bound. With `--adaptive-draft`, each request starts at 3. Three fully accepted proposals at the current cap raise it by 2, up to 11. Two consecutive full-width proposals that each waste at least two positions lower it by 2. Shorter proposals do not affect the counters.

| Fast MLX, 48 requests | Tokens/s | Median seconds | Correct | Capped | Exact outputs vs fast | Verifier rows | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 105.59 | 0.784 | 19 | 13 | 48 | 4,278 | 2,438 |
| Fixed 3 | 111.42 | 0.683 | 21 | 13 | 28 | 3,732 | 2,254 |
| Adaptive | 109.84 | 0.697 | 21 | 13 | 31 | 3,916 | 2,457 |

Fixed 3 was faster than adaptive on this sample. Both recovered two misses on the original 15 questions. On the nine additional prompts all three scored 7/18. Changing verifier shapes can change the random draws and the answers. Keep the standard cap for reproducibility. [Draft records](benchmarks/mac_draft.jsonl)

## Parallel prompt processing

`--engine hybrid` uses masked attention when at least 256 uncached prompt tokens are available. The mask preserves visibility within each 32-token block and excludes future blocks. Short prompt extensions and generation use the compiled fast path. Longer prompts are processed in bounded chunks.

| Long lookups, 12 requests | Median at 448 tokens | Median at 1,984 tokens | Correct | Capped | Exact outputs vs fast | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 0.520 s | 1.276 s | 10 | 1 | 12 | 5,909 |
| Hybrid | 0.367 s | 0.642 s | 11 | 0 | 10 | 5,909 |
| Hybrid + adaptive | 0.378 s | 0.643 s | 11 | 0 | 6 | 5,749 |

These are full request times including prompt processing. Hybrid cut total time from 11.52 to 6.86 seconds. The quality sample consists of three synthetic lookups at two lengths and two seeds. The single extra correct answer is insufficient to infer a general accuracy gain. [Prefill records](benchmarks/mac_prefill.jsonl)

## GPU verification

`--device-sampler` keeps ranking, entropy gates, acceptance, and draft construction in a Metal kernel. MLX still needs host decisions to size the next batch. The kernel returns six integers per verifier iteration. The host also reads a short decision for data-dependent initial widths and retrieves the output tokens per block. Lowering the payload alone did not improve throughput.

| Paired run | Tokens/s | Median seconds | Correct | Capped | Output payload to host | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 105.63 | 0.786 | 19/48 | 13 | 1,693,056 B | 2,395 |
| Fast + device sampler | 102.68 | 0.814 | 19/48 | 13 | 37,712 B | 2,394 |
| Hybrid | 25.13 | 0.619 | 11/12 | 0 | 186,240 B | 3,551 |
| Hybrid + device sampler | 25.07 | 0.613 | 11/12 | 0 | 4,160 B | 3,551 |

All answers, termination reasons, token counts, forward passes and verifier row counts matched their paired controls. The payload column counts logical output bytes, not physical memory traffic. For the host sampler this is three 32-bit arrays of 32 elements for each initial and verifier row. For the device sampler it is the measured decision and token-array payload. The GPU uses compensated FP32 arithmetic for gate comparisons. Predictions extremely close to a threshold could still diverge. [Fast records](benchmarks/mac_device.jsonl) · [Hybrid records](benchmarks/mac_combined.jsonl)

## Reproduce

Apple M3 Ultra, macOS 27.2.1, Python 3.12, MLX 0.32.5, base checkpoint, BF16 Gated-OF, one request at a time, direct answers, 128-token output cap and seeds 42 and 43. The short set contains 24 numeric-answer prompts. Each comparison rotates run order and resets both random generators per request. Measurements include prompt formatting, prompt processing and decoding after a warmup. Throughput is total generated tokens divided by total synchronized request time. Capped outputs count as misses. Peak MLX memory includes all resident models in each trial, including two sets of weights for the prefill comparison. Compare memory only within a trial.

From the checkout with the Apple environment active, verify all saved pairs without running inference.

```bash
export PYTHONPATH=.:src
for trial in draft prefill device combined; do
  python benchmark_mac_tuning.py "$trial" "benchmarks/mac_$trial.jsonl" --verify
done
```

For new measurements, use a fresh output file. The runner never overwrites existing results.

```bash
python benchmark_mac_tuning.py prefill prefill-new.jsonl
```

The default engine remains eager MLX. The fast engine still uses the host sampler and the standard draft limit unless explicitly configured. The larger gains were specific to long prompts, and changing prefill or draft width affected output text. Use the hybrid option for long inputs after checking task-specific quality.
