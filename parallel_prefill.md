# Parallel block-masked prompt prefill

Run `python parallel_prefill.py` in Basil's Apple Silicon environment. The runner
writes the prefill trials and parity checks to
[parallel_prefill_results.jsonl](benchmarks/parallel_prefill_results.jsonl) and the paired decoder
outputs to [parallel_prefill_quality.jsonl](benchmarks/parallel_prefill_quality.jsonl).

A query can see every token in its 32-token block and all preceding tokens.
Each parallel pass handles up to 256 query tokens and shares one Boolean mask
across all heads and layers. At longer contexts the chunk shrinks to keep the
mask at or below 1 MiB. A single block uses the original unmasked path.

## Warm prefill

Apple M3 Ultra, MLX 0.32.5, pinned Basil-1B BF16 weights. Times are medians of
three warm paired trials with alternating run order. The timer covers extending
an empty cache and synchronizing. Both paths take the same prepared noise slice
at each token, excluding random generation from these timings. Peak memory is
the increase over the active allocation just before prefill.

| Prompt tokens | Sequential | Parallel | Backbone passes | Peak increase, sequential / parallel |
| --- | ---: | ---: | ---: | ---: |
| 32 | 14.59 ms | 14.61 ms | 1 → 1 | 73 / 73 MiB |
| 512 | 246.12 ms | 93.88 ms | 16 → 2 | 221 / 538 MiB |
| 4,096 | 8.00 s | 0.97 s | 128 → 16 | 1,224 / 1,977 MiB |

The 4,096-token trials varied from 2.86 to 9.24 s sequentially and from 0.90 to
1.56 s in parallel. All three paired trials favored parallel prefill.

## Parity and quality

First-block top-1 predictions agreed at all 32 positions for each prompt
length under matched recurrent noise. K/V and prediction tensors were exact
at 32 tokens. At 512 and 4,096 tokens respectively, K/V RMS errors were
0.0180/0.0194 and 0.0203/0.0185 across all 29 slots. The largest absolute K/V
errors at 4,096 tokens were 5.06/5.08. First-block logit RMS errors were
0.0444 and 0.0367. Mutating every token in the last block of a masked
chunk left K/V for all earlier positions bit-identical, including positions
in a pre-existing cached block.

On three 448-token lookup prompts using `gated_of` and seed 42, median
end-to-end latency was 0.590 s sequentially and 0.429 s with parallel prefill.
Two answers were text-identical. The strict final-number scorer accepted one
sequential answer and two parallel answers. Both variants returned the correct
number in prose on the second case, which the scorer rejected. On the third
case, sequential decoding stated the correct number, then repeated prompt
text until the 128-token cap. The parallel variant stopped with a boxed answer.
Chunking changes the live recurrent random stream and can affect completion
length under the same initial seed.
