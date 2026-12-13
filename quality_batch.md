# Independently seeded MLX candidates

`quality_batch.measure_batch` accepts one prompt and a sequence of candidate seeds.
It returns one row per seed, in the supplied order, using the fields from
`quality_metrics.measure`. The rows repeat the batch wall time and GPU peak
allocation. Count those fields once per batch when aggregating measurements.
`batch_passes` counts joint model calls, while `passes` counts each candidate's
participation.

`generate_candidates` accepts pre-encoded prompt IDs and returns each candidate's
tokens and decoder stats. The gated order-free presets use a single shared KV
cache for complete prompt blocks, generated with a dedicated `prefix_seed`.
Candidate token draws and recurrent noise use separate row-local generators.
The scheduler combines active verifier nodes into joint backbone calls and
selects each node's cache and latent row. A candidate that reaches EOS leaves
the active set, and subsequent cache writes contain only surviving candidates.

## Verification and timing

Run `python -m unittest -v test_quality_batch` and
`python benchmark_quality_batch.py` in the Basil Apple Silicon environment.
Controlled cases cover sizes 1, 2, and 4, input seed order, row-specific noise,
and cache and latent isolation when candidates finish at different blocks.
The GPU benchmark also changed one candidate seed in a pair and verified that
the other candidate's outputs and verifier stats stayed the same.

| Candidates | Serial seconds | Batched seconds | Serial → batched answer tokens/s | Serial → batched GPU peak |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.233 | 0.229 | 17.2 → 17.4 | 2.55 → 2.55 GiB |
| 2 | 0.460 | 0.385 | 17.4 → 20.8 | 2.55 → 2.99 GiB |
| 4 | 0.921 | 0.724 | 17.4 → 22.1 | 2.55 → 3.69 GiB |

One warm arithmetic prompt on Apple M3 Ultra, MLX 0.32.5, with a 48-token
budget. All candidates completed with four answer tokens and matched their
same-seed serial result. Serial runs use the same per-candidate seed policy
as packed runs. The recorded throughput measures answer tokens only and the
results cover short completions. [Raw results](benchmarks/quality_batch_results.jsonl)
