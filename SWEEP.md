## Paired budget sweep

Accuracy counts caps as failures. The interval is the 95% paired bootstrap difference in percentage points versus direct 128, resampling prompts with both seeds together. Time and generated tokens are means per request.

|Task|Think|Cap|Correct|EOS|Tokens|Seconds|Delta (95% CI)|
|---|---|---:|---:|---:|---:|---:|---:|
|all|False|128|12/30|22|73.8|0.663|+0.0 [0.0, 0.0]|
|all|True|128|12/30|14|106.1|0.851|+0.0 [-26.7, 26.7]|
|all|False|384|16/30|30|89.3|0.839|+13.3 [0.0, 30.0]|
|all|True|384|23/30|28|145.1|1.247|+36.7 [13.3, 60.0]|
|all|False|768|16/30|30|89.3|0.839|+13.3 [0.0, 30.0]|
|all|True|768|24/30|30|149.4|1.314|+40.0 [20.0, 63.3]|
|all|False|1536|16/30|30|89.3|0.839|+13.3 [0.0, 30.0]|
|all|True|1536|24/30|30|149.4|1.314|+40.0 [20.0, 63.3]|
|all|False|4096|16/30|30|89.3|0.839|+13.3 [0.0, 30.0]|
|all|True|4096|24/30|30|149.4|1.314|+40.0 [20.0, 63.3]|
|arithmetic|False|128|8/10|10|61.8|0.612||
|arithmetic|True|128|8/10|8|86.0|0.717||
|arithmetic|False|384|8/10|10|61.8|0.612||
|arithmetic|True|384|10/10|10|88.4|0.748||
|arithmetic|False|768|8/10|10|61.8|0.612||
|arithmetic|True|768|10/10|10|88.4|0.748||
|arithmetic|False|1536|8/10|10|61.8|0.612||
|arithmetic|True|1536|10/10|10|88.4|0.748||
|arithmetic|False|4096|8/10|10|61.8|0.612||
|arithmetic|True|4096|10/10|10|88.4|0.748||
|code|False|128|0/8|8|18.1|0.272||
|code|True|128|2/8|4|103.5|0.864||
|code|False|384|0/8|8|18.1|0.272||
|code|True|384|5/8|8|144.0|1.149||
|code|False|768|0/8|8|18.1|0.272||
|code|True|768|5/8|8|144.0|1.149||
|code|False|1536|0/8|8|18.1|0.272||
|code|True|1536|5/8|8|144.0|1.149||
|code|False|4096|0/8|8|18.1|0.272||
|code|True|4096|5/8|8|144.0|1.149||
|reasoning|False|128|4/12|4|121.0|0.967||
|reasoning|True|128|2/12|2|124.5|0.953||
|reasoning|False|384|8/12|12|159.7|1.408||
|reasoning|True|384|8/12|10|193.0|1.728||
|reasoning|False|768|8/12|12|159.7|1.408||
|reasoning|True|768|9/12|12|203.9|1.895||
|reasoning|False|1536|8/12|12|159.7|1.408||
|reasoning|True|1536|9/12|12|203.9|1.895||
|reasoning|False|4096|8/12|12|159.7|1.408||
|reasoning|True|4096|9/12|12|203.9|1.895||

86 measured requests. Larger aligned caps reuse earlier EOS records including their timings. The engine rejects prompt truncation. No prompts were truncated.

## Evaluation profiles

Use the smallest thinking cap tied for the highest accuracy, 768 tokens. Keep the original 128-token direct control. The 384-token thinking arm missed one additional answer and capped twice. These are smoke prompts, including code tracing, and cannot establish generalization to held-out tasks.

On Apple M3 Ultra with BF16 MLX, from the repository root in the benchmark environment, both commands reproduced the boxed answer 4 for case 0 at seed 42 (4 and 10 tokens respectively). Both used all 32 formatted prompt tokens. The quality runner records context overflows separately. For arbitrary long CLI inputs use the quality runner to guard against prompt clipping.

```bash
PYTHONPATH=.:src python basil_mlx.py --engine fast --mode gated_of --seed 42 --max-new-tokens 128 "What is 2 + 2? Give only the final number."
PYTHONPATH=.:src python basil_mlx.py --engine fast --mode gated_of --seed 42 --max-new-tokens 768 --think "What is 2 + 2? Give only the final number."
```

To regenerate in a clean directory with the repository and src on PYTHONPATH, run the quality_sweep module and then quality_sweep_report. The sweep opens its JSONL file exclusively to protect existing runs.
