# LUM-013B — Explicit N-gram configuration

Operator-supplied LUM-013A Windows report: llama.cpp build 13044 (d9fdc03b8), Qwen 0.5B, 2 threads, 32 requests. Baseline 58.8037 s, ngram-simple 59.3193 s, 14/16 exact matches, 166 proposed and 42 accepted tokens among six requests with counters; ten requests with missing counters. Same Portuguese reasoning prompt diverged in both rounds. No energy measurement. Report not independently reproduced.

Correction: upstream common/common.h and common/arg.cpp at d9fdc03b8 define N-gram lookup length 12 and draft length 48 by default. LUM-013A passed --spec-draft-n-max 4, which configures the separate draft-model parameter, not N-gram size M. Do not retroactively label the first run as N-gram M=4. Source: https://github.com/ggml-org/llama.cpp/blob/d9fdc03b8/common/arg.cpp and https://github.com/ggml-org/llama.cpp/blob/d9fdc03b8/common/common.h.

LUM-013B explicitly uses N=12, M=4 and min_hits=1 for both simple and map-k. Keep N and minimum hits unchanged from original defaults to isolate the shorter draft length and compare algorithms. Same target and prompts, 3 cyclic rounds, 72 measured requests. CPU only. No draft model needed. The repeated prompts are exploratory, not an independent holdout. Missing metrics stay missing; positive draft counts demonstrate speculation occurred even if other counters are absent. Exact speed gate and telemetry-complete pilot gate reported separately. Neither gate implies quality or energy equivalence. Prior negative report retained; no adaptive controller activation.

Run:
    py -m unittest discover -s tests -p test_token_benchmark.py -v
    py -m lumen.token_benchmark --server PATH --target MODEL --compare-map --lookup 12 --hits 1 --k 4 --threads 2 --context 1024 --tokens 64 --out lum-013b.json

No real LUM-013B result yet. Retain raw JSON and logs. If a candidate passes exact speed gate, verify counter semantics for the exact build and use a new workload before physical electrical testing.
