# LUM-012A — Windows resource pilot results and decision gate

Date: 2026-12-03. Transcribed from the operator-provided complete report; raw JSON not archived in this commit. Corpus SHA-256 `582b1a4daa190482f2b9b51dbadb845b9fc0ba925ea5979226cd1476461d26ec`; Qwen2.5 1.5B Q4_K_M digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`; Ollama 0.40.19. Same 40 synthetic prompts as LUM-011; two reversed-order rounds; all 160 requests completed; no reported errors.

| Round | Policy | Correct / 40 | Workload elapsed s | Host busy CPU-s | Idle-adjusted host CPU-s estimate |
|---|---|---:|---:|---:|---:|
| 1 | Hybrid | 22 | 48.449471 | 190.296875 | 153.357215 |
| 1 | LLM only | 10 | 77.984030 | 308.203125 | 264.338923 |
| 2 | LLM only | 10 | 89.762168 | 356.046875 | 278.652125 |
| 2 | Hybrid | 22 | 55.724719 | 219.625000 | 185.886326 |

Totals: 664.25 vs 409.921875 host CPU-seconds; ~38.29% reduction. 167.746198 vs 104.174191 workload seconds; ~37.90% reduction. 20 vs 44 correct scored outcomes (including correct UNKNOWNs), 33.2125 vs 9.3164 CPU-seconds per correct outcome (~71.95% reduction). 80 vs 52 model calls. Idle-adjusted estimates: 542.991048 vs 339.243542 CPU-seconds (~37.52% reduction). Resource gate passed for this corpus. All metrics are host-wide, not Ollama-only. No measured electricity. A high instantaneous CPU utilization is compatible with fewer total CPU-seconds.

## Reality check and research decision

- The workload contains a deliberately chosen share of deterministic tasks. This is a conditional efficiency result, not a population-wide improvement. The 25% baseline is weak, and the 55% hybrid objective score and 40% non-UNKNOWN coverage do not support general-purpose use.
- The model prompt and answer matcher may both depress measured scores. Separate semantic correctness from output-format compliance. Establish a competent local LLM baseline with matched quality; do not select prompts on final evaluation data.
- Deterministic tool execution, model routing and distributed inference are established techniques. The intended contribution must be tested: whole-request energy-aware placement on reused heterogeneous devices, at comparable useful output quality, with network and idle overhead included. No novelty or environmental benefit is yet demonstrated.
- Freeze routing changes. Preserve existing benchmark results and draft branches. No new synthetic router benchmarks to support the same claim.
- Next: use LUM-008 on two authorized physical hosts, comparing fixed local and remote execution at matched model digest, runtime options, workload and output quality. Measure latency and network overhead, and record availability and host resource usage; do not describe request routing as splitting a model.
- In parallel obtain a suitable wall electricity meter, preferably a logging meter, and execute LUM-012B as documented. For a two-host experiment include both machines' energy, including the idle node where applicable, and relevant network equipment. Report gross and idle-adjusted separately; do not claim a saving using CPU seconds alone. Hardware availability, meter availability, and independently authored workload are unresolved.
- Stop general-purpose deployment until an independent task set and a calibrated, competent baseline establish useful quality. Reopen router design only after a measured bottleneck or a failed preregistered gate. If two-host routing costs more energy or misses latency/quality constraints, retain local execution as the default. No purchases of new compute hardware for this experiment.

Reference implementations and research to compare: llama.cpp RPC (https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md), RouteLLM (https://github.com/lm-sys/RouteLLM), and measured-energy routing research (https://arxiv.org/abs/2609.23085). These establish relevant prior art, not equivalence to LUMEN or proof of its originality.
