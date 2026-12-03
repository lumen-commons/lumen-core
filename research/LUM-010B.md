# LUM-010B — Resident Model Experiment

Status: prototype; live Windows runs pending.

LUM-010 operator report (3 December 2026): all four 60-request policies completed. Hybrid 37/60, 71.902 s, 14 switches, 24 deterministic requests. Small only 15/60, 37.767 s; large only 23/60, 78.082 s; model selector 21/60, 118.753 s, 31 switches. Hybrid had 9 correct UNKNOWNs and 20 incorrect UNKNOWNs. This is a transcribed summary, not the original report. The low coverage and false abstentions are material failures, not evidence of general reliability. No energy measured.

## Experiment A — model residency

Repeat the exact LUM-010 corpus, shuffle, prompts and scoring with three policies: deterministic + fixed small model; deterministic + fixed large model; original hybrid. The only routing change is fixing the fallback model; the original benchmark behavior is unchanged by the injectable router argument. Compare accuracy across all 60 requests, coverage, correct/incorrect abstentions, elapsed wall time including startup/unload/switch overhead, and model activation count. All start with models unloaded. Fixed policies never switch between models; only one model is requested for inference. Deterministic requests do not trigger inference. A single model may still be evicted by the runtime; record actual load durations. No simultaneous workload on the same host.

One round is a pilot; optional two rounds reverse policy order to reduce order confounding. Each round measures 180 requests (72 deterministic, 108 LLM). The comparison reuses development data and is not independent validation. No scoring or prompt changes in Experiment A.

## Experiment B — prompt diagnostic

For each model, use all twelve original answerable logic questions, with three variants: original instruction, explicit yes/no/UNKNOWN, and forced yes/no. Keep questions, model options and expected answers identical. Randomize item-variant order with fixed seed; warm up each model separately. Total 72 measured generations. Compare paired outcomes, correctness and inappropriate abstentions; preserve raw answers. This tests instruction sensitivity, not a pure isolated effect of one word, since allowed answer set and wording change. All diagnostic questions are answerable, so forced binary output is legitimate here but **must not** be adopted for general missing-information tasks without a separate evaluation containing unanswerable items. Diagnostic results do not alter Experiment A.

Run from repository root:

    py -m unittest discover -s tests -p test_resident_benchmark.py -v
    py -m lumen.resident_benchmark --out lum-010b-windows.json

Optional two rounds:

    py -m lumen.resident_benchmark --rounds 2 --out lum-010b-two-rounds.json

The default run has 252 measured requests including diagnostic, 180 LLM calls and 72 deterministic operations. Console progress and checkpoints after policies. Diagnostic timings are secondary, not used in policy timing. No extra models or dependencies. Use authorized equipment, stop concurrent Ollama workloads, keep original report. CI fixture tests only. If the resident policy reduces latency at equal or higher task accuracy, replicate with different order and an independent workload before deployment. No energy claims. LUM-008 remains blocked on a second physical host.
