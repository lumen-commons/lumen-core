# LUM-011 — Windows pilot results (2026-12-03)

Transcribed from operator-supplied completed JSON (not a raw archive). Corpus SHA-256 `582b1a4daa190482f2b9b51dbadb845b9fc0ba925ea5979226cd1476461d26ec`; Qwen 2.5 1.5B Q4_K_M digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`, Ollama 0.40.19. Windows node previously identified as Intel i5-2400. 40 distinct tasks, 2 reversed-order rounds, 160 requests, zero reported errors.

| Round | Policy | Correct / 40 | Elapsed (s) | Deterministic correct / calls | Incorrect abstentions |
|---|---|---:|---:|---:|---:|
| 1 | LLM only | 10 | 82.480940 | 0/0 | 25 |
| 1 | Hybrid | 22 | 55.598364 | 14/14 | 16 |
| 2 | Hybrid | 22 | 52.785603 | 14/14 | 16 |
| 2 | LLM only | 10 | 83.519630 | 0/0 | 25 |

Aggregate elapsed: 166.000570 s baseline, 108.383967 s hybrid (~34.71% reduction); 35% fewer model calls; observed normalized exact-answer score 25% vs 55%. Relative pilot gate passed both rounds; absolute quality remains inadequate. Correct abstentions count as correct; 8/40 per policy. Some valid full-sentence answers were rejected by conservative matcher. Only 14 unique deterministic tasks (28 executions). New authored synthetic corpus with supported grammar deliberately represented; not blinded external validation. No energy measurement. Do not equate elapsed reduction with electrical savings. Freeze dispatch architecture as experimental reference.
