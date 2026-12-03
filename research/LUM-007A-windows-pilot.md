# LUM-007A — Windows pilot observation

Recorded 2026-12-03, 14:23 UTC. Operator-provided benchmark report, not independently reproduced. This is a transcribed summary, not the original JSON. The operator retains the raw report.

- Windows 10 x64; Ollama 0.40.19; Qwen2.5 0.5B Q4_K_M.
- Model digest: `a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67`.
- Corpus SHA-256: `206a9a535c8c35901bfafb2b37bbc78b311c90d777f29ecf86bd929e456d4600`.
- Temperature 0; seed 42; context 2048; max output 64; 3 repetitions.
- 15/15 completed; zero execution errors.
- Median first text: 244.8131 ms; median wall time: 377.2172 ms.
- Median decode rate: 43.9554 tokens/s (includes very short answers).
- Long generation: 53 tokens per trial; median decode rate 30.9202 tokens/s; median wall time 1944.5837 ms.
- Strict exact match: 9/12 (75%). The three mismatches were "Yes." versus "yes"; all 12 simple answers were factually correct on manual inspection, but formatting was not fully compliant. Warmup also failed its strict instruction; open-ended prompt was ambiguous and not scored.
- Cache confound: extraction first-text time 331.9383 ms (24 cached tokens of 48), 56.7227 ms and 55.7260 ms (47/48 cached). Observational association, not a causal estimate.
- Physical energy, RAM peak, accelerator use and full hardware configuration were not recorded. No energy or quality-equivalence claim.

## Ubuntu comparison protocol

Hosted CI is a virtualized environment, not the second independent physical host required by Gate A. The workflow pins the Ollama release and verifies its downloaded archive SHA-256, runtime version, model digest and corpus hash. It uses the original evaluator without changes. Any mismatch fails the run rather than substituting another model. The raw Ubuntu JSON and diagnostics are retained as a workflow artifact for 30 days. No results are claimed until a run completes and the output is inspected.
