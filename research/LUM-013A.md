# LUM-013A — Token efficiency baseline

Compare existing llama.cpp mechanisms, not a new decoder: no speculation, ngram-simple, and optional draft-simple. The target GGUF is identical. CPU-only, one server on loopback at a time, fixed threads/context/seed, greedy decoding, cache_prompt=false, same eight synthetic Portuguese/English raw completion prompts. Three modes use three cyclic rounds (72 requests), or two modes use two reversed rounds (32 requests). Warmup is excluded from resident request time; startup, warmup and shutdown are reported separately. No chat template or general quality assessment. Record exact output token IDs, text, stop type, timings and draft counters if present, plus binary and GGUF SHA256, logs and phase UTC boundaries. Do not treat missing draft statistics as evidence of speculation. Pilot speed gate: stable repeated baseline, exact output match in all pairs, observed draft tokens in each mode with complete counters and >=5% wall-time speedup in every round. A different sequence fails this conservative gate even if semantic quality is comparable. It does not prove equivalence of sampling distributions.

## Run

Use an official compatible llama.cpp CPU build from https://github.com/ggml-org/llama.cpp/releases. Check your CPU instruction set; older Windows machines may need an AVX-only or non-AVX2 build. Use trusted local GGUF files, no downloads or installs by the script. Read https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md and inspect --help; the current flags are version dependent. The runner checks feature flags but this does not prove the build works. Select compatible target/draft tokenizer, e.g. Qwen2.5 1.5B and 0.5B Instruct GGUF Q4_K_M after checking memory and tokenizer. Start with a single target and two modes if RAM is limited; close Ollama/other inference processes voluntarily. Do not stop unrelated services or run on unauthorized machines.

    python -m unittest discover -s tests -p test_token_benchmark.py -v
    python -m lumen.token_benchmark --server PATH_TO_LLAMA_SERVER --target TARGET.gguf --threads 2 --out lum-013a.json

For a separate three-mode run add --draft DRAFT.gguf and use a new report filename. Do not compare nonpaired results as if matched. The program fails on unsupported flags, startup or malformed completion, preserving partial rows and server logs. Review logs before sharing (they may contain local paths); no sensitive prompts. No runtime is bundled. Test fixture CI is not live llama.cpp validation.

## Energy and next step

No electricity is inferred from token/s or CPU time. Use LUM-012 wall-meter protocol, measuring gross/incremental joules across matched repeated workload phases, including model loading, idle, draft compute and communication when applicable. Extend batches to exceed meter resolution. Measure J per emitted matching token and J per useful correct answer separately. No energy claim until physical data. No adaptive controller until actual pairwise results; no distribution or model-quality guarantee. Separate later holdout needed before tuning k, ngram settings, quantization or device placement. No changes to existing routing or main model.
