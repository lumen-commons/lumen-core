"""LUM-010B: resident model ablation and paired prompt diagnostic."""
import argparse
import datetime
import hashlib
import json
import random
import time
from pathlib import Path
from lumen import hybrid_benchmark as h

POLICIES = ("resident_small", "resident_large", "hybrid")
VARIANTS = ("original", "explicit_three_way", "forced_binary")
SEED = 1010
SUFFIX = " Return only the answer (UNKNOWN if not stated or inferable)."


def resident_route(policy, category, prompt):
    if policy == "hybrid":
        return h.route(policy, category, prompt)
    if policy not in ("resident_small", "resident_large"):
        raise ValueError("Unknown policy")
    answer = h.deterministic(prompt)
    if answer is not None:
        return "deterministic", answer
    return (h.SMALL if policy == "resident_small" else h.LARGE), None


def variant_prompt(prompt, variant):
    if not prompt.endswith(SUFFIX):
        raise ValueError("Unexpected original prompt suffix")
    if variant == "original":
        return prompt
    base = prompt[:-len(SUFFIX)]
    if variant == "explicit_three_way":
        return base + " Reply only yes, no, or UNKNOWN if not inferable."
    if variant == "forced_binary":
        return base + " Reply only yes or no."
    raise ValueError("Unknown variant")


def diagnostic(rows):
    # All twelve original logic questions have an objectively binary answer.
    logic = [r for r in rows if r["category"] == "logic"]
    assert len(logic) == 12 and all(r["expected"] in ("yes", "no") for r in logic)
    result = {"trials": [], "errors": [], "summary": {}}
    try:
        h.reset_models()
        for model in (h.SMALL, h.LARGE):
            h.reset_models()
            h.b.generate(model, "Reply only with the word ready.", None)
            cases = [(r, v) for r in logic for v in VARIANTS]
            random.Random(SEED+2).shuffle(cases)
            for i, (row, variant) in enumerate(cases, 1):
                prompt = variant_prompt(row["prompt"], variant)
                meta = {"id": row["id"], "model": model, "variant": variant,
                        "prompt": prompt, "expected": row["expected"]}
                try:
                    generation = h.b.generate(model, prompt, None)
                    answer = generation["answer"]
                    strict, correct = h.score(row, answer)
                    result["trials"].append({**meta, "answer": answer, "strict": strict,
                        "correct": correct, "abstained": answer.strip().casefold() == "unknown",
                        "generation": generation})
                except Exception as exc:
                    result["trials"].append({**meta, "error": str(exc)})
                    result["errors"].append(str(exc))
                    raise
                if i % 12 == 0:
                    print(f"Prompt diagnostic {model}: {i}/{len(cases)}", flush=True)
            h.q.unload(model)
    except Exception as exc:
        result["errors"].append(str(exc))
    finally:
        try:
            h.reset_models()
        except Exception as exc:
            result["errors"].append("cleanup: "+str(exc))
    for model in (h.SMALL, h.LARGE):
        result["summary"][model] = {}
        for variant in VARIANTS:
            selected = [r for r in result["trials"] if r["model"] == model
                        and r["variant"] == variant and "error" not in r]
            result["summary"][model][variant] = {
                "expected": len(logic), "completed": len(selected),
                "correct": sum(r["correct"] for r in selected),
                "abstentions": sum(r["abstained"] for r in selected),
                "wrong_non_abstentions": sum(not r["correct"] and not r["abstained"] for r in selected)}
    return result


def benchmark(out, rounds=1):
    if rounds not in (1, 2):
        raise ValueError("Choose one or two rounds")
    rows = h.corpus()
    random.Random(SEED).shuffle(rows)
    order = list(POLICIES)
    random.Random(SEED+3).shuffle(order)
    report = {"experiment": "LUM-010B", "status": "INCOMPLETE",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "seed": SEED, "rounds": rounds,
              "corpus_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
              "options": h.b.OPTIONS, "models": {}, "runs": [],
              "prompt_diagnostic": None, "errors": [], "energy_joules": None,
              "limitations": [
                  "Same LUM-010 development corpus, not independent validation",
                  "Typed task categories; 40 percent deliberately structured",
                  "One or two rounds on one host; uncontrolled OS cache and background load",
                  "Resident means one model used for LLM requests in a policy, not both in RAM",
                  "Prompt diagnostic is on answerable binary questions only; cannot establish safe abstention",
                  "Prompt wording and allowed answer set differ; effects are not independently isolated",
                  "No power measurement or general quality claim"]}
    try:
        report["ollama_version"] = h.b.get_json("/api/version")
        if report["ollama_version"]["version"] != "0.40.19":
            raise ValueError("Wrong Ollama version")
        for model, digest in h.q.MODELS.items():
            identity = h.b.model_info(model)
            if identity["digest"] != digest:
                raise ValueError("Wrong model digest: "+model)
            report["models"][model] = identity
        for rnd in range(rounds):
            actual_order = order if rnd == 0 else list(reversed(order))
            for policy in actual_order:
                print(f"Round {rnd+1}/{rounds}: {policy}", flush=True)
                result = h.run_policy(policy, rows, router=resident_route)
                summary = h.summarize(result, rows)
                report["runs"].append({"round": rnd, "policy": policy, "summary": summary,
                                       "result": result})
                h.save(out, report)
                if result["errors"] or summary["completed"] != len(rows):
                    raise RuntimeError("Incomplete policy: "+policy)
        print("Starting separate paired prompt diagnostic", flush=True)
        report["prompt_diagnostic"] = diagnostic(rows)
        if report["prompt_diagnostic"]["errors"] or len(report["prompt_diagnostic"]["trials"]) != 72:
            raise RuntimeError("Incomplete prompt diagnostic")
        for model, digest in h.q.MODELS.items():
            if h.b.model_info(model)["digest"] != digest:
                raise ValueError("Model changed during benchmark")
        report["status"] = "COMPLETE"
    except Exception as exc:
        report["errors"].append(str(exc))
    h.save(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("lum-010b.json"))
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    report = benchmark(args.out, args.rounds)
    print(json.dumps({"status": report["status"],
                      "runs": [{"round": r["round"], "policy": r["policy"], **r["summary"]}
                               for r in report["runs"]],
                      "prompt_diagnostic": report["prompt_diagnostic"]["summary"]
                      if report["prompt_diagnostic"] else None,
                      "errors": report["errors"]}, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
