"""LUM-007A: local Ollama inference pilot. No energy estimates."""
import argparse
import datetime
import hashlib
import json
import platform
import statistics
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:11434"
MODEL = "qwen2.5:0.5b"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 64}
CASES = (
    ("arithmetic", "What is 17 plus 25? Reply only with the number.", "42"),
    ("extraction", "Extract the city from: 'The train arrived in Braga.' Reply only with the city.", "Braga"),
    ("classification", "Classify 'The service was excellent' as positive or negative. Reply only with the label.", "positive"),
    ("reasoning", "All robins are birds. Are robins birds? Reply only yes or no.", "yes"),
    ("generation", "Explain why libraries are useful in two short sentences.", None),
)
# Ignore environment proxy settings: prompts remain on loopback.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    return OPENER.open(req, timeout=180)


def get_json(path):
    with request(path) as response:
        return json.load(response)


def model_info(model):
    models = get_json("/api/tags")["models"]
    matches = [m for m in models if m.get("name") == model or m.get("model") == model]
    if len(matches) != 1 or not matches[0].get("digest"):
        raise ValueError("Install the exact tagged model locally first: " + model)
    return {k: matches[0].get(k) for k in ("name", "digest", "size", "details")}


def generate(model, prompt, expected, clock=time.perf_counter, transport=request):
    start = clock()
    first = None
    chunks = []
    final = None
    payload = {"model": model, "prompt": prompt, "stream": True,
               "keep_alive": "10m", "options": OPTIONS}
    with transport("/api/generate", payload) as response:
        for line in response:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            if obj.get("thinking"):
                raise ValueError("Thinking models are outside this pilot")
            part = obj.get("response", "")
            if part:
                if first is None:
                    first = clock() - start
                chunks.append(part)
            if obj.get("done") is True:
                final = obj
                break
    elapsed = clock() - start
    if final is None or first is None:
        raise ValueError("Incomplete or empty generation")
    count, duration = final.get("eval_count"), final.get("eval_duration")
    if type(count) is not int or count <= 0 or type(duration) is not int or duration <= 0:
        raise ValueError("Missing or invalid server token metrics")
    answer = "".join(chunks)
    return {"answer": answer, "first_text_ms": first * 1000,
            "wall_ms": elapsed * 1000, "output_tokens": count,
            "decode_tokens_per_second": count * 1e9 / duration,
            "wall_tokens_per_second": count / elapsed if elapsed > 0 else None,
            "prompt_tokens": final.get("prompt_eval_count"),
            "prompt_cached_tokens": final.get("prompt_eval_cached_count"),
            "load_duration_ns": final.get("load_duration"),
            "done_reason": final.get("done_reason"),
            "exact_match": None if expected is None else answer.strip().casefold() == expected.casefold()}


def run(model, repeats, device):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    identity = model_info(model)
    version = get_json("/api/version")
    corpus_hash = hashlib.sha256(json.dumps(CASES).encode()).hexdigest()
    report = {"experiment": "LUM-007A", "status": "INCOMPLETE",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "device_label": device, "platform": platform.platform(),
              "machine": platform.machine(), "processor": platform.processor(),
              "ollama_version": version, "model": identity, "options": OPTIONS,
              "corpus_sha256": corpus_hash, "repeats": repeats, "trials": [],
              "warmup": None, "energy_joules": None, "joules_per_token": None,
              "limitations": ["Single local endpoint; not distributed inference",
                              "No power measurement or full quality evaluation",
                              "First text chunk is a client-observed TTFT proxy",
                              "Repeated prompts may benefit from caching; warm benchmark"],
              "errors": []}
    try:
        report["warmup"] = generate(model, "Reply only with the word ready.", "ready")
        for repeat in range(repeats):
            # Rotate order across repeats, retaining every measurement.
            for i in range(len(CASES)):
                name, prompt, expected = CASES[(i + repeat) % len(CASES)]
                try:
                    row = generate(model, prompt, expected)
                    report["trials"].append({"repeat": repeat, "case": name, **row})
                except Exception as exc:
                    report["errors"].append({"repeat": repeat, "case": name, "error": str(exc)})
        if model_info(model)["digest"] != identity["digest"]:
            raise ValueError("Model digest changed during benchmark")
        if not report["errors"] and len(report["trials"]) == repeats * len(CASES):
            report["status"] = "COMPLETE"
    except Exception as exc:
        report["errors"].append({"error": str(exc)})
    rows = report["trials"]
    scored = [r for r in rows if r["exact_match"] is not None]
    report["summary"] = {
        "successful_trials": len(rows),
        "expected_trials": repeats * len(CASES),
        "exact_matches": sum(r["exact_match"] for r in scored),
        "scored_trials": len(scored),
        "median_first_text_ms": statistics.median(r["first_text_ms"] for r in rows) if rows else None,
        "median_decode_tokens_per_second": statistics.median(r["decode_tokens_per_second"] for r in rows) if rows else None,
        "median_wall_ms": statistics.median(r["wall_ms"] for r in rows) if rows else None,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", required=True, help="Non-identifying hardware label")
    parser.add_argument("--out", type=Path, default=Path("lum-007a.json"))
    args = parser.parse_args()
    report = run(args.model, args.repeats, args.device)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], **report["summary"]}, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
