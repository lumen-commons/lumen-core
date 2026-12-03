"""LUM-008: compare local Ollama with an authorized SSH-forwarded peer."""
import argparse
import datetime
import json
import statistics
import time
from pathlib import Path
from lumen import inference_benchmark as b

EXPECTED_DIGEST = "a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67"
EXPECTED_VERSION = "0.40.19"
EXPECTED_CORPUS = "206a9a535c8c35901bfafb2b37bbc78b311c90d777f29ecf86bd929e456d4600"


def endpoint(port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid loopback port")
    return "http://127.0.0.1:" + str(port)


def at_endpoint(port, fn):
    # The original benchmark uses a module-level URL. This pilot is sequential.
    previous = b.BASE
    b.BASE = endpoint(port)
    try:
        return fn()
    finally:
        b.BASE = previous


def inspect(port):
    def check():
        t = time.perf_counter()
        version = b.get_json("/api/version")["version"]
        elapsed = (time.perf_counter() - t) * 1000
        identity = b.model_info(b.MODEL)
        if version != EXPECTED_VERSION or identity["digest"] != EXPECTED_DIGEST:
            raise ValueError("Endpoint model digest or Ollama version differs from LUM-007A")
        return {"version": version, "digest": identity["digest"],
                "version_http_ms": elapsed}
    return at_endpoint(port, check)


def block(port, label, repeats):
    return at_endpoint(port, lambda: b.run(b.MODEL, repeats, label))


def benchmark(local_port=11434, peer_port=11435, pairs=4, repeats=3):
    if local_port == peer_port:
        raise ValueError("Use distinct local and SSH-forwarded ports")
    if pairs < 2 or pairs % 2 or repeats < 1:
        raise ValueError("Use a positive even pair count (at least two), and positive repeats")
    ports = {"local": local_port, "peer": peer_port}
    for port in ports.values():
        endpoint(port)
    report = {
        "experiment": "LUM-008", "status": "INCOMPLETE",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "transport": "loopback endpoints; peer intended to be SSH forwarded",
        "physical_hosts_verified": False, "pairs": pairs, "repeats_per_block": repeats,
        "endpoint_checks_before": {}, "endpoint_checks_after": {},
        "blocks": [], "errors": [], "summary": {},
        "energy_joules": None,
        "limitations": [
            "Operator must independently confirm distinct authorized physical hosts and SSH host identity",
            "Peer block platform and processor fields describe the client, not the remote host",
            "Sequential paired AB/BA benchmark, not a concurrent routing test",
            "Version HTTP duration is an application round trip, not pure network RTT",
            "Warm-up and repeated prompts may reuse context; no controlled cache reset",
            "No physical energy measurements, no public network, no automatic selection or failover"
        ]
    }
    try:
        for name, port in ports.items():
            report["endpoint_checks_before"][name] = inspect(port)
        for pair in range(pairs):
            order = ("local", "peer") if pair % 2 == 0 else ("peer", "local")
            for name in order:
                try:
                    result = block(ports[name], name, repeats)
                    report["blocks"].append({"pair": pair, "endpoint": name, "result": result})
                    if (result["status"] != "COMPLETE" or
                        result["corpus_sha256"] != EXPECTED_CORPUS or
                        result["model"]["digest"] != EXPECTED_DIGEST or
                        result["ollama_version"]["version"] != EXPECTED_VERSION):
                        raise ValueError("Incomplete block or mismatched identity")
                except Exception as exc:
                    report["errors"].append({"pair": pair, "endpoint": name, "error": str(exc)})
        for name, port in ports.items():
            report["endpoint_checks_after"][name] = inspect(port)
    except Exception as exc:
        report["errors"].append({"error": str(exc)})
    for name in ports:
        rows = [t for x in report["blocks"] if x["endpoint"] == name for t in x["result"]["trials"]]
        scored = [r for r in rows if r["exact_match"] is not None]
        walls = sorted(r["wall_ms"] for r in rows)
        report["summary"][name] = {
            "completed": len(rows), "expected": pairs * repeats * len(b.CASES),
            "median_wall_ms": statistics.median(walls) if walls else None,
            "median_first_text_ms": statistics.median(r["first_text_ms"] for r in rows) if rows else None,
            "median_decode_tokens_per_second": statistics.median(r["decode_tokens_per_second"] for r in rows) if rows else None,
            "exact_matches": sum(r["exact_match"] for r in scored), "scored_trials": len(scored)
        }
    if (not report["errors"] and len(report["blocks"]) == 2 * pairs
            and all(s["completed"] == s["expected"] for s in report["summary"].values())):
        report["status"] = "COMPLETE_ENDPOINT_COMPARISON"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-port", type=int, default=11434)
    p.add_argument("--peer-port", type=int, default=11435)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("lum-008.json"))
    a = p.parse_args()
    report = benchmark(a.local_port, a.peer_port, a.pairs, a.repeats)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "summary": report["summary"],
                      "errors": report["errors"]}, indent=2))
    return 0 if report["status"] == "COMPLETE_ENDPOINT_COMPARISON" else 1


if __name__ == "__main__":
    raise SystemExit(main())
