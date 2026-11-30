"""LUM-004A: federated lexical retrieval over isolated loopback peers."""
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import multiprocessing as mp
import re
from urllib.parse import urlsplit, parse_qs

from lumen.knowledge_corpus import DOCUMENTS

MAX_RESPONSE = 65536
MAX_QUERY = 240


def record_hash(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def score(query, record):
    q = tokens(query)
    return len(q & tokens(record["text"])) + 2 * len(q & tokens(record["title"]))


def serve(records, ready):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parts = urlsplit(self.path)
            query = parse_qs(parts.query).get("q", [""])[0]
            if parts.path != "/search" or not 1 <= len(query) <= MAX_QUERY:
                self.send_error(400)
                return
            matches = [r for r in records if score(query, r) > 0]
            payload = json.dumps(matches).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        ready.send(server.server_port)
        ready.close()
        server.serve_forever()


def fetch(port, query):
    from urllib.parse import urlencode
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/search?" + urlencode({"q": query}))
        response = conn.getresponse()
        data = response.read(MAX_RESPONSE + 1)
        if response.status != 200 or len(data) > MAX_RESPONSE:
            raise ValueError("Invalid search response")
        rows = json.loads(data)
        if not isinstance(rows, list) or len(rows) > 64:
            raise ValueError("Invalid result list")
        return rows
    finally:
        conn.close()


def search(ports, query, manifest, limit=3):
    if not 1 <= len(query) <= MAX_QUERY or not 1 <= limit <= 20:
        raise ValueError("Invalid query or limit")
    found, failed, rejected = {}, 0, 0
    for port in ports:
        try:
            rows = fetch(port, query)
        except (OSError, ValueError, http.client.HTTPException):
            failed += 1
            continue
        for record in rows:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                rejected += 1
                continue
            key = record["id"]
            if manifest.get(key) != record_hash(record):
                rejected += 1
                continue
            if score(query, record) > 0:
                found[key] = record
    ranked = sorted(found.values(), key=lambda r: (-score(query, r), r["id"]))[:limit]
    return {"query": query, "failed_peers": failed, "rejected_records": rejected,
            "partial_or_untrusted": bool(failed or rejected),
            "results": [{"record": r, "sha256": record_hash(r), "score": score(query, r)}
                        for r in ranked]}


def stop(process):
    if process.is_alive():
        process.terminate()
    process.join(5)
    if process.is_alive():
        process.kill()
        process.join(5)
    process.close()


def run():
    ctx = mp.get_context("spawn")
    manifest = {r["id"]: record_hash(r) for r in DOCUMENTS}
    # Each record resides on two of three peers, not on all peers.
    shards = [[r for i, r in enumerate(DOCUMENTS) if n in (i % 3, (i+1) % 3)]
              for n in range(3)]
    processes, ports = [], []
    queries = [("taxation commerce", "constitution-1787"),
               ("peaceful assembly petition", "bill-of-rights-1791"),
               ("thirteen colonies independence", "declaration-1776"),
               ("wartime proclamation rebellion", "emancipation-1863"),
               ("involuntary servitude conviction", "amendment-13-1865")]
    try:
        for records in shards:
            receiver, sender = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=serve, args=(records, sender))
            proc.start()
            processes.append(proc)
            sender.close()
            try:
                if not receiver.poll(10):
                    raise RuntimeError("Peer startup timeout")
                ports.append(receiver.recv())
            finally:
                receiver.close()
        # The client keeps trusted hashes, not document bodies.
        normal = [search(ports, q, manifest) for q, _ in queries]
        outage_results = []
        # Stop one peer, then use the other two plus the unavailable endpoint.
        stop(processes[0])
        processes[0] = None
        outage_results = [search(ports, q, manifest) for q, _ in queries]
        unknown = search(ports, "quasars mitochondria", manifest)
        # Simulate an altered expected hash; the affected result must be rejected.
        changed = dict(manifest)
        changed["constitution-1787"] = "0"*64
        tamper = search(ports, "taxation commerce", changed)
        def correct(rows):
            return sum(bool(row["results"]) and row["results"][0]["record"]["id"] == expected
                       for row, (_, expected) in zip(rows, queries))
        return {"experiment": "LUM-004A", "mode": "loopback_federated_lexical_search",
                "documents": len(DOCUMENTS), "peers": 3, "copies_per_document": 2,
                "queries": len(queries), "normal_top1_correct": correct(normal),
                "outage_top1_correct": correct(outage_results),
                "outage_disclosed": all(r["failed_peers"] == 1 for r in outage_results),
                "unknown_query_abstained": not unknown["results"],
                "hash_mismatch_rejected": tamper["rejected_records"] > 0 and not any(
                    x["record"]["id"] == "constitution-1787" for x in tamper["results"]),
                "normal_results": normal, "outage_results": outage_results,
                "semantic_model": False, "llm_generation": False,
                "physical_hosts": 1, "energy_wh": None}
    finally:
        for proc in processes:
            if proc is not None:
                stop(proc)


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
    if (report["normal_top1_correct"] != report["queries"]
            or report["outage_top1_correct"] != report["queries"]
            or not all(report[k] for k in ("outage_disclosed", "unknown_query_abstained",
                                           "hash_mismatch_rejected"))):
        raise SystemExit(1)
