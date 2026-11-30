"""LUM-003A: matched-copy, single-host HTTP topology benchmark."""
import argparse
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import multiprocessing as mp
from pathlib import Path
import random
import re
import statistics
import tempfile
import time

OBJECT_SIZE = 65536
OBJECT_COUNT = 12
COPIES = 3
OBJECT_PATH = re.compile(r"/copy/([0-2])/([a-f0-9]{64})")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rss_bytes():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def serve(root, slots, ready):
    root = Path(root)
    for slot in slots:
        (root / str(slot)).mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data=b""):
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def target(self):
            match = OBJECT_PATH.fullmatch(self.path)
            if not match or int(match[1]) not in slots:
                return None
            return root / match[1] / match[2]

        def do_GET(self):
            if self.path == "/metrics":
                self.reply(200, json.dumps({"cpu_seconds": time.process_time(),
                                           "rss_bytes": rss_bytes()}).encode())
                return
            target = self.target()
            if target is None or not target.is_file():
                self.reply(404)
                return
            self.reply(200, target.read_bytes())

        def do_PUT(self):
            target = self.target()
            if target is None:
                self.reply(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                size = -1
            if size != OBJECT_SIZE:
                self.reply(413)
                return
            self.connection.settimeout(3)
            data = self.rfile.read(size)
            if len(data) != size or digest(data) != target.name:
                self.reply(400)
                return
            target.write_bytes(data)
            self.reply(201)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        ready.send(server.server_port)
        ready.close()
        server.serve_forever()


def request(port, path, data=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET" if data is None else "PUT", path, body=data)
        response = connection.getresponse()
        payload = response.read(OBJECT_SIZE + 1)
        if response.status != (200 if data is None else 201):
            raise RuntimeError(f"HTTP {response.status}: {path}")
        return payload
    finally:
        connection.close()


def snapshot(ports):
    values = [json.loads(request(port, "/metrics")) for port in ports]
    rss = [value["rss_bytes"] for value in values]
    return {"cpu_seconds": sum(value["cpu_seconds"] for value in values),
            "rss_bytes": sum(rss) if all(x is not None for x in rss) else None}


def run_trial(topology, fixtures, workload, idle_seconds=0.25):
    if topology not in ("centralized", "distributed"):
        raise ValueError("Unknown topology")
    groups = [(0, 1, 2)] if topology == "centralized" else [(0,), (1,), (2,)]
    context = mp.get_context("spawn")
    processes, ports, by_slot = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for index, slots in enumerate(groups):
                receiver, sender = context.Pipe(duplex=False)
                process = context.Process(target=serve,
                                          args=(str(Path(tmp)/str(index)), slots, sender))
                process.start()
                processes.append(process)
                sender.close()
                try:
                    if not receiver.poll(10):
                        raise RuntimeError("Storage process startup timed out")
                    port = receiver.recv()
                finally:
                    receiver.close()
                ports.append(port)
                for slot in slots:
                    by_slot[slot] = port
            began = time.perf_counter()
            for key, data in fixtures:
                for slot in range(COPIES):
                    request(by_slot[slot], f"/copy/{slot}/{key}", data)
            ingest_seconds = time.perf_counter() - began
            stored = sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file())
            baseline_start = snapshot(ports)
            idle_start = time.perf_counter()
            time.sleep(idle_seconds)
            before = snapshot(ports)
            idle_elapsed = time.perf_counter() - idle_start
            durations, verified, received = [], 0, 0
            started = time.perf_counter()
            client_start = time.process_time()
            for index, slot in workload:
                key, expected = fixtures[index]
                t = time.perf_counter()
                actual = request(by_slot[slot], f"/copy/{slot}/{key}")
                verified += actual == expected
                received += len(actual)
                durations.append((time.perf_counter() - t) * 1000)
            client_cpu = time.process_time() - client_start
            elapsed = time.perf_counter() - started
            after = snapshot(ports)
            if verified != len(workload):
                raise RuntimeError("Content integrity failure")
            ordered = sorted(durations)
            return {"topology": topology, "server_processes": len(groups),
                    "physical_hosts": 1, "replica_copies": COPIES,
                    "objects": len(fixtures), "requests": len(workload),
                    "verified": verified, "stored_payload_bytes": stored,
                    "uploaded_payload_bytes": sum(len(d) for _, d in fixtures)*COPIES,
                    "downloaded_payload_bytes": received,
                    "ingest_wall_seconds": ingest_seconds, "read_wall_seconds": elapsed,
                    "median_read_ms": statistics.median(durations),
                    "p95_read_ms": ordered[(95*len(ordered)+99)//100-1],
                    "client_read_cpu_seconds": client_cpu,
                    "server_read_cpu_seconds": after["cpu_seconds"]-before["cpu_seconds"],
                    "server_idle_cpu_seconds": before["cpu_seconds"]-baseline_start["cpu_seconds"],
                    "idle_wall_seconds": idle_elapsed,
                    "server_rss_snapshot_bytes": after["rss_bytes"],
                    "energy_wh": None, "carbon_gco2e": None}
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join(5)
                process.close()


def run(repeats=4, requests=60, seed=20261130):
    if not 2 <= repeats <= 20 or repeats % 2 or not 3 <= requests <= 1000:
        raise ValueError("Use an even repeat count 2–20 and 3–1000 requests")
    rng = random.Random(seed)
    data = [rng.randbytes(OBJECT_SIZE) for _ in range(OBJECT_COUNT)]
    fixtures = [(digest(d), d) for d in data]
    trials = []
    for pair in range(repeats):
        workload = [(rng.randrange(len(fixtures)), i % COPIES) for i in range(requests)]
        order = ["centralized", "distributed"]
        if pair % 2:
            order.reverse()
        for topology in order:
            result = run_trial(topology, fixtures, workload)
            result["pair"] = pair
            trials.append(result)
    summary = {}
    for topology in ("centralized", "distributed"):
        rows = [r for r in trials if r["topology"] == topology]
        summary[topology] = {
            "median_of_trial_median_read_ms": statistics.median(r["median_read_ms"] for r in rows),
            "median_server_read_cpu_seconds": statistics.median(r["server_read_cpu_seconds"] for r in rows),
            "median_client_read_cpu_seconds": statistics.median(r["client_read_cpu_seconds"] for r in rows),
            "median_server_rss_snapshot_bytes": statistics.median(r["server_rss_snapshot_bytes"] for r in rows) if all(r["server_rss_snapshot_bytes"] is not None for r in rows) else None,
            "verified": sum(r["verified"] for r in rows)}
    return {"experiment": "LUM-003A", "seed": seed, "pairs": repeats,
            "requests_per_trial": requests, "scope": "single_host_loopback_topology_proxy",
            "fault_domain_equivalence": False, "energy_measured": False,
            "environmental_superiority_established": False,
            "summary": summary, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    print(json.dumps(run(args.repeats, args.requests, args.seed), indent=2))
