"""Reproducible five-process network experiment. Python standard library only."""
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import time
from statistics import median
from lumen.network import digest, request, retrieve


class Peer:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.port = None

    def start(self):
        self.process = subprocess.Popen(
            [sys.executable, "-m", "lumen.network", "--root", str(self.root)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            line = self.process.stdout.readline()
            self.port = int(line)
        except Exception:
            self.stop()
            raise

    def stop(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            self.process = None


def run():
    began = time.perf_counter()
    metrics = dict(get_attempts=0, get_payload_bytes=0, put_payload_bytes=0,
                   unavailable_or_invalid_response=0, corrupt_responses=0)
    attempts = recovered = 0
    durations = []
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        peers = [Peer(Path(tmp) / str(i)) for i in range(5)]
        for peer in peers:
            stack.callback(peer.stop)
            peer.start()
        fixtures = {}
        for i in range(30):
            data = f"LUMEN synthetic fixture {i}".encode()
            key = digest(data)
            start = int(key, 16) % 5
            replicas = [(start+j) % 5 for j in range(3)]
            fixtures[key] = (data, replicas)
            for n in replicas:
                request(peers[n].port, key, data)
                metrics["put_payload_bytes"] += len(data)
        for outage in combinations(range(5), 2):
            for n in outage:
                peers[n].stop()
            for key, (data, _) in fixtures.items():
                t = time.perf_counter()
                attempts += 1
                try:
                    # Query the live roster, not the placement manifest.
                    recovered += retrieve([p.port for i,p in enumerate(peers)
                                           if i not in outage], key, metrics) == data
                except LookupError:
                    pass
                durations.append((time.perf_counter()-t)*1000)
            for n in outage:
                peers[n].start()
        key, (data, replicas) = next(iter(fixtures.items()))
        damaged = peers[replicas[0]]
        (damaged.root / key).write_bytes(b"corruption")
        before = metrics["corrupt_responses"]
        recovered_corrupt = retrieve([peers[n].port for n in replicas], key, metrics) == data
        detected = metrics["corrupt_responses"] > before
        # Repair a known damaged replica through the normal network API.
        request(damaged.port, key, data)
        metrics["put_payload_bytes"] += len(data)
        repaired = request(damaged.port, key) == data
        metrics["get_payload_bytes"] += len(data)
        metrics["get_attempts"] += 1
        stored = sum(p.stat().st_size for peer in peers for p in peer.root.iterdir()
                     if p.is_file())
    return dict(experiment="LUM-002A", mode="independent_loopback_processes",
                documents=30, peers=5, replicas=3, outage_scenarios=10,
                recovery_attempts=attempts, correct_recoveries=recovered,
                corruption_detected=detected, corruption_recovery=recovered_corrupt,
                repair_verified=repaired, median_retrieval_ms=median(durations),
                elapsed_seconds=time.perf_counter()-began, stored_payload_bytes=stored,
                energy_wh=None, carbon_gco2e=None, physical_hosts_tested=1,
                **metrics)


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    if (result["correct_recoveries"] != result["recovery_attempts"]
            or not all(result[k] for k in ("corruption_detected",
                                           "corruption_recovery", "repair_verified"))):
        raise SystemExit(1)
