"""LUM-001: exhaustive two-peer outage check, with integrity verification."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


class Library:
    def __init__(self, root: Path):
        self.nodes = [root / f"peer-{i}" for i in range(5)]
        for node in self.nodes:
            node.mkdir(parents=True, exist_ok=True)
        self.manifest: dict[str, tuple[int, ...]] = {}

    def add(self, data: bytes) -> str:
        key = digest(data)
        start = int(key, 16) % len(self.nodes)
        peers = tuple((start + j) % len(self.nodes) for j in range(3))
        for i in peers:
            (self.nodes[i] / key).write_bytes(data)
        self.manifest[key] = peers
        return key

    def read(self, key: str, offline=frozenset()) -> tuple[bytes, int]:
        rejected = 0
        for i in self.manifest[key]:
            if i in offline:
                continue
            try:
                data = (self.nodes[i] / key).read_bytes()
            except FileNotFoundError:
                continue
            if digest(data) != key:
                rejected += 1
                continue
            return data, rejected
        raise LookupError(f"No intact replica for {key}")


def run() -> dict:
    with TemporaryDirectory() as tmp:
        library = Library(Path(tmp))
        original = {}
        for i in range(100):
            data = f"Synthetic LUMEN fixture {i}\n".encode()
            original[library.add(data)] = data
        attempts = 0
        recovered = 0
        for offline in combinations(range(5), 2):
            for key, data in original.items():
                attempts += 1
                recovered += library.read(key, frozenset(offline))[0] == data
        key, data = next(iter(original.items()))
        first = library.manifest[key][0]
        (library.nodes[first] / key).write_bytes(b"corrupt")
        result, rejected = library.read(key)
        return {"experiment": "LUM-001", "mode": "local_simulation", "documents": len(original), "peers": 5, "replicas": 3, "outage_scenarios": 10, "recovery_attempts": attempts, "correct_recoveries": recovered, "corruption_detected": rejected == 1, "corruption_recovery": result == data, "energy_measured": False, "network_tested": False}


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
    if report["correct_recoveries"] != report["recovery_attempts"] or not report["corruption_detected"] or not report["corruption_recovery"]:
        raise SystemExit(1)
