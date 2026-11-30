"""LUM-002B: isolated Kubo/libp2p transfer experiment; requires Docker."""
import hashlib
import json
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager

IMAGE = "ipfs/kubo:v0.43.1"
INIT = """umask 077
ipfs init --empty-repo --profile=autoconf-off
printf '/key/swarm/psk/1.0.0/\n/base16/\n%s\n' "$LUMEN_SWARM_KEY" > "$IPFS_PATH/swarm.key"
ipfs bootstrap rm --all
ipfs config --json Discovery.MDNS.Enabled false
ipfs config Routing.Type none
ipfs config --json AutoTLS.Enabled false
ipfs config --json Addresses.API '"/ip4/127.0.0.1/tcp/5001"'
ipfs config --json Addresses.Gateway '[]'
ipfs config --json Addresses.Swarm '["/ip4/0.0.0.0/tcp/4001"]'
unset LUMEN_SWARM_KEY
export LIBP2P_FORCE_PNET=1
exec ipfs daemon
"""


def docker(*args, data=None, timeout=60):
    return subprocess.run(["docker", *args], input=data, capture_output=True,
                          check=True, timeout=timeout).stdout


def ipfs(peer, *args, data=None, timeout=60):
    return docker("exec", "-i", peer, "ipfs", *args, data=data, timeout=timeout)


@contextmanager
def laboratory():
    prefix = "lumen-" + secrets.token_hex(6)
    network = prefix + "-net"
    names = []
    key = secrets.token_hex(32)
    docker("network", "create", "--internal", network)

    def start(suffix):
        name = prefix + "-" + suffix
        names.append(name)
        docker("run", "-d", "--name", name, "--network", network,
               "--memory", "512m", "--cpus", "1", "--pids-limit", "256",
               "-e", "IPFS_PATH=/data/ipfs",
               "-e", "LUMEN_SWARM_KEY=" + key,
               "--entrypoint", "/bin/sh", IMAGE, "-ec", INIT)
        deadline = time.monotonic() + 60
        last_error = "not ready"
        while time.monotonic() < deadline:
            if docker("inspect", "-f", "{{.State.Running}}", name).decode().strip() != "true":
                break
            try:
                # Never open the repository from a CLI probe while init/daemon locks it.
                # Explicit API mode fails on connection refusal without taking a repo lock.
                docker("exec", name, "ipfs", "--api=/ip4/127.0.0.1/tcp/5001",
                       "swarm", "peers", timeout=5)
                return name
            except subprocess.CalledProcessError as exc:
                last_error = (exc.stderr or b"").decode(errors="replace").replace(key, "[redacted]")
            except subprocess.TimeoutExpired:
                last_error = "RPC readiness probe timed out"
            time.sleep(0.5)
        logs = subprocess.run(["docker", "logs", "--tail", "100", name],
                              capture_output=True, timeout=15)
        diagnostic = (logs.stdout + logs.stderr).decode(errors="replace").replace(key, "[redacted]")
        print(f"Kubo startup diagnostics ({suffix}): {diagnostic}", file=sys.stderr)
        raise RuntimeError(f"Kubo did not become ready: {suffix}; last RPC error: {last_error}")

    try:
        yield start
    finally:
        for name in reversed(names):
            subprocess.run(["docker", "rm", "-f", "-v", name],
                           capture_output=True, timeout=30)
        subprocess.run(["docker", "network", "rm", network],
                       capture_output=True, timeout=30)


def connect(source, target):
    identity = json.loads(ipfs(target, "id"))["ID"]
    address = docker("inspect", "-f",
                     "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                     target).decode().strip()
    ipfs(source, "swarm", "connect", f"/ip4/{address}/tcp/4001/p2p/{identity}")
    peers = ipfs(source, "swarm", "peers").decode()
    if identity not in peers:
        raise RuntimeError("Expected peer connection not observed")


def run():
    docker("pull", IMAGE, timeout=300)
    image_id = docker("image", "inspect", "-f", "{{.Id}}", IMAGE).decode().strip()
    nonce = secrets.token_bytes(32)
    fixtures = [b"LUMEN synthetic fixture " + nonce,
                b"LUMEN multi-block fixture " + nonce + b"x" * 300000,
                b"LUMEN third fixture " + nonce]
    results = []
    with laboratory() as start:
        a, b = start("publisher"), start("replica")
        connect(b, a)
        records = []
        for data in fixtures:
            cid = ipfs(a, "add", "--cid-version=1", "--pin=true", "-Q",
                       data=data).decode().strip()
            ipfs(b, "pin", "add", cid)
            if ipfs(b, "cat", cid) != data:
                raise RuntimeError("Replica integrity failure")
            records.append((cid, data))
        docker("stop", "-t", "10", a)
        state = docker("inspect", "-f", "{{.State.Running}}", a).decode().strip()
        if state != "false":
            raise RuntimeError("Publisher still running")
        c = start("fresh-reader")
        connect(c, b)
        for cid, expected in records:
            began = time.perf_counter()
            actual = ipfs(c, "cat", cid)
            results.append({"cid": cid, "bytes": len(expected),
                            "sha256": hashlib.sha256(expected).hexdigest(),
                            "integrity_ok": actual == expected,
                            "retrieval_ms": (time.perf_counter()-began)*1000})
        # Verify the replica is persistently pinned, not merely cached.
        for cid, _ in records:
            ipfs(b, "pin", "ls", "--type=recursive", cid)
        return {"experiment": "LUM-002B", "mode": "isolated_docker_libp2p",
                "image": IMAGE, "image_id": image_id, "physical_hosts": 1,
                "nodes": 3, "publisher_stopped": True,
                "fresh_reader_started_after_outage": True,
                "verified_retrievals": sum(r["integrity_ok"] for r in results),
                "expected_retrievals": len(records), "replica_pins_verified": True,
                "results": results, "energy_wh": None, "carbon_gco2e": None}


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
    if report["verified_retrievals"] != report["expected_retrievals"]:
        raise SystemExit(1)
