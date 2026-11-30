"""LUM-002A: isolated loopback peers; no public network deployment."""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
from urllib.request import Request, urlopen
from urllib.error import URLError

MAX_OBJECT = 1024 * 1024
MAX_STORAGE = 8 * MAX_OBJECT
KEY = re.compile(r"[0-9a-f]{64}")


def digest(data):
    return sha256(data).hexdigest()


def serve(root, port):
    root.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            key = self.path.removeprefix("/objects/")
            if not self.path.startswith("/objects/") or not KEY.fullmatch(key):
                self.send_error(404)
                return
            file = root / key
            if not file.is_file():
                self.send_error(404)
                return
            if file.stat().st_size > MAX_OBJECT:
                self.send_error(500)
                return
            data = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_PUT(self):
            key = self.path.removeprefix("/objects/")
            if not self.path.startswith("/objects/") or not KEY.fullmatch(key):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                size = -1
            if not 0 <= size <= MAX_OBJECT:
                self.send_error(413)
                return
            self.connection.settimeout(3)
            data = self.rfile.read(size)
            if len(data) != size or digest(data) != key:
                self.send_error(400)
                return
            target = root / key
            occupied = sum(p.stat().st_size for p in root.iterdir() if p.is_file())
            existing = target.stat().st_size if target.exists() else 0
            if occupied - existing + size > MAX_STORAGE:
                self.send_error(507)
                return
            temp = root / (key + ".tmp")
            temp.write_bytes(data)
            temp.replace(target)
            self.send_response(201)
            self.end_headers()

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(server.server_port, flush=True)
        server.serve_forever()


def request(port, key, data=None):
    if not KEY.fullmatch(key):
        raise ValueError("Invalid content address")
    req = Request(f"http://127.0.0.1:{port}/objects/{key}", data=data,
                  method="GET" if data is None else "PUT")
    with urlopen(req, timeout=2) as response:
        payload = response.read(MAX_OBJECT + 1)
        if len(payload) > MAX_OBJECT:
            raise ValueError("Oversized response")
        return payload


def retrieve(ports, key, metrics):
    for port in ports:
        metrics["get_attempts"] += 1
        try:
            data = request(port, key)
        except (URLError, OSError, ValueError):
            metrics["unavailable_or_invalid_response"] += 1
            continue
        metrics["get_payload_bytes"] += len(data)
        if digest(data) == key:
            return data
        metrics["corrupt_responses"] += 1
    raise LookupError("No verified replica available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    serve(args.root, args.port)
