"""LUMEN Node v0.1: explicitly started, private mTLS, signed read-only shards."""
import argparse
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import ipaddress
import json
from pathlib import Path
import ssl
import time

from lumen.federated_semantic import canonical, digest, exact, valid_vector, verify
from lumen.resilient_routing import Router
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

PRIVATE = tuple(ipaddress.ip_network(x) for x in
                ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16","100.64.0.0/10","127.0.0.0/8"))
MAX_REQUEST = 65536
MAX_RESPONSE = 2_000_000
MAX_INDEX = 20_000_000


def private_ip(value):
    a=ipaddress.ip_address(value)
    if a.version!=4 or not any(a in n for n in PRIVATE):
        raise ValueError("Only explicit private IPv4 or VPN IPv4 addresses are allowed")
    return str(a)


def read_limited(path, limit):
    with path.open("rb") as f:
        data=f.read(limit+1)
    if len(data)>limit:
        raise ValueError("File exceeds pilot size limit")
    return data


def load_manifest(root):
    raw=read_limited(root/"manifest.json",MAX_INDEX)
    key=Ed25519PublicKey.from_public_bytes(read_limited(root/"publisher.pub",32))
    key.verify(read_limited(root/"manifest.sig",64),raw)
    m=json.loads(raw)
    if type(m["dim"]) is not int or not 1<=m["dim"]<=4096:
        raise ValueError("Invalid manifest dimensions")
    return m


def config(root):
    return json.loads(read_limited(root/"config.json",65536))


def context(root, server):
    ctx=ssl.create_default_context(ssl.Purpose.CLIENT_AUTH if server else ssl.Purpose.SERVER_AUTH,
                                   cafile=str(root/"ca.pem"))
    ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(root/"cert.pem"),str(root/"key.pem"))
    ctx.verify_mode=ssl.CERT_REQUIRED
    return ctx


def fingerprint(sock):
    return hashlib.sha256(sock.getpeercert(binary_form=True)).hexdigest()


def make_server(root):
    cfg=config(root)
    if cfg.get("consent") is not True:
        raise ValueError("Read the consent notice and explicitly set consent to true")
    if type(cfg["peer_id"]) is not int or cfg["peer_id"] not in (0,1,2):
        raise ValueError("Invalid peer ID")
    quota=cfg["max_index_bytes"]
    if type(quota) is not int or not 1<=quota<=MAX_INDEX:
        raise ValueError("Invalid index quota")
    m=load_manifest(root)
    entries=json.loads(read_limited(root/"index.json",quota))["entries"]
    ids=[e["record"]["id"] for e in entries]
    intended={k for k,v in m["documents"].items() if cfg["peer_id"] in v["peers"]}
    if len(ids)!=len(set(ids)) or set(ids)!=intended:
        raise ValueError("Shard inventory mismatch")
    if not all(verify(e,cfg["peer_id"],m["documents"],m["dim"]) for e in entries):
        raise ValueError("Shard integrity failure")
    ctx=context(root,True)
    allowed=set(cfg["allowed_client_sha256"])
    if not allowed:
        raise ValueError("No authorized coordinator")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_POST(self):
            try:
                if fingerprint(self.connection) not in allowed:
                    self.send_error(403)
                    return
                n=int(self.headers.get("Content-Length","0"))
                if self.path!="/search" or not 0<n<=MAX_REQUEST:
                    raise ValueError("Invalid request")
                req=json.loads(self.rfile.read(n))
                q,k=req["vector"],req["k"]
                if not valid_vector(q,m["dim"]) or type(k) is not int or not 1<=k<=10:
                    raise ValueError("Invalid query")
                body=canonical({"entries":exact(entries,q,k)})
                if len(body)>MAX_RESPONSE:
                    raise ValueError("Oversized response")
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError,TypeError,KeyError,OverflowError):
                self.send_error(400)
    class Server(HTTPServer):
        # Serial requests: at most one accepted connection is processed at a time.
        def get_request(self):
            sock,addr=super().get_request()
            sock.settimeout(3)
            try:
                return ctx.wrap_socket(sock,server_side=True),addr
            except OSError:
                sock.close()
                raise
    return Server((private_ip(cfg["bind"]),int(cfg["port"])),Handler)


def client_transport(root,cfg):
    ctx=context(root,False)
    peers=cfg["peers"]
    def fetch(i,unused,q,k,timeout):
        p=peers[i]
        conn=http.client.HTTPSConnection(private_ip(p["host"]),p["port"],context=ctx,timeout=timeout)
        try:
            conn.connect()
            if fingerprint(conn.sock)!=p["cert_sha256"]:
                raise ssl.SSLError("Peer fingerprint mismatch")
            conn.request("POST","/search",canonical({"vector":q,"k":k}),
                         {"Content-Type":"application/json"})
            r=conn.getresponse()
            if r.status!=200:
                raise OSError("Peer HTTP "+str(r.status))
            body=r.read(MAX_RESPONSE+1)
            if len(body)>MAX_RESPONSE:
                raise ValueError("Oversized response")
            return json.loads(body)["entries"]
        finally:
            conn.close()
    return fetch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["serve","query"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--query")
    p.add_argument("--vector-file",type=Path)
    a=p.parse_args()
    if a.mode=="serve":
        with make_server(a.root) as server:
            print("LUMEN Node listening privately:",server.server_address,flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    m=load_manifest(a.root)
    cfg=config(a.root)
    if bool(a.query)==bool(a.vector_file):
        p.error("Supply exactly one --query or --vector-file")
    if a.vector_file:
        q=json.loads(read_limited(a.vector_file,MAX_REQUEST))
    else:
        from lumen.federated_semantic import real_encoder
        encode,identity=real_encoder()
        if identity!=m["encoder"]:
            raise ValueError("Encoder identity differs from signed manifest")
        q=encode([a.query])[0]
    router=Router([p["port"] for p in cfg["peers"]],m["documents"],m["dim"],
                  transport=client_transport(a.root,cfg))
    t=time.perf_counter()
    result=router.search(q)
    result["search_ms"]=(time.perf_counter()-t)*1000
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
