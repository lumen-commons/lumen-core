import json
from pathlib import Path
import tempfile
import threading
import unittest
import ssl
from cryptography.exceptions import InvalidSignature
from lumen.node_provision import issue
from lumen.node_v01 import make_server, client_transport, load_manifest, config, private_ip

class NodeTests(unittest.TestCase):
    def test_signed_private_tls_and_consent(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"pilot"
            entry={"record":{"id":"a","title":"A","text":"original"},"vector":[1.0,0.0]}
            issue(root,["127.0.0.1","127.0.0.2","127.0.0.3"],9443,[entry],{"fixture":1},2)
            node=root/"node-0"
            with self.assertRaises(ValueError):
                make_server(node)
            cfg=config(node)
            cfg.update(consent=True,port=0)
            (node/"config.json").write_text(json.dumps(cfg),encoding="utf-8")
            server=make_server(node)
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                coord=root/"coordinator"
                cc=config(coord)
                cc["peers"][0]["port"]=server.server_address[1]
                fetch=client_transport(coord,cc)
                self.assertEqual(fetch(0,0,[1.0,0.0],1,3),[entry])
                cc["peers"][0]["cert_sha256"]="0"*64
                with self.assertRaises(ssl.SSLError):
                    fetch(0,0,[1.0,0.0],1,3)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            raw=(node/"manifest.json").read_bytes()
            (node/"manifest.json").write_bytes(raw+b" ")
            with self.assertRaises(InvalidSignature):
                load_manifest(node)
            (node/"manifest.json").write_bytes(raw)
            data=json.loads((node/"index.json").read_bytes())
            data["entries"][0]["record"]["text"]="modified"
            (node/"index.json").write_text(json.dumps(data),encoding="utf-8")
            with self.assertRaises(ValueError):
                make_server(node)
    def test_bind_restrictions(self):
        for addr in ["0.0.0.0","8.8.8.8","::","example.org"]:
            with self.assertRaises(ValueError):
                private_ip(addr)
