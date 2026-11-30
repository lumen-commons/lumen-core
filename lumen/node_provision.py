"""Offline private pilot provisioning; distribute each bundle separately."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID
import ipaddress

from lumen.node_v01 import private_ip
from lumen.federated_semantic import DOCUMENTS, DIM, prepare, layout, real_encoder, canonical


def secret(path,data):
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as f:
        f.write(data)


def pem_key(key):
    return key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption())


def name(value):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,value)])


def issue(root, addresses, port, entries, identity, dim):
    addresses=[private_ip(a) for a in addresses]
    if len(addresses)!=3 or len(set(addresses))!=3 or not 1024<=port<=65535:
        raise ValueError("Three distinct private addresses and an unprivileged port required")
    root.mkdir(parents=True,exist_ok=False,mode=0o700)
    now=datetime.now(timezone.utc)
    ca_key=Ed25519PrivateKey.generate()
    ca_name=name("LUMEN isolated pilot CA")
    def builder(subject,issuer,key):
        return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now-timedelta(minutes=5)).not_valid_after(now+timedelta(days=30)))
    ca=(builder(ca_name,ca_name,ca_key)
        .add_extension(x509.BasicConstraints(ca=True,path_length=0),True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),False)
        .add_extension(x509.KeyUsage(False,False,False,False,False,True,True,False,False),True)
        .sign(ca_key,None))
    publisher=Ed25519PrivateKey.generate()
    paths,manifest=layout(root/"build",entries,dim,identity)
    raw=canonical({"encoder":identity,"dim":dim,"documents":manifest})
    pub=publisher.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
    sig=publisher.sign(raw)
    def bundle(label,host=None):
        d=root/label
        d.mkdir(mode=0o700)
        key=Ed25519PrivateKey.generate()
        b=(builder(name(label),ca_name,key)
            .add_extension(x509.BasicConstraints(ca=False,path_length=None),True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()),False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),False)
            .add_extension(x509.KeyUsage(True,False,False,False,False,False,False,False,False),True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH if host else ExtendedKeyUsageOID.CLIENT_AUTH]),False))
        if host:
            b=b.add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(host))]),False)
        cert=b.sign(ca_key,None)
        secret(d/"key.pem",pem_key(key))
        (d/"cert.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        (d/"ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
        (d/"publisher.pub").write_bytes(pub)
        (d/"manifest.json").write_bytes(raw)
        (d/"manifest.sig").write_bytes(sig)
        return d,hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    coordinator,client_pin=bundle("coordinator")
    peers=[]
    for i,host in enumerate(addresses):
        d,pin=bundle(f"node-{i}",host)
        (d/"index.json").write_bytes(paths[i].read_bytes())
        cfg={"peer_id":i,"bind":host,"port":port,"consent":False,
             "max_index_bytes":20_000_000,"allowed_client_sha256":[client_pin]}
        (d/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
        peers.append({"host":host,"port":port,"cert_sha256":pin})
    (coordinator/"config.json").write_text(json.dumps({"peers":peers},indent=2),encoding="utf-8")
    # CA and publisher private keys are deliberately not persisted. Re-provision to rotate.
    return root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--addresses",nargs=3,required=True)
    p.add_argument("--port",type=int,default=9443)
    a=p.parse_args()
    encode,identity=real_encoder()
    entries,_=prepare(a.cache,DOCUMENTS,encode,identity,DIM)
    issue(a.out,a.addresses,a.port,entries,identity,DIM)
    print("Private bundles created. Transfer each directory only to its intended operator.")

if __name__=="__main__":
    main()
