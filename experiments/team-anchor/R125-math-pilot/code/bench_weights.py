"""Audit the official Qwen MTP tensor records and verify the entire mirrored shard."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

REV = "112d51429c6afaee530e92f97ca2659dbe7cf875"
CONFIG_BLOB = "715f0448b9d38103211f0ad88bbb4d6e4f4be8c9"
INDEX_BLOB = "f691cefdb79d73270895ebd6d9594ddcecfc1838"
SHARD = "model.safetensors-00001-of-00001.safetensors"
SHARD_SIZE = 1746942600
SHARD_SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"


def git_blob(path):
    content = path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest()


def audit(root):
    config = root / "config.json"
    index = root / "model.safetensors.index.json"
    if git_blob(config) != CONFIG_BLOB or git_blob(index) != INDEX_BLOB:
        raise ValueError("Config/index mismatch against pinned official artifact; verify revision.")
    cfg = json.loads(config.read_text())["text_config"]
    mapping = json.loads(index.read_text())["weight_map"]
    keys = sorted(k for k in mapping if k.startswith("mtp."))
    shard = root/SHARD
    if cfg["mtp_num_hidden_layers"] != 1 or len(keys) != 15 or {mapping[k] for k in keys} != {SHARD}:
        raise ValueError("Wrong MTP configuration or index")
    if shard.stat().st_size != SHARD_SIZE:
        raise ValueError("Shard size mismatch")
    digest = hashlib.sha256()
    with shard.open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHARD_SHA:
            raise ValueError("Shard SHA-256 differs from official revision")
        f.seek(0)
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        tensors = {}
        for key in keys:
            t = header[key]
            a,b = t["data_offsets"]
            if not (0 <= a < b <= SHARD_SIZE-n-8):
                raise ValueError("Invalid tensor offsets for "+key)
            tensors[key] = {"shape": t["shape"], "dtype": t["dtype"], "nbytes": b-a}
    return {"source": "https://huggingface.co/api/models/Qwen/Qwen3.5-0.8B/revision/"+REV+"?blobs=true", "revision":REV,
            "sha256":digest.hexdigest(), "size":SHARD_SIZE, "mtp_num_hidden_layers":1, "mtp_tensors":tensors}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    output = json.dumps(audit(a.model), indent=2)
    if a.out:
        with a.out.open("x") as f:
            f.write(output+"\n")
    print(output)
