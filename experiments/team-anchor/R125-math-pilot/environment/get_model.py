"""Fetch model bytes from ModelScope and authenticate against pinned upstream metadata."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "environment/model-manifest.json").read_text())
out = root / "models/qwen"
out.mkdir(parents=True, exist_ok=True)

def fetch(item):
    name, meta = item
    target = out / name
    partial = target.with_name(name + ".partial")
    if not target.exists():
        url = "https://www.modelscope.cn/models/Qwen/Qwen3.5-0.8B/resolve/master/" + name
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--retry-delay", "2",
                        "--connect-timeout", "10", "--speed-time", "60", "--speed-limit", "4096",
                        "--max-time", "1200", "-o", str(partial), url], check=True)
        source = partial
    else:
        source = target
    if source.stat().st_size != meta["bytes"]:
        raise ValueError(f"{name}: size mismatch")
    dig = hashlib.sha256() if "sha256" in meta else hashlib.sha1()
    if "git_blob" in meta:
        dig.update(f"blob {meta['bytes']}\0".encode())
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            dig.update(chunk)
    expected = meta.get("sha256", meta.get("git_blob"))
    if dig.hexdigest() != expected:
        raise ValueError(f"{name}: expected {expected}, got {dig.hexdigest()}")
    if source != target:
        os.replace(source, target)
    print(json.dumps({"file": name, "bytes": meta["bytes"], "digest": expected}), flush=True)

if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(fetch, manifest["files"].items()))
