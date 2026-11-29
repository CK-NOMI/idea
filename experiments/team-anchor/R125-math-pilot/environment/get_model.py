"""Fetch ModelScope weights and authenticate all files against one fixed upstream revision."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SMALL_LIMIT = 20 * 1024 * 1024


def verify(path, meta):
    actual_size = path.stat().st_size
    if actual_size != meta["bytes"]:
        raise ValueError(f"size expected {meta['bytes']}, got {actual_size}")
    if "sha256" in meta:
        digest = hashlib.sha256()
        expected = meta["sha256"]
    else:
        digest = hashlib.sha1()
        digest.update(f"blob {actual_size}\0".encode())
        expected = meta["git_blob"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"digest expected {expected}, got {actual}")
    return actual


def download(source, path):
    if isinstance(source, Path):
        shutil.copyfile(source, path)
        return
    result = subprocess.run([
        "curl", "-fLsS", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "10",
        "--speed-time", "60", "--speed-limit", "4096", "--max-time", "1200",
        "-o", str(path), source
    ], capture_output=True, text=True)
    if result.returncode:
        raise OSError(f"curl {result.returncode}: {result.stderr.strip()}")


def fetch(name, meta, manifest, out, upstream_dir=None, verify_only=False, transport=download):
    target = out / name
    record = {"file": name, "revision": manifest["revision"], "attempts": [], "ok": False}
    if target.exists() or verify_only:
        try:
            record.update(digest=verify(target, meta), bytes=meta["bytes"], source="existing", ok=True)
        except (OSError, ValueError) as error:
            record["attempts"].append({"source": "existing", "error": str(error)})
        return record

    origin = manifest["origin"]
    sources = [("modelscope", f"https://www.modelscope.cn/models/{origin}/resolve/master/{name}")]
    if meta["bytes"] <= SMALL_LIMIT and not name.endswith(".safetensors"):
        if upstream_dir is not None:
            sources.append(("upstream-local", upstream_dir / name))
        sources.append(("upstream-pinned", f"https://huggingface.co/{origin}/resolve/{manifest['revision']}/{name}"))
    for label, source in sources:
        with tempfile.NamedTemporaryFile(prefix=f".{name}.", dir=out, delete=False) as file:
            staged = Path(file.name)
        try:
            transport(source, staged)
            digest = verify(staged, meta)
            os.replace(staged, target)
            record.update(digest=digest, bytes=meta["bytes"], source=label, ok=True)
            break
        except (OSError, ValueError) as error:
            record["attempts"].append({"source": label, "error": str(error)})
        finally:
            staged.unlink(missing_ok=True)
    return record


def self_test():
    payload = b"pinned input"
    meta = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    manifest = {"origin": "fixture/model", "revision": "fixed-rev"}
    called = []

    def transport(source, target):
        called.append(str(source))
        if isinstance(source, Path):
            return download(source, target)
        if "modelscope" in source:
            target.write_bytes(b"x" * len(payload))
        elif "fixed-rev" in source:
            target.write_bytes(payload)
        else:
            raise AssertionError(source)

    with tempfile.TemporaryDirectory() as local:
        out = Path(local) / "model"
        out.mkdir()
        upstream_dir = Path(local) / "upstream"
        upstream_dir.mkdir()
        (upstream_dir / "sample.json").write_bytes(payload)
        recovered = fetch("sample.json", meta, manifest, out, upstream_dir, transport=transport)
        assert recovered["ok"] and recovered["source"] == "upstream-local"
        assert len(recovered["attempts"]) == 1 and "digest" in recovered["attempts"][0]["error"]
        called.clear()
        cached = fetch("sample.json", meta, manifest, out, upstream_dir, transport=transport)
        assert cached["ok"] and cached["source"] == "existing" and not called
        pinned = fetch("other.json", meta, manifest, out, upstream_dir, transport=transport)
        assert pinned["ok"] and pinned["source"] == "upstream-pinned"
        called.clear()
        blocked = fetch("fixture.safetensors", meta, manifest, out, upstream_dir, transport=transport)
        assert not blocked["ok"] and len(called) == 1 and not (out / "fixture.safetensors").exists()
        called.clear()
        large = fetch("large.json", {"bytes": SMALL_LIMIT+1, "sha256": meta["sha256"]},
                      manifest, out, upstream_dir, transport=transport)
        assert not large["ok"] and len(called) == 1 and not (out / "large.json").exists()
        called.clear()
        (out / "sample.json").write_bytes(b"corrupt")
        bad = fetch("sample.json", meta, manifest, out, upstream_dir, transport=transport)
        assert not bad["ok"] and not called and (out / "sample.json").read_bytes() == b"corrupt"
        assert sorted(p.name for p in out.iterdir()) == ["other.json", "sample.json"]
    print(json.dumps({"ok": True, "simulated_checks": ["mirror_hash_rejected", "local_pinned_recovery",
        "pinned_upstream_recovery", "valid_cache_reauthenticated", "existing_corruption_preserved",
        "weights_and_large_files_excluded_from_fallback", "failed_temporary_bytes_removed"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "models/qwen")
    parser.add_argument("--upstream-small-dir", type=Path, help="Local upstream files copied from a connected host")
    parser.add_argument("--verify-only", action="store_true", help="Read and verify existing files without network access")
    parser.add_argument("--files", nargs="+", help="Manifest file names to process (default: all)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    manifest = json.loads((ROOT / "environment/model-manifest.json").read_text())
    files = args.files or list(manifest["files"])
    if len(set(files)) != len(files) or set(files) - manifest["files"].keys():
        parser.error("--files requires unique file names from model-manifest.json")
    if not args.verify_only:
        args.out.mkdir(parents=True, exist_ok=True)
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(fetch, name, manifest["files"][name], manifest, args.out,
                            args.upstream_small_dir, args.verify_only) for name in files]
        for job in concurrent.futures.as_completed(jobs):
            record = job.result()
            print(json.dumps(record), flush=True)
            ok = ok and record["ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

