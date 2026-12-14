"""Download public EEGMMIDB EDFs with atomic writes and an integrity manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://physionet.org/files/eegmmidb/1.0.0"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_one(subject, run):
    relative = f"{subject}/{subject}R{run:02d}.edf"
    target = ROOT / "data/raw/eegmmidb" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            if not target.exists():
                partial = target.with_suffix(".edf.part")
                with urlopen(f"{BASE}/{relative}", timeout=90) as response, partial.open("wb") as stream:
                    expected = response.headers.get("Content-Length")
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                if expected and partial.stat().st_size != int(expected):
                    raise ValueError(f"Incomplete download: {relative}")
                with partial.open("rb") as stream:
                    if stream.read(8).strip() != b"0":
                        raise ValueError(f"Unexpected EDF header: {relative}")
                partial.replace(target)
            return {"path": relative, "bytes": target.stat().st_size, "sha256": sha256(target)}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, f"S{i:03d}", run): (i, run)
                   for i in range(1, 110) for run in (4, 8, 12)}
        for future in as_completed(futures):
            try:
                results.append(future.result())
                if len(results) % 10 == 0 or len(results) == 327:
                    print(f"Downloaded/verified {len(results)}/327", flush=True)
            except Exception as exc:
                errors.append({"record": futures[future], "error": str(exc)})
                print(f"DOWNLOAD ERROR {futures[future]}: {exc}", flush=True)
    manifest = {"source": BASE, "integrity": "Local SHA256, not an independently authenticated checksum",
                "files": sorted(results, key=lambda x: x["path"]), "errors": errors}
    output = ROOT / "data/raw/download_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if errors:
        raise SystemExit(f"{len(errors)} files failed; rerun to resume")


if __name__ == "__main__":
    main()
