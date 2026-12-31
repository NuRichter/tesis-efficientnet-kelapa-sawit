#!/usr/bin/env python3
"""Screen candidate external datasets before anything is merged with the study data.

For each Kaggle candidate: download a stratified random sample (>= 20 % of every class
folder, seed 2026) or the whole archive, then write
  data/external_candidates/<slug>/sample/...            downloaded files (untrusted data)
  data/external_candidates/<slug>/sample_manifest.csv   path, class, bytes, sha256, size, phash
  data/external_candidates/<slug>/contact_<class>.jpg   thumbnails for visual review
and report exact / near duplicates against the study manifest (pHash Hamming <= 6).

Run in its own window:  .venv\\Scripts\\python.exe -I scripts\\screen_external_candidates.py
Progress lines go to logs/screen_status.log.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external_candidates"
LOG = ROOT / "logs" / "screen_status.log"
UA = {"User-Agent": "Mozilla/5.0 (thesis dataset screening; curl-compatible)"}
API = "https://www.kaggle.com/api/v1/datasets"
SEED, FRACTION = 2026, 0.20

CANDIDATES = {
    # ref: (mode, class-folder depth from the end of the path)
    "ramam1011/oil-palm-disease": "sample",
    "kvitbio06kvitbio/oil-palm-leaves": "bundle",
}


def status(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def get(url: str, timeout: int = 120, attempts: int = 12) -> bytes:
    """GET with backoff up to 60 s, so a short network or DNS outage does not abort the run."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts:
                raise
            wait = min(60, 5 * attempt)
            status(f"WARN retry {attempt}/{attempts} in {wait}s {url[-60:]}: {exc}")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def list_files(ref: str) -> list[dict]:
    out, token = [], None
    while True:
        url = f"{API}/list/{ref}?pageSize=200" + (f"&pageToken={urllib.parse.quote(token)}" if token else "")
        data = json.loads(get(url))
        out += data.get("datasetFiles", [])
        token = data.get("nextPageToken")
        if not token:
            return out


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def describe(path: Path, raw: bytes, cls: str) -> dict:
    row = {"path": path.as_posix(), "class": cls, "bytes": len(raw), "sha256": sha256(raw),
           "width": "", "height": "", "mode": "", "phash": "", "error": ""}
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            row.update(width=im.width, height=im.height, mode=im.mode,
                       phash=str(imagehash.phash(im.convert("RGB"), hash_size=8)))
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def contact_sheet(paths: list[Path], dest: Path, title: str, cols: int = 10, cell: int = 150) -> None:
    rows = math.ceil(len(paths) / cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell + 30), "white")
    ImageDraw.Draw(sheet).text((6, 8), title, fill="black")
    for i, p in enumerate(paths):
        try:
            with Image.open(p) as im:
                th = ImageOps.contain(im.convert("RGB"), (cell - 4, cell - 4))
        except Exception:  # noqa: BLE001
            continue
        x, y = (i % cols) * cell + 2, (i // cols) * cell + 32
        sheet.paste(th, (x, y))
    sheet.save(dest, quality=85)


def main() -> int:
    study = list(csv.DictReader((ROOT / "data/study_manifest.csv").open(encoding="utf-8")))
    study_sha = {r["sha256"] for r in study}
    study_ph = [(imagehash.hex_to_hash(r["phash"]), r["image_id"]) for r in study]
    summary = {}
    for ref, mode in CANDIDATES.items():
        slug = ref.replace("/", "__")
        base = OUT / slug
        sample_dir = base / "sample"
        sample_dir.mkdir(parents=True, exist_ok=True)
        status(f"CANDIDATE {ref}: START ({mode})")
        rows: list[dict] = []
        if mode == "sample":
            files = [f for f in list_files(ref) if f["name"].lower().endswith((".jpg", ".jpeg", ".png"))]
            by_class = defaultdict(list)
            for f in files:
                by_class[f["name"].split("/")[-2]].append(f)
            rng = random.Random(SEED)
            plan = {c: rng.sample(sorted(v, key=lambda f: f["name"]), math.ceil(FRACTION * len(v)))
                    for c, v in sorted(by_class.items())}
            total = sum(len(v) for v in plan.values())
            status(f"  plan: {total} files = " + ", ".join(f"{c} {len(v)}/{len(by_class[c])}" for c, v in plan.items()))
            done, failed = 0, []
            for cls, chosen in plan.items():
                for f in chosen:
                    dest = sample_dir / f["name"]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    done += 1
                    if not dest.is_file() or dest.stat().st_size != f["totalBytes"]:
                        try:
                            raw = get(f"{API}/download/{ref}/{urllib.parse.quote(f['name'], safe='')}")
                        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
                            failed.append(f["name"])
                            status(f"WARN gave up on {f['name']}: {exc}")
                            continue
                        tmp = dest.with_suffix(dest.suffix + ".part")
                        tmp.write_bytes(raw)
                        tmp.replace(dest)
                    rows.append(describe(dest.relative_to(base), dest.read_bytes(), cls))
                    if done % 25 == 0 or done == total:
                        status(f"  progress {ref}: {done}/{total} files")
            if failed:
                status(f"WARN {len(failed)} files not downloaded: {failed[:5]}")
        else:
            zip_path = base / "archive.zip"
            if not zip_path.is_file():
                status("  downloading full archive")
                zip_path.write_bytes(get(f"{API}/download/{ref}", timeout=900))
            status(f"  archive {zip_path.stat().st_size / 1e6:.1f} MB; extracting")
            with zipfile.ZipFile(zip_path) as zf:
                for info in zf.infolist():
                    name = Path(info.filename)
                    if info.is_dir() or name.is_absolute() or ".." in name.parts:
                        continue
                    dest = sample_dir / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    raw = zf.read(info)
                    dest.write_bytes(raw)
                    # e.g. oil_palm_rangesV2/N/train/normal/x.png -> "N/normal"
                    cls = f"{name.parts[1]}/{name.parts[-2]}" if len(name.parts) >= 4 else name.parts[-2]
                    rows.append(describe(dest.relative_to(base), raw, cls))
            status(f"  extracted {len(rows)} files")
        with (base / "sample_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        # duplicates against the study data and inside the candidate
        exact = sum(r["sha256"] in study_sha for r in rows)
        near = 0
        for r in rows:
            if r["phash"]:
                h = imagehash.hex_to_hash(r["phash"])
                near += any(h - sh <= 6 for sh, _ in study_ph)
        uniq = len({r["sha256"] for r in rows})
        classes = defaultdict(list)
        for r in rows:
            classes[r["class"]].append(base / r["path"])
        for cls, paths in classes.items():
            if mode == "bundle" and not cls.startswith("N/"):
                continue  # every image sits in all 5 nutrient folders; one nutrient covers them all
            safe = cls.replace("/", "_").replace(" ", "_")
            pick = paths if len(paths) <= 120 else random.Random(SEED).sample(paths, 120)
            contact_sheet(sorted(pick), base / f"contact_{safe}.jpg", f"{ref} | {cls} | {len(pick)} of {len(paths)} shown")
        summary[ref] = {"files": len(rows), "unique_sha256": uniq, "exact_dup_with_study": exact,
                        "near_dup_with_study_phash_le6": near,
                        "decode_errors": sum(bool(r["error"]) for r in rows),
                        "classes": {c: len(v) for c, v in classes.items()}}
        status(f"CANDIDATE {ref}: OK {json.dumps(summary[ref])}")
    (OUT / "screening_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    status("SCREEN DONE")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        status(f"SCREEN ABORTED: {type(exc).__name__}: {exc}")
        raise
