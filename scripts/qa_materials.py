#!/usr/bin/env python3
"""Deep QA of every input the thesis pipeline needs, before any thesis run.

Sections
  A  archive      size, SHA-256, CRC of every member, member names (no path traversal)
  B  images       extracted tree == manifest: path set, size, SHA-256, Pillow decode,
                  width/height/mode, pHash recomputed, TensorFlow decode_jpeg, EXIF orientation
  C  design       manifest hash chain, counts, holdout isolation, 9 split files, leakage
                  levels per scenario (the manipulation the thesis studies), pipeline loader
  D  environment  Python 3.13, requirements.txt specifiers, TensorFlow/Keras, devices, pip check
  E  weights      Keras ImageNet files, weights really loaded, trainable params vs Table 3.8
  F  docs         files the README/PRD point to

Run with the project venv (TensorFlow needed for B-tf, D, E):
  .venv\\Scripts\\python.exe -I scripts\\qa_materials.py
Writes reports/qa_materials.json and reports/qa_materials.md. Exit code 1 if any FAIL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # project code (config.py, make_splits.py)

RESULTS: list[dict] = []


def record(section: str, check: str, status: str, detail: str = "") -> None:
    RESULTS.append({"section": section, "check": check, "status": status, "detail": detail})
    mark = {"PASS": "ok  ", "WARN": "WARN", "FAIL": "FAIL", "INFO": "info"}[status]
    print(f"[{mark}] {section} {check}: {detail}", flush=True)


def expect(section: str, check: str, ok: bool, detail: str, warn_only: bool = False) -> bool:
    record(section, check, "PASS" if ok else ("WARN" if warn_only else "FAIL"), detail)
    return ok


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


# --------------------------------------------------------------------------- A
def check_archive(data_cfg: dict) -> None:
    zip_path = ROOT / data_cfg["source_archive"]
    if not expect("A", "archive exists", zip_path.is_file(), str(zip_path)):
        return
    size = zip_path.stat().st_size
    expect("A", "archive size", size == 137_334_296, f"{size:,} bytes (proposal: 137,334,296)")
    digest = sha256_file(zip_path)
    expect("A", "archive SHA-256", digest == data_cfg["source_archive_sha256"].lower(), digest)
    with zipfile.ZipFile(zip_path) as archive:
        bad = archive.testzip()
        expect("A", "CRC of every member", bad is None, "all CRC-32 valid" if bad is None else f"first bad: {bad}")
        infos = [i for i in archive.infolist() if not i.is_dir()]
        names = [PurePosixPath(i.filename) for i in infos]
        unsafe = [str(n) for n in names if n.is_absolute() or ".." in n.parts or ":" in str(n)]
        expect("A", "no unsafe member paths", not unsafe, f"{len(unsafe)} unsafe" + (f": {unsafe[:3]}" if unsafe else ""))
        tops = Counter(n.parts[0] for n in names)
        expect("A", "single top folder", list(tops) == [Path(data_cfg["dataset_root"]).name], str(dict(tops)))
        suffixes = Counter(n.suffix.lower() for n in names)
        expect("A", "member count / types", len(infos) == 1583 and set(suffixes) == {".jpg"},
               f"{len(infos)} files, suffixes {dict(suffixes)}")


# --------------------------------------------------------------------------- B
def check_images(data_cfg: dict, manifest: list[dict], use_tf: bool) -> None:
    from PIL import Image
    import imagehash

    root = ROOT / data_cfg["dataset_root"]
    if not expect("B", "dataset root exists", root.is_dir(), str(root)):
        return
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    expected = {r["relative_path"] for r in manifest}
    missing, extra = sorted(expected - on_disk), sorted(on_disk - expected)
    expect("B", "path set == manifest", not missing and not extra,
           f"{len(on_disk)} on disk, {len(missing)} missing, {len(extra)} extra"
           + (f"; missing {missing[:2]}" if missing else "") + (f"; extra {extra[:2]}" if extra else ""))
    extracted_all = [p for p in (ROOT / "data/extracted").rglob("*") if p.is_file()]
    expect("B", "nothing else in data/extracted", len(extracted_all) == len(on_disk),
           f"{len(extracted_all)} files under data/extracted")

    size_bad, sha_bad, decode_bad, dim_bad, mode_bad, phash_bad, exif_rot = [], [], [], [], [], [], []
    t0 = time.perf_counter()
    for i, row in enumerate(manifest, 1):
        path = root / row["relative_path"]
        if not path.is_file():
            continue
        if path.stat().st_size != int(row["size_bytes"]):
            size_bad.append(row["image_id"])
        if sha256_file(path) != row["sha256"]:
            sha_bad.append(row["image_id"])
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im.load()
                if (im.width, im.height) != (int(row["width"]), int(row["height"])):
                    dim_bad.append(row["image_id"])
                if im.mode != "RGB":
                    mode_bad.append(f"{row['image_id']}:{im.mode}")
                if str(imagehash.phash(im.convert("RGB"), hash_size=8)) != row["phash"]:
                    phash_bad.append(row["image_id"])
                orientation = im.getexif().get(0x0112)
                if orientation not in (None, 1):
                    exif_rot.append(f"{row['image_id']}:{orientation}")
        except Exception as exc:  # noqa: BLE001 - every decode failure is a finding
            decode_bad.append(f"{row['image_id']}: {type(exc).__name__}: {exc}")
        if i % 250 == 0:
            print(f"      ... {i}/{len(manifest)} images checked ({time.perf_counter() - t0:.0f}s)", flush=True)
    n = len(manifest)
    expect("B", "file size == manifest", not size_bad, f"{n - len(size_bad)}/{n}" + (f"; e.g. {size_bad[:3]}" if size_bad else ""))
    expect("B", "SHA-256 == manifest", not sha_bad, f"{n - len(sha_bad)}/{n}" + (f"; e.g. {sha_bad[:3]}" if sha_bad else ""))
    expect("B", "Pillow verify+decode", not decode_bad, f"{n - len(decode_bad)}/{n}" + (f"; {decode_bad[:2]}" if decode_bad else ""))
    expect("B", "width/height == manifest", not dim_bad, f"{n - len(dim_bad)}/{n}" + (f"; e.g. {dim_bad[:3]}" if dim_bad else ""))
    expect("B", "mode RGB", not mode_bad, f"{n - len(mode_bad)}/{n}" + (f"; {mode_bad[:3]}" if mode_bad else ""))
    expect("B", "pHash recomputed == manifest", not phash_bad,
           f"{n - len(phash_bad)}/{n}" + (f"; e.g. {phash_bad[:3]}" if phash_bad else ""))
    expect("B", "EXIF orientation neutral", not exif_rot,
           "none rotated" if not exif_rot else f"{len(exif_rot)} with orientation tag != 1 "
           f"(decode_jpeg ignores EXIF; same for every subset): {exif_rot[:3]}", warn_only=True)

    if use_tf:
        import tensorflow as tf
        tf_bad = []
        for row in manifest:
            try:
                img = tf.io.decode_jpeg(tf.io.read_file(str(root / row["relative_path"])), channels=3)
                if tuple(img.shape[:2]) != (int(row["height"]), int(row["width"])):
                    tf_bad.append(f"{row['image_id']}: shape {tuple(img.shape)}")
            except Exception as exc:  # noqa: BLE001
                tf_bad.append(f"{row['image_id']}: {type(exc).__name__}")
        expect("B", "TensorFlow decode_jpeg (pipeline decoder)", not tf_bad,
               f"{n - len(tf_bad)}/{n}" + (f"; {tf_bad[:3]}" if tf_bad else ""))


# --------------------------------------------------------------------------- C
def check_design(data_cfg: dict, exp_cfg: dict, manifest: list[dict]) -> None:
    from config import load_subsets
    from make_splits import leakage, manipulation_check

    meta = json.loads((ROOT / "data/study_manifest.meta.json").read_text(encoding="utf-8"))
    mf = sha256_file(ROOT / "data/manifest_final.csv")
    expect("C", "manifest_final.csv hash == study_manifest.meta", mf == meta["source_manifest_sha256"], mf)
    summary = json.loads((ROOT / "data/splits/summary.json").read_text(encoding="utf-8"))
    sm = sha256_file(ROOT / data_cfg["study_manifest"])
    expect("C", "study_manifest.csv hash == splits/summary.json", sm == summary["manifest_sha256"], sm)

    labels = Counter(r["label"] for r in manifest)
    roles = Counter((r["role"], r["label"]) for r in manifest)
    expect("C", "image counts", len(manifest) == 1583 and labels == {"diseased": 899, "healthy": 684},
           f"{len(manifest)} = {dict(labels)}")
    expect("C", "holdout H = karton7 + Karton 15", roles[("holdout", "diseased")] == 108
           and roles[("holdout", "healthy")] == 104, f"{dict(roles)}")
    hold_groups = {r["source_group_id"] for r in manifest if r["role"] == "holdout"}
    expect("C", "holdout groups == configs/data.yaml", hold_groups == set(data_cfg["holdout_groups"]), str(sorted(hold_groups)))
    dev = [r for r in manifest if r["role"] == "development"]
    hold = [r for r in manifest if r["role"] == "holdout"]
    for col in ("photo_id", "component_id", "source_group_id"):
        shared = {r[col] for r in dev} & {r[col] for r in hold}
        expect("C", f"holdout isolated by {col}", not shared, f"{len(shared)} shared")
    span = [p for p, labs in _group(manifest, "photo_id", "label").items() if len(labs) > 1]
    expect("C", "no photo spans both labels", not span, f"{len(span)} photos")
    dup_sha = [h for h, c in Counter(r["sha256"] for r in manifest).items() if c > 1]
    expect("C", "no exact duplicate images (SHA-256)", not dup_sha, f"{len(dup_sha)} duplicates")
    pending = [r for r in read_csv(ROOT / "data/audit/photo_merge_review.csv") if r["review_status"] == "pending"]
    expect("C", "pHash 7-10 pairs reviewed", not pending,
           f"{len(pending)} pairs still 'pending' in data/audit/photo_merge_review.csv (visual review by the researcher)",
           warn_only=True)

    dev_ids = {r["image_id"] for r in dev}
    for seed in exp_cfg["seeds"]:
        sd = summary["seeds"][str(seed)]
        for scenario in exp_cfg["scenarios"]:
            tag = f"seed{seed}_{scenario}"
            path = ROOT / data_cfg["splits_dir"] / f"{tag}.csv"
            rows = read_csv(path)
            ids = [r["image_id"] for r in rows]
            ok_cover = len(ids) == len(set(ids)) and set(ids) == dev_ids
            values = Counter(r["split"] for r in rows)
            expect("C", f"{tag} covers development once", ok_cover and set(values) <= {"train", "validation", "test", "unused"},
                   f"{len(ids)} rows {dict(values)}")
            info = sd["scenarios"][scenario]
            expect("C", f"{tag} file hash == summary", sha256_file(path) == info["sha256"], info["sha256"][:16])
            mapping = {r["image_id"]: r["split"] for r in rows}
            le_test, le_val = leakage(manifest, mapping, "test"), leakage(manifest, mapping, "validation")
            problems = manipulation_check(scenario, le_test, le_val)
            same = le_test == info["leakage_test"] and le_val == info["leakage_validation"]
            expect("C", f"{tag} leakage manipulation holds", not problems and same,
                   f"test LE-foto {le_test['le_photo']}%, LE-karton {le_test['le_carton']}%, "
                   f"LE-sesi {le_test['le_session']}%" + (f"; {problems}" if problems else "")
                   + ("" if same else "; differs from summary.json"))
            train_lab = Counter(r["label"] for r in dev if mapping[r["image_id"]] == "train")
            expect("C", f"{tag} equalised train", train_lab == sd["equalised_train_per_class"], str(dict(train_lab)))
            try:
                subsets = load_subsets(ROOT, data_cfg, scenario, seed)
                record("C", f"{tag} pipeline loader", "PASS",
                       " ".join(f"{k}={len(v)}" for k, v in subsets.items()))
            except Exception as exc:  # noqa: BLE001
                record("C", f"{tag} pipeline loader", "FAIL", f"{type(exc).__name__}: {exc}")


def _group(rows, key, value):
    out: dict[str, set] = {}
    for r in rows:
        out.setdefault(r[key], set()).add(r[value])
    return out


# --------------------------------------------------------------------------- D
def check_environment() -> bool:
    from importlib import metadata

    v = platform.python_version()
    expect("D", "Python 3.13", v.startswith("3.13."), f"{v} ({sys.executable})")
    expect("D", "running inside project .venv", Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), sys.prefix)
    try:
        from packaging.requirements import Requirement
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement  # type: ignore
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate():
            continue
        try:
            installed = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            record("D", f"package {req.name}", "FAIL", f"not installed (needs {req.specifier})")
            continue
        expect("D", f"package {req.name}", req.specifier.contains(installed, prereleases=True),
               f"{installed} (requires {req.specifier})")
    pip = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    expect("D", "pip check", pip.returncode == 0, (pip.stdout or pip.stderr).strip().splitlines()[0][:200]
           if (pip.stdout or pip.stderr).strip() else "ok", warn_only=True)
    try:
        import tensorflow as tf
    except Exception as exc:  # noqa: BLE001
        record("D", "import tensorflow", "FAIL", f"{type(exc).__name__}: {exc}")
        return False
    record("D", "TensorFlow / Keras", "PASS", f"TF {tf.__version__}, Keras {tf.keras.__version__}")
    devices = [d.device_type + ":" + d.name.split(":")[-1] for d in tf.config.list_physical_devices()]
    gpu = [d for d in devices if d.startswith("GPU")]
    record("D", "compute devices", "PASS" if gpu else "WARN",
           f"{devices}" + ("" if gpu else " - CPU only: TensorFlow >= 2.11 has no native Windows GPU; "
                           "the RTX GPU needs WSL2 + CUDA (see README Environment)"))
    return True


# --------------------------------------------------------------------------- E
def check_weights(exp_cfg: dict) -> None:
    import numpy as np
    import tensorflow as tf
    from config import RunSpec, resolve_run
    from models import build_model, count_trainable

    cache = Path.home() / ".keras" / "models"
    for name in exp_cfg["backbones"]:
        path = cache / f"{name.lower()}_notop.h5"
        if not expect("E", f"{name} weight file", path.is_file() and path.stat().st_size > 1_000_000,
                      f"{path} ({path.stat().st_size:,} bytes)" if path.is_file() else f"{path} missing"):
            continue
        record("E", f"{name} weight SHA-256", "INFO", sha256_file(path))
        totals = {}
        for strategy in ("FE", "PFT", "FFT"):
            run = resolve_run(exp_cfg, RunSpec("S3", name, 42, strategy))
            model = build_model(run, weights="imagenet")
            got = count_trainable(model)
            totals[strategy] = got
            expect("E", f"{name} {strategy} trainable params", got == run["expected_trainable_params"],
                   f"{got:,} (Table 3.8: {run['expected_trainable_params']:,})")
            if strategy == "FE":
                total = int(model.count_params())
                ref = {"EfficientNetB0": 4_052_133, "EfficientNetB2": 7_771_387}[name]
                expect("E", f"{name} total params", total == ref, f"{total:,} (Table 3.8: {ref:,})")
                backbone = model.get_layer(name.lower())
                layer_names = [l.name for l in backbone.layers]
                pft = run["backbone_config"]["pft_from_layer"]
                expect("E", f"{name} PFT start layer present", pft in layer_names, pft)
                stem = backbone.get_layer("stem_conv").get_weights()[0]
                rand = getattr(tf.keras.applications, name)(include_top=False, weights=None,
                                                            input_shape=(224, 224, 3))
                rnd = rand.get_layer("stem_conv").get_weights()[0]  # kernel shape is input-size free
                expect("E", f"{name} ImageNet weights actually loaded", not np.allclose(stem, rnd),
                       f"stem_conv |w| mean {np.abs(stem).mean():.4f} vs random {np.abs(rnd).mean():.4f}")
                # Sanity: frozen FE backbone must give identical features for the same batch twice
                x = np.random.default_rng(0).uniform(0, 255, (2, *model.input_shape[1:])).astype("float32")
                y1, y2 = model(x, training=False).numpy(), model(x, training=False).numpy()
                expect("E", f"{name} deterministic inference", np.allclose(y1, y2), f"max diff {np.abs(y1 - y2).max():.2e}")
            tf.keras.backend.clear_session()


# --------------------------------------------------------------------------- F
def check_docs() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for ref in re.findall(r"`((?:docs|data|src|configs|reports|legacy|proposal)/[^`*<>{}]+?)`", readme):
        ref = ref.rstrip("/")
        if any(ch in ref for ch in "{}<>*") or ref.startswith("runs/"):
            continue
        p = ROOT / ref
        expect("F", f"README reference {ref}", p.exists(), "exists" if p.exists() else "MISSING", warn_only=True)
    prd = (ROOT / "PRD_Tesis_EfficientNet.md").read_text(encoding="utf-8")
    old = "MobileNetV2" in prd and "Matriks 12 konfigurasi" in prd
    expect("F", "root PRD matches v2 design (54 runs, no MobileNetV2)", not old,
           "PRD_Tesis_EfficientNet.md is still v1.2 (12 runs, MobileNetV2, weighted CE)" if old else "ok", warn_only=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--no-tf", action="store_true", help="skip TensorFlow checks (B-tf, D-tf, E)")
    args = parser.parse_args()

    import yaml
    data_cfg = yaml.safe_load((ROOT / "configs/data.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8"))
    manifest = read_csv(ROOT / data_cfg["study_manifest"])
    started = time.perf_counter()

    def run(section: str, fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - a crashing section is itself a finding
            record(section, "section crashed", "FAIL", f"{type(exc).__name__}: {exc}")
            return None

    run("A", lambda: check_archive(data_cfg))
    tf_ok = bool(run("D", check_environment)) if not args.no_tf else False
    run("C", lambda: check_design(data_cfg, exp_cfg, manifest))
    run("F", check_docs)
    if not args.skip_images:
        run("B", lambda: check_images(data_cfg, manifest, use_tf=tf_ok))
    if tf_ok:
        run("E", lambda: check_weights(exp_cfg))

    counts = Counter(r["status"] for r in RESULTS)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.perf_counter() - started, 1),
               "python": sys.version.split()[0], "counts": dict(counts), "results": RESULTS}
    (out / "qa_materials.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    titles = {"A": "Arsip dataset", "B": "Citra hasil ekstrak", "C": "Manifest, split, dan manipulasi kebocoran",
              "D": "Environment", "E": "Bobot ImageNet dan model", "F": "Dokumentasi"}
    lines = ["# QA bahan penelitian", "", f"Dibuat {payload['generated']} oleh `scripts/qa_materials.py` "
             f"({payload['seconds']} s, Python {payload['python']}).", "",
             f"Ringkasan: **{counts.get('PASS', 0)} PASS, {counts.get('WARN', 0)} WARN, {counts.get('FAIL', 0)} FAIL**.", ""]
    for sec in "ABCDEF":
        rows = [r for r in RESULTS if r["section"] == sec]
        if not rows:
            continue
        lines += [f"## {sec}. {titles[sec]}", "", "| Status | Cek | Detail |", "|---|---|---|"]
        lines += [f"| {r['status']} | {r['check']} | {r['detail'].replace('|', '/')} |" for r in rows]
        lines.append("")
    (out / "qa_materials.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nPASS {counts.get('PASS', 0)}  WARN {counts.get('WARN', 0)}  FAIL {counts.get('FAIL', 0)}"
          f"  -> reports/qa_materials.md", flush=True)
    return 1 if counts.get("FAIL") else 0


if __name__ == "__main__":
    raise SystemExit(main())
