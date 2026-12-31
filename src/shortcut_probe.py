#!/usr/bin/env python3
"""Shortcut / confound probes: how far can the label be predicted WITHOUT looking at the leaf?

Healthy and diseased crops were photographed on different days (healthy 2024-04-18;
diseased 2024-03-28 and 2024-04-04) and differ in crop resolution. These probes give a
non-deep-learning reference that every CNN result in Bab IV must be read against.

  metadata probe   width / height / file size / bytes-per-pixel  (manifest only, no images)
  colour probe     global colour statistics + hue histogram       (--with-images)
  session probe    within the diseased class, predict capture date from the same colour
                   features with leave-one-component-out CV       (--with-images)

All probes are fitted on the development pool only and scored on holdout H.
Requires numpy; --with-images also needs Pillow and the extracted dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from config import PROJECT_ROOT, load_configs, resolve
from stats import counts, metrics_from_counts


def logistic_fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 3000, lr: float = 0.1):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    w = np.zeros(z.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        grad = p - y
        w -= lr * (z.T @ grad / len(y) + l2 * w)
        b -= lr * grad.mean()
    return lambda xn: 1 / (1 + np.exp(-(((xn - mu) / sd) @ w + b)))


def score(rows, prob) -> dict:
    pred = ["diseased" if p >= 0.5 else "healthy" for p in prob]
    m = metrics_from_counts(counts([r["label"] for r in rows], pred))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()
            if k in ("macro_f1", "accuracy", "recall_diseased", "recall_healthy", "n")}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks for ties
        idx = s == v
        ranks[idx] = ranks[idx].mean()
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def metadata_features(rows) -> tuple[np.ndarray, list[str]]:
    names = ["width", "height", "size_bytes", "bytes_per_px"]
    x = np.array([[float(r["width"]), float(r["height"]), float(r["size_bytes"]),
                   float(r["size_bytes"]) / (float(r["width"]) * float(r["height"]))] for r in rows])
    return x, names


def colour_features(rows, dataset_root: Path) -> np.ndarray:
    from PIL import Image

    feats = []
    for r in rows:
        with Image.open(dataset_root / r["relative_path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            rgb = np.asarray(im, dtype=float) / 255
            hsv = np.asarray(im.convert("HSV"), dtype=float) / 255
        hue_hist = np.histogram(hsv[..., 0], bins=8, range=(0, 1))[0] / hsv[..., 0].size
        feats.append(np.concatenate([rgb.mean((0, 1)), rgb.std((0, 1)), hsv.mean((0, 1)), hsv.std((0, 1)), hue_hist]))
    return np.array(feats)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--with-images", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data_cfg, _ = load_configs(root)
    with resolve(root, data_cfg["study_manifest"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    dev = [r for r in rows if r["role"] == "development"]
    hold = [r for r in rows if r["role"] == "holdout"]
    y_dev = np.array([r["label"] == "diseased" for r in dev], dtype=float)
    y_all = np.array([r["label"] == "diseased" for r in rows], dtype=int)
    report: dict = {"note": "Reference probes; a CNN near these numbers may be exploiting acquisition cues.",
                    "capture_dates": sorted({(r["label"], r["capture_date"]) for r in rows})}

    x_all, names = metadata_features(rows)
    report["metadata_auc_all_images"] = {n: round(auc(y_all, x_all[:, i]), 4) for i, n in enumerate(names)}
    x_dev, _ = metadata_features(dev)
    x_hold, _ = metadata_features(hold)
    report["metadata_probe_holdout"] = score(hold, logistic_fit(np.log(x_dev), y_dev)(np.log(x_hold)))

    if args.with_images:
        dataset_root = resolve(root, data_cfg["dataset_root"])
        c_dev, c_hold = colour_features(dev, dataset_root), colour_features(hold, dataset_root)
        report["colour_probe_holdout"] = score(hold, logistic_fit(c_dev, y_dev)(c_hold))
        both = np.hstack([c_dev, np.log(x_dev)]), np.hstack([c_hold, np.log(x_hold)])
        report["colour_plus_metadata_probe_holdout"] = score(hold, logistic_fit(both[0], y_dev)(both[1]))
        # session probe inside the diseased class, leave-one-component-out
        dis = [i for i, r in enumerate(dev) if r["label"] == "diseased"]
        y_ses = np.array([dev[i]["capture_date"] == "2024-04-04" for i in dis], dtype=float)
        comp = np.array([dev[i]["component_id"] for i in dis])
        correct = 0
        for c in sorted(set(comp)):
            tr, te = comp != c, comp == c
            prob = logistic_fit(c_dev[dis][tr], y_ses[tr])(c_dev[dis][te])
            correct += int(np.sum((prob >= 0.5) == (y_ses[te] == 1)))
        report["session_probe_diseased_loco_accuracy"] = round(correct / len(dis), 4)

    out = args.output or resolve(root, data_cfg["reports_dir"]) / "shortcut_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
