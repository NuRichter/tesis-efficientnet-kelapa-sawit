#!/usr/bin/env python3
"""Build the study manifest for the leakage x transfer-learning design (proposal v2).

Input : data/manifest_final.csv (audit output; its legacy `split` column is ignored).
Output: data/study_manifest.csv            one row per image
        data/study_manifest.meta.json      counts, holdout definition, merge log
        data/audit/photo_merge_review.csv  ambiguous pHash pairs for visual review

Grouping levels
  photo_id      corrected source-photo identity (filename normalisation, truncated
                millisecond fields, and pHash near-duplicates <= --merge-threshold)
  source_group  carton folder (source_group_id from the audit)
  component_id  cartons merged with union-find when they share a photo_id
  role          "holdout" for the frozen carton holdout H, else "development"

Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HOLDOUT_GROUPS = ("diseased::karton7 (108)", "healthy::Karton 15 (104 Daun)")
IMG_STEM = re.compile(r"^IMG_(\d{8})_(\d{6})_(\d+)$")
EPOCH_STEM = re.compile(r"^(\d{13})$")


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic representative: lexicographically smallest
            keep, drop = sorted((ra, rb))
            self.parent[drop] = keep


def normalize_photo_stem(filename: str) -> str:
    """Strip crop suffixes and filename typos from a crop file name.

    Examples: "IMG_x A.jpg" -> "IMG_x"; "IMG_x Bjpg.jpg" -> "IMG_x";
    "IMG_x. Ajpg.jpg" -> "IMG_x"; "IMG_x  A.jpg" -> "IMG_x"; "IMG_x a.jpg" -> "IMG_x";
    "IMG_x 2.jpg" -> "IMG_x"; "1713412858398 B.jpg" -> "1713412858398".
    """
    stem = Path(filename).stem.strip()
    stem = re.sub(r"jpe?g$", "", stem, flags=re.IGNORECASE).strip()
    stem = re.sub(r"(?:\s+(?:[A-Z]|\d+))+$", "", stem, flags=re.IGNORECASE)
    return stem.rstrip(". ").strip()


def capture_date(photo_stem: str) -> str:
    """Capture date (YYYY-MM-DD) from an IMG_ timestamp or a 13-digit epoch-ms name."""
    match = IMG_STEM.match(photo_stem)
    if match:
        d = match.group(1)
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    match = EPOCH_STEM.match(photo_stem)
    if match:
        from datetime import datetime, timedelta, timezone

        # Tanah Laut is in WITA (UTC+8)
        stamp = datetime.fromtimestamp(int(photo_stem) / 1000, timezone(timedelta(hours=8)))
        return stamp.strftime("%Y-%m-%d")
    return "unknown"


def hamming(hex_a: str, hex_b: str) -> int:
    return bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1")


def build(rows: list[dict[str, str]], merge_threshold: int, review_max: int):
    photo_uf = UnionFind()
    stems = {}
    merge_log: list[dict[str, str]] = []
    for row in rows:
        stem = normalize_photo_stem(row["relative_path"].rsplit("/", 1)[-1])
        stems[row["image_id"]] = stem
        photo_uf.find(stem)
        if stem != row["photo_group_id"]:
            merge_log.append(
                {"rule": "filename_normalisation", "image_id": row["image_id"],
                 "from": row["photo_group_id"], "to": stem, "detail": row["relative_path"]}
            )

    # truncated millisecond field within one carton, e.g. ..._145122_19 vs ..._145122_199
    by_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_group[row["source_group_id"]].add(stems[row["image_id"]])
    for group, group_stems in by_group.items():
        parsed = [(s, IMG_STEM.match(s)) for s in sorted(group_stems)]
        for (s1, m1), (s2, m2) in itertools.combinations(parsed, 2):
            if m1 and m2 and m1.group(1, 2) == m2.group(1, 2):
                ms1, ms2 = m1.group(3), m2.group(3)
                if ms1 != ms2 and (ms1.startswith(ms2) or ms2.startswith(ms1)):
                    photo_uf.union(s1, s2)
                    merge_log.append({"rule": "truncated_millis", "image_id": "", "from": s1,
                                      "to": s2, "detail": group})

    # perceptual-hash near duplicates across different photos
    review: list[dict[str, str]] = []
    for a, b in itertools.combinations(rows, 2):
        if stems[a["image_id"]] == stems[b["image_id"]]:
            continue
        distance = hamming(a["phash"], b["phash"])
        if distance <= merge_threshold:
            photo_uf.union(stems[a["image_id"]], stems[b["image_id"]])
            merge_log.append({"rule": f"phash<={merge_threshold}", "image_id": "",
                              "from": a["relative_path"], "to": b["relative_path"],
                              "detail": f"hamming={distance}"})
        elif distance <= review_max:
            review.append({
                "image_a": a["image_id"], "image_b": b["image_id"],
                "relative_path_a": a["relative_path"], "relative_path_b": b["relative_path"],
                "label_a": a["label"], "label_b": b["label"],
                "same_carton": str(a["source_group_id"] == b["source_group_id"]).lower(),
                "hamming_distance": str(distance), "review_status": "pending",
                "decision": "", "note": "",
            })

    photo_of = {row["image_id"]: photo_uf.find(stems[row["image_id"]]) for row in rows}

    # components: cartons that share a photo
    carton_uf = UnionFind()
    photo_cartons: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        carton_uf.find(row["source_group_id"])
        photo_cartons[photo_of[row["image_id"]]].add(row["source_group_id"])
    for cartons in photo_cartons.values():
        ordered = sorted(cartons)
        for other in ordered[1:]:
            carton_uf.union(ordered[0], other)
    component_root = {g: carton_uf.find(g) for g in by_group}
    # stable readable component names: SK* for diseased, SH* for healthy, ordered by carton number
    def carton_number(group: str) -> int:
        return int(re.search(r"(\d+)", group.split("::", 1)[1]).group(1))

    # Names follow proposal Table 3.4: development components SK1..SK7 / SH1..SH7 in carton
    # order; the holdout cartons become H_SK / H_SH.
    names: dict[str, str] = {}
    holdout_roots = {component_root[g] for g in HOLDOUT_GROUPS if g in component_root}
    for label, prefix in (("diseased", "SK"), ("healthy", "SH")):
        roots = sorted({component_root[g] for g in by_group if g.startswith(label + "::")},
                       key=lambda root: min(carton_number(g) for g in by_group if component_root[g] == root))
        index = 0
        for root in roots:
            if root in holdout_roots:
                names[root] = f"H_{prefix}"
            else:
                index += 1
                names[root] = f"{prefix}{index}"

    out = []
    for row in rows:
        group = row["source_group_id"]
        out.append({
            "image_id": row["image_id"],
            "relative_path": row["relative_path"],
            "label": row["label"],
            "source_group_id": group,
            "photo_group_id_audit": row["photo_group_id"],
            "photo_id": photo_of[row["image_id"]],
            "component_id": names[component_root[group]],
            "capture_date": capture_date(stems[row["image_id"]]),
            "role": "holdout" if group in HOLDOUT_GROUPS else "development",
            "sha256": row["sha256"],
            "width": row["width"],
            "height": row["height"],
            "size_bytes": row["size_bytes"],
            "phash": row["phash"],
        })
    return out, merge_log, review


def check_holdout_isolation(rows: list[dict[str, str]]) -> dict[str, object]:
    holdout = [r for r in rows if r["role"] == "holdout"]
    dev = [r for r in rows if r["role"] == "development"]
    shared_photos = {r["photo_id"] for r in holdout} & {r["photo_id"] for r in dev}
    shared_components = {r["component_id"] for r in holdout} & {r["component_id"] for r in dev}
    if shared_photos or shared_components:
        raise ValueError(f"Holdout H is not isolated: photos={sorted(shared_photos)[:5]} "
                         f"components={sorted(shared_components)}")
    if {r["label"] for r in holdout} != {"healthy", "diseased"}:
        raise ValueError("Holdout H must contain both classes")
    return {"shared_photos": 0, "shared_components": 0}


def summarize(rows, merge_log, review, source_path: Path, merge_threshold: int):
    def count(subset, key):
        return dict(sorted(Counter(r[key] for r in subset).items()))

    dev = [r for r in rows if r["role"] == "development"]
    hold = [r for r in rows if r["role"] == "holdout"]
    photos = defaultdict(list)
    for r in rows:
        photos[r["photo_id"]].append(r)
    crops_per_photo = Counter(len(v) for v in photos.values())
    return {
        "source_manifest": str(source_path.as_posix()),
        "source_manifest_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "images": len(rows),
        "labels": count(rows, "label"),
        "photos": len(photos),
        "photos_by_label": {lab: len({r["photo_id"] for r in rows if r["label"] == lab})
                            for lab in ("healthy", "diseased")},
        "crops_per_photo": {str(k): v for k, v in sorted(crops_per_photo.items())},
        "photos_spanning_cartons": sum(len({r["source_group_id"] for r in v}) > 1 for v in photos.values()),
        "components": sorted({r["component_id"] for r in rows}),
        "component_members": {c: sorted({r["source_group_id"] for r in rows if r["component_id"] == c})
                              for c in sorted({r["component_id"] for r in rows})},
        "capture_date_by_label": {lab: count([r for r in rows if r["label"] == lab], "capture_date")
                                  for lab in ("healthy", "diseased")},
        "holdout_groups": list(HOLDOUT_GROUPS),
        "development": {"images": len(dev), "labels": count(dev, "label"),
                        "photos": len({r["photo_id"] for r in dev}),
                        "components": len({r["component_id"] for r in dev})},
        "holdout": {"images": len(hold), "labels": count(hold, "label"),
                    "photos": len({r["photo_id"] for r in hold})},
        "holdout_isolation": check_holdout_isolation(rows),
        "phash_merge_threshold": merge_threshold,
        "merge_log": merge_log,
        "pending_visual_review_pairs": len(review),
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest_final.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/study_manifest.csv"))
    parser.add_argument("--review-output", type=Path, default=Path("data/audit/photo_merge_review.csv"))
    parser.add_argument("--merge-threshold", type=int, default=6,
                        help="pHash Hamming distance at or below which two photos are merged (audit threshold).")
    parser.add_argument("--review-max", type=int, default=10,
                        help="Pairs above the merge threshold and at or below this value go to visual review.")
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8", newline="") as stream:
        source = [r for r in csv.DictReader(stream) if r.get("status", "valid") == "valid"]
    rows, merge_log, review = build(source, args.merge_threshold, args.review_max)
    meta = summarize(rows, merge_log, review, args.manifest, args.merge_threshold)
    write_csv(args.output, rows)
    if review:
        write_csv(args.review_output, review)
    meta_path = args.output.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    brief = {k: meta[k] for k in ("images", "photos", "photos_by_label", "crops_per_photo",
                                   "photos_spanning_cartons", "development", "holdout",
                                   "pending_visual_review_pairs")}
    print(json.dumps(brief, indent=2))
    print(f"Wrote {args.output} and {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
