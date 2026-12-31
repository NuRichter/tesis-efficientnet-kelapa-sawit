#!/usr/bin/env python3
"""Generate the S1/S2/S3 development splits for every seed and run the manipulation check.

S1  image-level split, stratified by class (70/15/15)            -> photo + carton leakage
S2  photo-level split: photos shuffled per class, filled to 70/15/15 -> carton leakage only
S3  component-level split: per class one random component for validation,
    one for test, the rest for training                          -> no photo / carton leakage

Training sets are equalised per class across the three scenarios of a seed by randomly
dropping training images (split = "unused"); nothing moves between subsets.
Holdout H (role == "holdout") never appears in these files.

Algorithms mirror proposal/sumber/analisis/leak_sim.py so the proposal numbers can be
reproduced; the only difference is the corrected `photo_id` from study_manifest.py.
Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SCENARIOS = ("S1", "S2", "S3")
SUBSETS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def by_label(rows):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["image_id"]):
        groups[row["label"]].append(row)
    return dict(sorted(groups.items()))


def split_image_level(rows, seed: int) -> dict[str, str]:
    rnd = random.Random(seed)
    out: dict[str, str] = {}
    for _, items in by_label(rows).items():
        items = list(items)
        rnd.shuffle(items)
        n = len(items)
        a = round(RATIOS[0] * n)
        b = a + round(RATIOS[1] * n)
        for i, row in enumerate(items):
            out[row["image_id"]] = "train" if i < a else "validation" if i < b else "test"
    return out


def split_group_fill(rows, key: str, seed: int) -> dict[str, str]:
    """Shuffle groups per class and fill subsets in order until the target image counts."""
    rnd = random.Random(seed)
    out: dict[str, str] = {}
    for _, items in by_label(rows).items():
        groups = defaultdict(list)
        for row in items:
            groups[row[key]].append(row)
        keys = sorted(groups)
        rnd.shuffle(keys)
        n = len(items)
        filled = 0
        for k in keys:
            if filled < RATIOS[0] * n:
                subset = "train"
            elif filled < (RATIOS[0] + RATIOS[1]) * n:
                subset = "validation"
            else:
                subset = "test"
            for row in groups[k]:
                out[row["image_id"]] = subset
            filled += len(groups[k])
    return out


def split_component(rows, seed: int) -> dict[str, str]:
    rnd = random.Random(seed)
    out: dict[str, str] = {}
    for _, items in by_label(rows).items():
        # Order components by their lexicographically smallest carton name: this is the
        # union-find root used by leak_sim.py, so the proposal's S3 sizes are reproduced.
        root = defaultdict(set)
        for row in items:
            root[row["component_id"]].add(row["source_group_id"])
        components = sorted(root, key=lambda c: min(root[c]))
        if len(components) < 3:
            raise ValueError("S3 needs at least three components per class")
        rnd.shuffle(components)
        val_c, test_c = components[0], components[1]
        for row in items:
            c = row["component_id"]
            out[row["image_id"]] = "validation" if c == val_c else "test" if c == test_c else "train"
    return out


SPLITTERS = {
    "S1": split_image_level,
    "S2": lambda rows, seed: split_group_fill(rows, "photo_id", seed),
    "S3": split_component,
}


def equalise_train(rows, assignments: dict[str, dict[str, str]], seed: int) -> dict[str, int]:
    """Drop random training images so every scenario has the same per-class train counts."""
    label_of = {row["image_id"]: row["label"] for row in rows}
    counts = {
        s: Counter(label_of[i] for i, sub in assignments[s].items() if sub == "train")
        for s in assignments
    }
    labels = sorted({row["label"] for row in rows})
    target = {lab: min(counts[s][lab] for s in assignments) for lab in labels}
    for scenario, mapping in assignments.items():
        rnd = random.Random(f"equalise-{seed}-{scenario}")
        for lab in labels:
            train_ids = sorted(i for i, sub in mapping.items() if sub == "train" and label_of[i] == lab)
            surplus = len(train_ids) - target[lab]
            for image_id in rnd.sample(train_ids, surplus):
                mapping[image_id] = "unused"
    return target


def leakage(rows, mapping: dict[str, str], subset: str) -> dict[str, float]:
    """Share of `subset` images whose photo / carton / component / capture date occurs in train."""
    by_id = {row["image_id"]: row for row in rows}
    train = [by_id[i] for i, s in mapping.items() if s == "train"]
    evaluated = [by_id[i] for i, s in mapping.items() if s == subset]
    keys = {"photo": "photo_id", "carton": "source_group_id",
            "component": "component_id", "session": "capture_date"}
    out = {}
    for name, column in keys.items():
        seen = {r[column] for r in train}
        out[f"le_{name}"] = round(100 * sum(r[column] in seen for r in evaluated) / len(evaluated), 2)
    return out


def manipulation_check(scenario: str, test_le: dict, val_le: dict) -> list[str]:
    problems = []
    if scenario == "S1" and test_le["le_photo"] <= 0:
        problems.append("S1 must keep photo-level leakage (LE-foto > 0)")
    if scenario == "S2":
        if test_le["le_photo"] != 0 or val_le["le_photo"] != 0:
            problems.append("S2 must have LE-foto == 0 on validation and test")
    if scenario == "S3":
        for name, le in (("test", test_le), ("validation", val_le)):
            if le["le_photo"] != 0 or le["le_carton"] != 0 or le["le_component"] != 0:
                problems.append(f"S3 {name} must have LE-foto == LE-karton == 0")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate S1/S2/S3 splits for each seed.")
    parser.add_argument("--manifest", type=Path, default=Path("data/study_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--no-equalise", action="store_true",
                        help="Skip train-size equalisation (diagnostics only).")
    args = parser.parse_args()

    rows_all = read_rows(args.manifest)
    rows = [r for r in rows_all if r["role"] == "development"]
    holdout_ids = {r["image_id"] for r in rows_all if r["role"] == "holdout"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "manifest": args.manifest.as_posix(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "development_images": len(rows),
        "holdout_images": len(holdout_ids),
        "seeds": {},
    }
    failures = []
    for seed in args.seeds:
        assignments = {s: SPLITTERS[s](rows, seed) for s in SCENARIOS}
        before = {s: {"test": leakage(rows, assignments[s], "test")} for s in SCENARIOS}
        target = None if args.no_equalise else equalise_train(rows, assignments, seed)
        seed_summary = {"equalised_train_per_class": target, "scenarios": {}}
        for scenario in SCENARIOS:
            mapping = assignments[scenario]
            if set(mapping) & holdout_ids:
                raise AssertionError("holdout image leaked into a development split")
            label_of = {r["image_id"]: r["label"] for r in rows}
            sizes = Counter(mapping.values())
            per_label = {sub: dict(sorted(Counter(label_of[i] for i, s in mapping.items() if s == sub).items()))
                         for sub in (*SUBSETS, "unused")}
            test_le, val_le = leakage(rows, mapping, "test"), leakage(rows, mapping, "validation")
            problems = manipulation_check(scenario, test_le, val_le)
            failures += [f"seed {seed} {scenario}: {p}" for p in problems]
            path = args.output_dir / f"seed{seed}_{scenario}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image_id", "split"])
                writer.writerows(sorted(mapping.items()))
            comps = {sub: sorted({r["component_id"] for r in rows if mapping[r["image_id"]] == sub})
                     for sub in SUBSETS}
            seed_summary["scenarios"][scenario] = {
                "file": path.as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sizes": {sub: sizes.get(sub, 0) for sub in (*SUBSETS, "unused")},
                "labels": per_label,
                "components": comps if scenario == "S3" else None,
                "leakage_test": test_le,
                "leakage_validation": val_le,
                "leakage_test_before_equalisation": before[scenario]["test"],
                "manipulation_check": "pass" if not problems else problems,
            }
        summary["seeds"][str(seed)] = seed_summary

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for seed, info in summary["seeds"].items():
        for scenario, s in info["scenarios"].items():
            z, lt, lv = s["sizes"], s["leakage_test"], s["leakage_validation"]
            print(f"seed {seed} {scenario}: train/val/test/unused = {z['train']}/{z['validation']}/{z['test']}/{z['unused']}"
                  f" | test LE-foto {lt['le_photo']}% LE-karton {lt['le_carton']}% LE-sesi {lt['le_session']}%"
                  f" | val LE-foto {lv['le_photo']}% | check {s['manipulation_check'] if s['manipulation_check'] == 'pass' else 'FAIL'}")
    if failures:
        print("\n".join(failures))
        return 1
    print(f"Wrote {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
