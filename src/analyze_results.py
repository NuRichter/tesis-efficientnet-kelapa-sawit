#!/usr/bin/env python3
"""Aggregate all runs and test H1-H3 (proposal 3.9). Run only after all 54 runs are completed.

Outputs (reports/):
  results_runs.csv        one row per model: internal/holdout metrics, delta, cluster-bootstrap CIs, LE
  results_configs.csv     one row per configuration (E01-E18): mean +/- SD over seeds
  hypothesis_tests.json   H1 (Friedman + Wilcoxon/Holm), H2, H3 (difference-in-differences CI), McNemar
  results_summary.md      readable summary for Bab IV
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from config import PROJECT_ROOT, STRATEGIES, RunSpec, all_run_specs, load_configs, resolve
from stats import (bootstrap_macro_f1, bootstrap_weights, cluster_count_tensor, cluster_strata, counts,
                   friedman_with_posthoc, holm, mcnemar_exact, metrics_from_counts, percentile_ci)


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return sorted(csv.DictReader(stream), key=lambda r: r["image_id"])


def load_runs(root: Path, data_cfg, exp_cfg, prefix: str, allow_partial: bool):
    runs_dir = resolve(root, data_cfg["runs_dir"])
    runs, missing = {}, []
    for spec in all_run_specs(exp_cfg):
        d = runs_dir / f"{prefix}{spec.run_id}"
        meta_path = d / "run.json"
        if not meta_path.is_file() or json.loads(meta_path.read_text(encoding="utf-8")).get("status") != "completed":
            missing.append(spec.run_id)
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("smoke") and not prefix:
            raise ValueError(f"{spec.run_id} is a smoke run inside the thesis run directory")
        runs[spec] = {"meta": meta, "test": read_predictions(d / "predictions_test.csv"),
                      "holdout": read_predictions(d / "predictions_holdout.csv")}
    if missing and not allow_partial:
        raise SystemExit(f"{len(missing)} runs are not completed (first: {missing[:3]}). Holdout H stays "
                         "blinded until all runs finish; use --allow-partial only for pipeline checks.")
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--run-prefix", default="")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--boot-seed", type=int, default=2026)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data_cfg, exp_cfg = load_configs(root)
    out_dir = args.output_dir or resolve(root, data_cfg["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root, data_cfg, exp_cfg, args.run_prefix, args.allow_partial)
    if not runs:
        raise SystemExit("No completed runs found.")
    split_summary = json.loads((resolve(root, data_cfg["splits_dir"]) / "summary.json").read_text(encoding="utf-8"))

    # ---- evaluation sets: holdout H (shared by all models) and one internal test per (scenario, seed)
    eval_sets: dict[tuple, list[RunSpec]] = defaultdict(list)
    for spec in runs:
        eval_sets[("test", spec.scenario, spec.seed)].append(spec)
        eval_sets[("holdout",)].append(spec)
    rng = np.random.default_rng(args.boot_seed)
    point, boot = {}, {}
    for key, specs in eval_sets.items():
        subset = key[0]
        ref = runs[specs[0]][subset]
        for s in specs:  # every model on this set must see the same images
            if [r["image_id"] for r in runs[s][subset]] != [r["image_id"] for r in ref]:
                raise ValueError(f"Image lists differ within evaluation set {key}")
        clusters = [r["photo_id"] for r in ref]
        y_true = [r["true_label"] for r in ref]
        preds = [[r["predicted_label"] for r in runs[s][subset]] for s in specs]
        _, cc = cluster_count_tensor(clusters, y_true, preds)
        # photo-cluster bootstrap, stratified by class (evaluation-set composition is fixed by design)
        w = bootstrap_weights(rng, cc.shape[0], args.n_boot, strata=cluster_strata(clusters, y_true))
        samples = bootstrap_macro_f1(cc, w)  # [n_boot, n_models]
        for m, s in enumerate(specs):
            point[(s, subset)] = metrics_from_counts(counts(y_true, preds[m]))
            boot[(s, subset)] = samples[:, m]

    # ---- per-run table
    run_rows = []
    for spec in sorted(runs, key=lambda s: (s.scenario, s.backbone, STRATEGIES.index(s.strategy), s.seed)):
        meta = runs[spec]["meta"]
        it, ho = point[(spec, "test")], point[(spec, "holdout")]
        delta_samples = boot[(spec, "test")] - boot[(spec, "holdout")]
        lo_h, hi_h = percentile_ci(boot[(spec, "holdout")])
        lo_d, hi_d = percentile_ci(delta_samples)
        le = split_summary["seeds"][str(spec.seed)]["scenarios"][spec.scenario]["leakage_test"]
        run_rows.append({
            "run_id": spec.run_id, "config_code": meta["config_code"], "scenario": spec.scenario,
            "backbone": spec.backbone, "strategy": spec.strategy, "seed": spec.seed,
            "best_epoch": meta["selection"]["best_epoch"], "val_macro_f1": round(meta["selection"]["val_macro_f1"], 4),
            "internal_macro_f1": round(it["macro_f1"], 4), "holdout_macro_f1": round(ho["macro_f1"], 4),
            "holdout_macro_f1_ci_low": round(float(lo_h), 4), "holdout_macro_f1_ci_high": round(float(hi_h), 4),
            "delta": round(it["macro_f1"] - ho["macro_f1"], 4),
            "delta_ci_low": round(float(lo_d), 4), "delta_ci_high": round(float(hi_d), 4),
            "internal_recall_diseased": round(it["recall_diseased"], 4),
            "holdout_recall_diseased": round(ho["recall_diseased"], 4),
            "holdout_precision_diseased": round(ho["precision_diseased"], 4),
            "holdout_accuracy": round(ho["accuracy"], 4),
            "holdout_cm_tp_fp_fn_tn": f"{ho['tp']}/{ho['fp']}/{ho['fn']}/{ho['tn']}",
            "internal_n": it["n"], "le_photo_test": le["le_photo"], "le_carton_test": le["le_carton"],
            "trainable_params": meta["trainable_params"], "train_seconds": meta.get("train_seconds"),
        })
    write_csv(out_dir / "results_runs.csv", run_rows)

    # ---- per-configuration table (mean +/- SD over seeds)
    by_cfg = defaultdict(list)
    for row in run_rows:
        by_cfg[(row["config_code"], row["scenario"], row["backbone"], row["strategy"])].append(row)
    cfg_rows = []
    for (code, sc, bb, st), rows in sorted(by_cfg.items()):
        entry = {"config_code": code, "scenario": sc, "backbone": bb, "strategy": st, "n_seeds": len(rows)}
        for metric in ("internal_macro_f1", "holdout_macro_f1", "delta", "holdout_recall_diseased"):
            values = np.array([r[metric] for r in rows], dtype=float)
            entry[f"{metric}_mean"] = round(float(values.mean()), 4)
            entry[f"{metric}_sd"] = round(float(values.std(ddof=1)), 4) if len(values) > 1 else None
        cfg_rows.append(entry)
    write_csv(out_dir / "results_configs.csv", cfg_rows)

    tests = {"note": "alpha = 0.05; Holm-adjusted p-values in p_holm; complete design = 54 runs",
             "runs_analysed": len(runs)}
    lookup = {(r["scenario"], r["backbone"], r["strategy"], r["seed"]): r for r in run_rows}
    seeds = sorted({s.seed for s in runs})
    backbones = sorted({s.backbone for s in runs})
    scenarios = ["S1", "S2", "S3"]

    def table(cond_values, block_keys, metric, key_fn):
        rows = []
        for block in block_keys:
            vals = [lookup.get(key_fn(block, c)) for c in cond_values]
            if all(v is not None for v in vals):
                rows.append([v[metric] for v in vals])
        return np.array(rows, dtype=float)

    if len(runs) == len(all_run_specs(exp_cfg)):
        blocks_h1 = [(b, st, sd) for b in backbones for st in STRATEGIES for sd in seeds]
        key_h1 = lambda blk, sc: (sc, blk[0], blk[1], blk[2])
        tests["H1_internal_macro_f1"] = friedman_with_posthoc(table(scenarios, blocks_h1, "internal_macro_f1", key_h1), scenarios)
        tests["H1_delta"] = friedman_with_posthoc(table(scenarios, blocks_h1, "delta", key_h1), scenarios)
        blocks_h2 = [(sc, b, sd) for sc in scenarios for b in backbones for sd in seeds]
        key_h2 = lambda blk, st: (blk[0], blk[1], st, blk[2])
        tests["H2_holdout_macro_f1"] = friedman_with_posthoc(table(STRATEGIES, blocks_h2, "holdout_macro_f1", key_h2), STRATEGIES)
        for b in backbones:
            blk = [x for x in blocks_h2 if x[1] == b]
            tests[f"H2_holdout_macro_f1_{b}"] = friedman_with_posthoc(table(STRATEGIES, blk, "holdout_macro_f1", key_h2), STRATEGIES)
        tests["H3_interaction"] = interaction(runs, boot, point, backbones, seeds)
        tests["mcnemar_holdout"] = mcnemar_family(runs)
    else:
        tests["warning"] = "Design incomplete: hypothesis tests skipped (descriptive tables only)."
    (out_dir / "hypothesis_tests.json").write_text(json.dumps(tests, indent=2) + "\n", encoding="utf-8")
    write_summary(out_dir / "results_summary.md", cfg_rows, tests)
    print(f"Wrote results to {out_dir}")
    return 0


def interaction(runs, boot, point, backbones, seeds) -> dict:
    """I_ab = (Delta_S1,a - Delta_S3,a) - (Delta_S1,b - Delta_S3,b), averaged over backbone and seed."""
    out = {}
    for a, b in combinations(STRATEGIES, 2):
        est, samples = [], []
        for bb in backbones:
            for sd in seeds:
                def delta(sc, st, use_boot):
                    s = RunSpec(sc, bb, sd, st)
                    if use_boot:
                        return boot[(s, "test")] - boot[(s, "holdout")]
                    return point[(s, "test")]["macro_f1"] - point[(s, "holdout")]["macro_f1"]
                est.append((delta("S1", a, False) - delta("S3", a, False)) - (delta("S1", b, False) - delta("S3", b, False)))
                samples.append((delta("S1", a, True) - delta("S3", a, True)) - (delta("S1", b, True) - delta("S3", b, True)))
        mean_samples = np.mean(samples, axis=0)
        lo, hi = percentile_ci(mean_samples)
        out[f"I_{a}_{b}"] = {"estimate": round(float(np.mean(est)), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                             "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    return out


def mcnemar_family(runs) -> list[dict]:
    rows = []
    groups = defaultdict(dict)
    for s in runs:
        groups[(s.scenario, s.backbone, s.seed)][s.strategy] = runs[s]["holdout"]
    for (sc, bb, sd), by_st in sorted(groups.items()):
        for a, b in combinations(STRATEGIES, 2):
            if a in by_st and b in by_st:
                ya = by_st[a]
                res = mcnemar_exact([r["true_label"] for r in ya], [r["predicted_label"] for r in ya],
                                    [r["predicted_label"] for r in by_st[b]])
                rows.append({"scenario": sc, "backbone": bb, "seed": sd, "a": a, "b": b, **res})
    for row, adj in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adj
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, cfg_rows, tests) -> None:
    lines = ["# Ringkasan hasil (dibuat otomatis oleh analyze_results.py)", "",
             "| Kode | Skenario | Backbone | Strategi | Macro-F1 internal | Macro-F1 H | Δ |",
             "|---|---|---|---|---|---|---|"]
    fmt = lambda m, s: f"{m:.4f}" + (f" ± {s:.4f}" if s is not None else "")
    for r in cfg_rows:
        lines.append(f"| {r['config_code']} | {r['scenario']} | {r['backbone']} | {r['strategy']} | "
                     f"{fmt(r['internal_macro_f1_mean'], r['internal_macro_f1_sd'])} | "
                     f"{fmt(r['holdout_macro_f1_mean'], r['holdout_macro_f1_sd'])} | {fmt(r['delta_mean'], r['delta_sd'])} |")
    lines += ["", "Nilai = rata-rata ± simpangan baku antarseed. Uji hipotesis lengkap: `hypothesis_tests.json`.", ""]
    for key in ("H1_internal_macro_f1", "H1_delta", "H2_holdout_macro_f1"):
        if key in tests:
            t = tests[key]
            lines.append(f"- **{key}**: Friedman χ² = {t['friedman_chi2']:.3f}, p = {t['friedman_p']:.4g}, "
                         f"Kendall W = {t['kendall_w']:.3f} (n = {t['n_blocks']} blok)")
    if "H3_interaction" in tests:
        for k, v in tests["H3_interaction"].items():
            lines.append(f"- **{k}**: {v['estimate']:+.4f}, CI95% [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
