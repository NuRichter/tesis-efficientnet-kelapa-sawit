"""Contract tests for the v2 design. TensorFlow is NOT needed (numpy, scipy, pyyaml only).

Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import STRATEGIES, RunSpec, all_run_specs, load_configs, load_subsets, resolve_run  # noqa: E402
from make_splits import leakage  # noqa: E402
from stats import (bootstrap_macro_f1, bootstrap_weights, cluster_count_tensor, cluster_strata,  # noqa: E402
                   counts, holm, macro_f1_from_counts, mcnemar_exact, metrics_from_counts)
from study_manifest import normalize_photo_stem  # noqa: E402


def read(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PhotoGrouping(unittest.TestCase):
    def test_filename_normalisation(self):
        cases = {
            "IMG_20240328_164939_325 A.jpg": "IMG_20240328_164939_325",
            "IMG_20240328_163459_304 Bjpg.jpg": "IMG_20240328_163459_304",
            "IMG_20240404_142530_740. Ajpg.jpg": "IMG_20240404_142530_740",
            "IMG_20240328_155442_444  A.jpg": "IMG_20240328_155442_444",
            "IMG_20240404_135905_763 a.jpg": "IMG_20240404_135905_763",
            "IMG_20240328_165422_752 2.jpg": "IMG_20240328_165422_752",
            "IMG_20240328_164942_189.jpg": "IMG_20240328_164942_189",
            "1713412858398 B.jpg": "1713412858398",
        }
        for name, expected in cases.items():
            self.assertEqual(normalize_photo_stem(name), expected, name)


class StudyManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(ROOT / "data/study_manifest.csv")

    def test_counts(self):
        self.assertEqual(len(self.rows), 1583)
        self.assertEqual(Counter(r["label"] for r in self.rows), {"diseased": 899, "healthy": 684})
        roles = Counter((r["role"], r["label"]) for r in self.rows)
        self.assertEqual(roles[("holdout", "diseased")], 108)
        self.assertEqual(roles[("holdout", "healthy")], 104)
        self.assertEqual(len({r["component_id"] for r in self.rows if r["role"] == "development"}), 14)

    def test_every_photo_has_siblings_after_correction(self):
        per_photo = Counter(r["photo_id"] for r in self.rows)
        self.assertEqual(min(per_photo.values()), 2)

    def test_photos_never_span_labels_or_components(self):
        for key in ("label", "component_id", "role"):
            spans = {}
            for r in self.rows:
                spans.setdefault(r["photo_id"], set()).add(r[key])
            self.assertTrue(all(len(v) == 1 for v in spans.values()), key)

    def test_capture_date_confound_is_recorded(self):
        dates = {lab: {r["capture_date"] for r in self.rows if r["label"] == lab} for lab in ("healthy", "diseased")}
        self.assertEqual(dates["healthy"], {"2024-04-18"})
        self.assertEqual(dates["diseased"], {"2024-03-28", "2024-04-04"})


class Splits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_cfg, cls.exp_cfg = load_configs(ROOT)
        cls.rows = [r for r in read(ROOT / "data/study_manifest.csv") if r["role"] == "development"]

    def test_manipulation_check_and_equal_training_sets(self):
        for seed in self.exp_cfg["seeds"]:
            train_counts = []
            for scenario in self.exp_cfg["scenarios"]:
                mapping = {r["image_id"]: r["split"] for r in read(ROOT / f"data/splits/seed{seed}_{scenario}.csv")}
                self.assertEqual(set(mapping), {r["image_id"] for r in self.rows})
                test_le, val_le = leakage(self.rows, mapping, "test"), leakage(self.rows, mapping, "validation")
                if scenario == "S1":
                    self.assertGreater(test_le["le_photo"], 50)
                else:
                    self.assertEqual(test_le["le_photo"], 0)
                    self.assertEqual(val_le["le_photo"], 0)
                if scenario == "S3":
                    self.assertEqual(test_le["le_carton"], 0)
                    self.assertEqual(val_le["le_carton"], 0)
                label = {r["image_id"]: r["label"] for r in self.rows}
                train_counts.append(Counter(label[i] for i, s in mapping.items() if s == "train"))
                subsets = load_subsets(ROOT, self.data_cfg, scenario, seed)  # raises on any leakage
                self.assertEqual(len(subsets["holdout"]), 212)
            self.assertTrue(all(c == train_counts[0] for c in train_counts), f"seed {seed}")

    def test_proposal_sizes_are_reproduced(self):
        summary = json.loads((ROOT / "data/splits/summary.json").read_text(encoding="utf-8"))
        s3 = summary["seeds"]["42"]["scenarios"]["S3"]["sizes"]
        self.assertEqual((s3["train"], s3["validation"], s3["test"]), (946, 258, 167))
        totals = {seed: sum(summary["seeds"][seed]["equalised_train_per_class"].values()) for seed in ("42", "123", "2026")}
        self.assertEqual(totals, {"42": 946, "123": 960, "2026": 935})


class Design(unittest.TestCase):
    def test_54_runs_in_dependency_order(self):
        _, exp_cfg = load_configs(ROOT)
        specs = all_run_specs(exp_cfg)
        self.assertEqual(len(specs), 54)
        seen = set()
        for spec in specs:
            if spec.fe_parent:
                self.assertIn(spec.fe_parent, seen)
            seen.add(spec)
        codes = {resolve_run(exp_cfg, s)["config_code"] for s in specs}
        self.assertEqual(codes, {f"E{i:02d}" for i in range(1, 19)})


class Stats(unittest.TestCase):
    def test_metrics(self):
        y = ["healthy"] * 100 + ["diseased"] * 100
        p = ["healthy"] * 80 + ["diseased"] * 20 + ["healthy"] * 10 + ["diseased"] * 90
        m = metrics_from_counts(counts(y, p))
        self.assertAlmostEqual(m["accuracy"], 0.85)
        self.assertAlmostEqual(m["macro_f1"], 0.849624060150376, places=9)
        self.assertAlmostEqual(m["recall_diseased"], 0.9)
        self.assertAlmostEqual(float(macro_f1_from_counts(counts(y, p))), m["macro_f1"], places=12)

    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_cluster_bootstrap(self):
        clusters = [f"p{i // 3}" for i in range(30)]
        y = ["diseased" if i < 15 else "healthy" for i in range(30)]
        pred = [y[i] if i % 4 else ("healthy" if y[i] == "diseased" else "diseased") for i in range(30)]
        ids, cc = cluster_count_tensor(clusters, y, [pred, y])
        self.assertEqual(cc.sum(axis=(0, 2)).tolist(), [30, 30])
        strata = cluster_strata(clusters, y)
        w = bootstrap_weights(np.random.default_rng(1), len(ids), 500, strata=strata)
        self.assertTrue((w.sum(axis=1) == len(ids)).all())
        diseased = np.array(strata) == "diseased"
        self.assertTrue((w[:, diseased].sum(axis=1) == diseased.sum()).all())  # class mix fixed
        samples = bootstrap_macro_f1(cc, w)
        self.assertEqual(samples.shape, (500, 2))
        self.assertTrue(np.allclose(samples[:, 1], 1.0))  # perfect model stays perfect
        self.assertLess(samples[:, 0].mean(), 1.0)

    def test_mcnemar(self):
        y = ["diseased"] * 20
        res = mcnemar_exact(y, ["diseased"] * 20, ["diseased"] * 10 + ["healthy"] * 10)
        self.assertEqual((res["a_right_b_wrong"], res["a_wrong_b_right"]), (10, 0))
        self.assertLess(res["p"], 0.01)


class AnalysisEndToEnd(unittest.TestCase):
    """Fake predictions for all 54 runs -> analyze_results.py must produce every report."""

    def test_analysis_runs_on_synthetic_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copytree(ROOT / "configs", tmp / "configs")
            (tmp / "data").mkdir()
            shutil.copy(ROOT / "data/study_manifest.csv", tmp / "data/study_manifest.csv")
            shutil.copytree(ROOT / "data/splits", tmp / "data/splits")
            data_cfg, exp_cfg = load_configs(tmp)
            rng = random.Random(0)
            for spec in all_run_specs(exp_cfg):
                subsets = load_subsets(tmp, data_cfg, spec.scenario, spec.seed)
                run_dir = tmp / "runs" / spec.run_id
                run_dir.mkdir(parents=True)
                acc = {"S1": 0.97, "S2": 0.9, "S3": 0.85}[spec.scenario] + 0.01 * STRATEGIES.index(spec.strategy)
                for name in ("test", "holdout"):
                    with (run_dir / f"predictions_{name}.csv").open("w", encoding="utf-8", newline="") as f:
                        wr = csv.writer(f)
                        wr.writerow(["image_id", "photo_id", "component_id", "source_group_id", "true_label",
                                     "predicted_label", "p_healthy", "p_diseased"])
                        a = acc if name == "test" else 0.8
                        for r in subsets[name]:
                            other = "healthy" if r["label"] == "diseased" else "diseased"
                            pred = r["label"] if rng.random() < a else other
                            wr.writerow([r["image_id"], r["photo_id"], r["component_id"], r["source_group_id"],
                                         r["label"], pred, 0.5, 0.5])
                run = resolve_run(exp_cfg, spec)
                (run_dir / "run.json").write_text(json.dumps({
                    "status": "completed", "config_code": run["config_code"], "trainable_params": 0,
                    "selection": {"best_epoch": 1, "val_macro_f1": 0.9}}), encoding="utf-8")
            out = subprocess.run([sys.executable, str(ROOT / "src/analyze_results.py"), "--project-root", str(tmp),
                                  "--n-boot", "200"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            tests = json.loads((tmp / "reports/hypothesis_tests.json").read_text(encoding="utf-8"))
            for key in ("H1_internal_macro_f1", "H1_delta", "H2_holdout_macro_f1", "H3_interaction", "mcnemar_holdout"):
                self.assertIn(key, tests)
            self.assertLess(tests["H1_internal_macro_f1"]["friedman_p"], 0.05)  # S1 > S2 > S3 by construction
            self.assertEqual(len(read(tmp / "reports/results_runs.csv")), 54)
            self.assertEqual(len(read(tmp / "reports/results_configs.csv")), 18)


if __name__ == "__main__":
    unittest.main()
