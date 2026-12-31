#!/usr/bin/env python3
"""Train one cell of the design (scenario x backbone x seed x strategy) and save predictions.

FE starts from ImageNet weights; PFT and FFT start from the best FE checkpoint of the same
scenario, backbone and seed. Checkpoint selection uses validation macro-F1 only.
Predictions on the internal test set and on holdout H are written to disk but no
test/holdout metric is printed: they are analysed by analyze_results.py after all runs.

Example:
  python src/train.py --scenario S3 --backbone EfficientNetB0 --seed 42 --strategy FE
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from config import PROJECT_ROOT, RunSpec, load_configs, load_subsets, resolve, resolve_run, sha256_file, split_path
from data_pipeline import build_datasets
from models import build_model, compile_model, count_trainable, import_tensorflow


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def run_dir_for(project_root: Path, data_cfg, spec: RunSpec, prefix: str) -> Path:
    return resolve(project_root, data_cfg["runs_dir"]) / f"{prefix}{spec.run_id}"


def is_completed(run_dir: Path) -> bool:
    path = run_dir / "run.json"
    return path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("status") == "completed"


def save_predictions(path: Path, rows, probabilities, labels) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "photo_id", "component_id", "source_group_id", "true_label",
                         "predicted_label", "p_healthy", "p_diseased"])
        for row, prob in zip(rows, probabilities, strict=True):
            pred = labels[int(prob.argmax())]
            writer.writerow([row["image_id"], row["photo_id"], row["component_id"], row["source_group_id"],
                             row["label"], pred, f"{float(prob[0]):.6f}", f"{float(prob[1]):.6f}"])


def train(spec: RunSpec, args) -> Path:
    tf = import_tensorflow()
    project_root = args.project_root
    data_cfg, exp_cfg = load_configs(project_root)
    run = resolve_run(exp_cfg, spec)
    if args.max_epochs:
        run["max_epochs"] = args.max_epochs
    run_dir = run_dir_for(project_root, data_cfg, spec, args.run_prefix)
    if is_completed(run_dir) and not args.force:
        print(f"skip {run_dir.name}: already completed")
        return run_dir
    if run_dir.exists():
        if not args.force:
            raise FileExistsError(f"{run_dir} exists but is not completed; re-run with --force")
        shutil.rmtree(run_dir)

    parent_ckpt = None
    if spec.fe_parent is not None:
        parent_dir = run_dir_for(project_root, data_cfg, spec.fe_parent, args.run_prefix)
        parent_ckpt = parent_dir / "best.weights.h5"
        if not is_completed(parent_dir) or not parent_ckpt.is_file():
            raise FileNotFoundError(f"{spec.strategy} needs the completed FE run {parent_dir}")

    subsets = load_subsets(project_root, data_cfg, spec.scenario, spec.seed)
    dataset_root = resolve(project_root, data_cfg["dataset_root"])
    run_dir.mkdir(parents=True)

    tf.keras.utils.set_random_seed(spec.seed)
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()
    datasets = build_datasets(tf, subsets, dataset_root, run)

    weights = None if (parent_ckpt or args.no_imagenet) else "imagenet"
    model = build_model(run, weights=weights)
    if parent_ckpt:
        model.load_weights(parent_ckpt)
    trainable = count_trainable(model)
    expected = run.get("expected_trainable_params")
    if expected is not None and trainable != expected and not args.allow_param_mismatch:
        raise ValueError(f"Trainable params {trainable} != expected {expected} for {spec.run_id}")
    compile_model(model, float(run["strategy_config"]["learning_rate"]))

    manifest_path = resolve(project_root, data_cfg["study_manifest"])
    split_file = split_path(project_root, data_cfg, spec.scenario, spec.seed)
    meta = {
        "run_id": spec.run_id,
        "config_code": run["config_code"],
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "spec": spec.__dict__,
        "run_config": run,
        "fe_parent_checkpoint": str(parent_ckpt) if parent_ckpt else None,
        "fe_parent_checkpoint_sha256": sha256_file(parent_ckpt) if parent_ckpt else None,
        "initial_weights": "fe_checkpoint" if parent_ckpt else (weights or "random"),
        "trainable_params": trainable,
        "expected_trainable_params": expected,
        "study_manifest_sha256": sha256_file(manifest_path),
        "split_file": str(split_file),
        "split_file_sha256": sha256_file(split_file),
        "subset_sizes": {k: len(v) for k, v in subsets.items()},
        "smoke": bool(args.max_epochs or args.steps_per_epoch or args.no_imagenet),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "tensorflow": tf.__version__,
            "keras": getattr(tf.keras, "__version__", None),
            "devices": [d.name for d in tf.config.list_physical_devices()],
            "deterministic_ops": bool(args.deterministic),
        },
    }
    write_json(run_dir / "run.json", meta)

    ckpt = run_dir / "best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor=run["monitor"], mode=run["monitor_mode"],
                                           save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.EarlyStopping(monitor=run["monitor"], mode=run["monitor_mode"],
                                         patience=int(run["early_stopping_patience"]), restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    start = time.perf_counter()
    history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=int(run["max_epochs"]),
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.steps_per_epoch,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.perf_counter() - start
    if not ckpt.is_file():
        meta["status"] = "failed"
        meta["error"] = "no checkpoint written (NaN loss or no epoch completed)"
        write_json(run_dir / "run.json", meta)
        raise RuntimeError(meta["error"])
    model.load_weights(ckpt)

    hist = history.history
    scores = hist[run["monitor"]]
    best = max(range(len(scores)), key=lambda i: scores[i])  # first epoch with the max score
    selection = {
        "run_id": spec.run_id,
        "selection_split": "validation",
        "best_epoch": best + 1,
        "epochs_run": len(scores),
        "val_macro_f1": float(scores[best]),
        "val_recall_diseased": float(hist["val_recall_diseased"][best]),
        "val_loss": float(hist["val_loss"][best]),
    }
    write_json(run_dir / "selection.json", selection)

    labels = list(run["class_order"])
    for name in ("validation", "test", "holdout"):
        probs = model.predict(datasets[name], verbose=0)
        save_predictions(run_dir / f"predictions_{name}.csv", subsets[name], probs, labels)

    meta.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                train_seconds=round(train_seconds, 1), selection=selection)
    write_json(run_dir / "run.json", meta)
    print(json.dumps(selection, indent=2))
    return run_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenario", required=True, choices=["S1", "S2", "S3"])
    parser.add_argument("--backbone", required=True, choices=["EfficientNetB0", "EfficientNetB2"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--strategy", required=True, choices=["FE", "PFT", "FFT"])
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--run-prefix", default="", help="e.g. smoke_ for pipeline tests")
    parser.add_argument("--force", action="store_true", help="Delete and redo an existing run directory.")
    parser.add_argument("--deterministic", action="store_true", help="enable_op_determinism (slower).")
    parser.add_argument("--allow-param-mismatch", action="store_true")
    smoke = parser.add_argument_group("smoke-test options (never for thesis runs)")
    smoke.add_argument("--max-epochs", type=int)
    smoke.add_argument("--steps-per-epoch", type=int)
    smoke.add_argument("--no-imagenet", action="store_true", help="Random init; avoids weight download.")
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if (args.max_epochs or args.steps_per_epoch or args.no_imagenet) and not args.run_prefix:
        raise SystemExit("Smoke options require --run-prefix (e.g. smoke_) so thesis runs stay clean.")
    train(RunSpec(args.scenario, args.backbone, args.seed, args.strategy), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
