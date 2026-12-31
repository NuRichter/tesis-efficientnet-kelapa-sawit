#!/usr/bin/env python3
"""Pipeline smoke test without ImageNet download: for each backbone x strategy build the model,
check trainable parameters against proposal Table 3.8, and run one gradient step on real images.

  python src/smoke_test.py                       # both backbones, all strategies, S3 seed 42
  python src/smoke_test.py --backbones EfficientNetB0
For the full chain (FE checkpoint -> PFT/FFT -> predictions) use:
  python src/run_matrix.py --execute --run-prefix smoke_ --seeds 42 --scenarios S3 \
      --backbones EfficientNetB0 --extra --max-epochs 1 --steps-per-epoch 2 --no-imagenet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import PROJECT_ROOT, STRATEGIES, RunSpec, load_configs, load_subsets, resolve, resolve_run
from data_pipeline import build_datasets
from models import build_model, compile_model, count_trainable, import_tensorflow


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--scenario", default="S3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbones", nargs="+", default=["EfficientNetB0", "EfficientNetB2"])
    args = parser.parse_args()
    tf = import_tensorflow()
    root = args.project_root.resolve()
    data_cfg, exp_cfg = load_configs(root)
    subsets = load_subsets(root, data_cfg, args.scenario, args.seed)
    dataset_root = resolve(root, data_cfg["dataset_root"])
    failures = []
    for backbone in args.backbones:
        for strategy in STRATEGIES:
            run = resolve_run(exp_cfg, RunSpec(args.scenario, backbone, args.seed, strategy))
            datasets = build_datasets(tf, {k: v[:8] for k, v in subsets.items()}, dataset_root, run, batch_size=4)
            model = compile_model(build_model(run, weights=None), run["strategy_config"]["learning_rate"])
            x, y = next(iter(datasets["train"]))
            result = model.train_on_batch(x, y, return_dict=True)
            probs = model.predict(next(iter(datasets["holdout"]))[0], verbose=0)
            trainable = count_trainable(model)
            ok = trainable == run["expected_trainable_params"] and probs.shape[1] == 2
            ok = ok and float(x.numpy().min()) >= 0 and float(x.numpy().max()) <= 255
            failures += [] if ok else [run["run_id"]]
            print(json.dumps({"run": run["run_id"], "trainable": trainable,
                              "expected": run["expected_trainable_params"], "batch": list(x.shape),
                              "pixel_range": [round(float(x.numpy().min()), 1), round(float(x.numpy().max()), 1)],
                              "loss": round(float(result["loss"]), 4), "ok": ok}))
    print({"python": sys.version.split()[0], "tensorflow": tf.__version__, "failures": failures})
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
