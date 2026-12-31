#!/usr/bin/env python3
"""Run the 54-model design in dependency order; completed runs are skipped (resumable).

Dry run (default) prints the plan and status. Add --execute to train.
Each training runs in a fresh subprocess so GPU/CPU memory is released between runs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from config import PROJECT_ROOT, all_run_specs, load_configs, resolve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run-prefix", default="")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--scenarios", nargs="+", choices=["S1", "S2", "S3"])
    parser.add_argument("--backbones", nargs="+", choices=["EfficientNetB0", "EfficientNetB2"])
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="Arguments passed to train.py, e.g. --extra --max-epochs 1 --steps-per-epoch 2")
    args = parser.parse_args()
    root = args.project_root.resolve()
    data_cfg, exp_cfg = load_configs(root)
    runs_dir = resolve(root, data_cfg["runs_dir"])

    specs = [s for s in all_run_specs(exp_cfg)
             if (not args.seeds or s.seed in args.seeds)
             and (not args.scenarios or s.scenario in args.scenarios)
             and (not args.backbones or s.backbone in args.backbones)]
    done = 0
    for index, spec in enumerate(specs, start=1):
        run_json = runs_dir / f"{args.run_prefix}{spec.run_id}" / "run.json"
        status = json.loads(run_json.read_text(encoding="utf-8")).get("status") if run_json.is_file() else "todo"
        print(f"[{index:02d}/{len(specs)}] {spec.run_id:22s} {status}", flush=True)
        if status == "completed":
            done += 1
            continue
        command = [sys.executable, str(root / "src/train.py"), "--scenario", spec.scenario,
                   "--backbone", spec.backbone, "--seed", str(spec.seed), "--strategy", spec.strategy,
                   "--project-root", str(root), "--run-prefix", args.run_prefix, *args.extra]
        if status not in ("todo", "completed"):
            command.append("--force")  # incomplete or failed run: redo from scratch
        if args.execute:
            subprocess.run(command, cwd=root, check=True)
            done += 1
        else:
            print("    +", subprocess.list2cmdline(command))
    print(f"{done}/{len(specs)} runs completed." + ("" if args.execute else " Dry run; add --execute to train."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
