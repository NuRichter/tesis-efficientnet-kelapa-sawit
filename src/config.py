#!/usr/bin/env python3
"""Configuration, run identity, and manifest/split loading for the v2 study design."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ("FE", "PFT", "FFT")
SUBSETS = ("train", "validation", "test", "holdout")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


@dataclass(frozen=True)
class RunSpec:
    scenario: str
    backbone: str
    seed: int
    strategy: str

    @property
    def run_id(self) -> str:
        short = {"EfficientNetB0": "B0", "EfficientNetB2": "B2"}.get(self.backbone, self.backbone)
        return f"{self.scenario}_{short}_s{self.seed}_{self.strategy}"

    @property
    def fe_parent(self) -> "RunSpec | None":
        if self.strategy == "FE":
            return None
        return RunSpec(self.scenario, self.backbone, self.seed, "FE")


def load_configs(project_root: Path = PROJECT_ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    data_cfg = load_yaml(project_root / "configs/data.yaml")
    exp_cfg = load_yaml(project_root / "configs/experiments.yaml")
    return data_cfg, exp_cfg


def resolve_run(exp_cfg: dict[str, Any], spec: RunSpec) -> dict[str, Any]:
    """Merge defaults, backbone and strategy settings into one flat run configuration."""
    if spec.scenario not in exp_cfg["scenarios"]:
        raise ValueError(f"Unknown scenario {spec.scenario!r}")
    if spec.seed not in exp_cfg["seeds"]:
        raise ValueError(f"Seed {spec.seed} is not in the design {exp_cfg['seeds']}")
    if spec.backbone not in exp_cfg["backbones"]:
        raise ValueError(f"Unknown backbone {spec.backbone!r}")
    if spec.strategy not in exp_cfg["strategies"]:
        raise ValueError(f"Unknown strategy {spec.strategy!r}")
    run = dict(exp_cfg["defaults"])
    run.update(
        run_id=spec.run_id,
        scenario=spec.scenario,
        backbone=spec.backbone,
        seed=spec.seed,
        strategy=spec.strategy,
        config_code=exp_cfg["config_codes"][spec.scenario][spec.backbone][spec.strategy],
        backbone_config=dict(exp_cfg["backbones"][spec.backbone]),
        strategy_config=dict(exp_cfg["strategies"][spec.strategy]),
        expected_trainable_params=exp_cfg.get("expected_trainable_params", {})
        .get(spec.backbone, {})
        .get(spec.strategy),
    )
    return run


def all_run_specs(exp_cfg: dict[str, Any]) -> list[RunSpec]:
    """Every run in dependency order: FE before PFT/FFT inside each (seed, scenario, backbone)."""
    specs = []
    for seed in exp_cfg["seeds"]:
        for scenario in exp_cfg["scenarios"]:
            for backbone in exp_cfg["backbones"]:
                for strategy in STRATEGIES:
                    specs.append(RunSpec(scenario, backbone, int(seed), strategy))
    return specs


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def split_path(project_root: Path, data_cfg: dict[str, Any], scenario: str, seed: int) -> Path:
    return resolve(project_root, data_cfg["splits_dir"]) / f"seed{seed}_{scenario}.csv"


def load_subsets(
    project_root: Path, data_cfg: dict[str, Any], scenario: str, seed: int
) -> dict[str, list[dict[str, str]]]:
    """Return manifest rows for train/validation/test (scenario split) and the fixed holdout H."""
    manifest = read_csv(resolve(project_root, data_cfg["study_manifest"]))
    by_id = {row["image_id"]: row for row in manifest}
    split_rows = read_csv(split_path(project_root, data_cfg, scenario, seed))
    subsets: dict[str, list[dict[str, str]]] = {name: [] for name in SUBSETS}
    for item in split_rows:
        if item["split"] in ("train", "validation", "test"):
            row = by_id[item["image_id"]]
            if row["role"] != "development":
                raise ValueError(f"{item['image_id']} is holdout but appears in a development split")
            subsets[item["split"]].append(row)
    subsets["holdout"] = [row for row in manifest if row["role"] == "holdout"]
    for name in SUBSETS:
        subsets[name].sort(key=lambda r: r["image_id"])
    validate_subsets(subsets, scenario, list(data_cfg["labels"]))
    return subsets


def validate_subsets(subsets: dict[str, list[dict[str, str]]], scenario: str, labels: list[str]) -> None:
    ids = [set(r["image_id"] for r in rows) for rows in subsets.values()]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if ids[i] & ids[j]:
                raise ValueError("An image appears in more than one subset")
    for name, rows in subsets.items():
        if {r["label"] for r in rows} != set(labels):
            raise ValueError(f"Subset {name} must contain both classes")
    # Holdout must be isolated from every development subset at photo and component level.
    hold_photos = {r["photo_id"] for r in subsets["holdout"]}
    hold_comps = {r["component_id"] for r in subsets["holdout"]}
    for name in ("train", "validation", "test"):
        if hold_photos & {r["photo_id"] for r in subsets[name]}:
            raise ValueError(f"Holdout photo leaked into {name}")
        if hold_comps & {r["component_id"] for r in subsets[name]}:
            raise ValueError(f"Holdout component leaked into {name}")
    if scenario in ("S2", "S3"):
        train_photos = {r["photo_id"] for r in subsets["train"]}
        for name in ("validation", "test"):
            if train_photos & {r["photo_id"] for r in subsets[name]}:
                raise ValueError(f"{scenario}: photo leakage between train and {name}")
    if scenario == "S3":
        train_comps = {r["component_id"] for r in subsets["train"]}
        for name in ("validation", "test"):
            if train_comps & {r["component_id"] for r in subsets[name]}:
                raise ValueError(f"S3: component leakage between train and {name}")
