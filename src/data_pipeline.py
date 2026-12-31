#!/usr/bin/env python3
"""tf.data pipelines: decode -> RGB -> bicubic resize -> (train only) online augmentation.

Pixels stay in [0, 255]; Keras EfficientNet normalises internally, so no statistic is
computed from validation, test, or holdout data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def build_augmentation(tf, config: dict[str, Any], seed: int):
    aug = config.get("augmentation", {})
    layers = []
    if aug.get("horizontal_flip", True):
        layers.append(tf.keras.layers.RandomFlip("horizontal", seed=seed))
    # RandomRotation factor is a fraction of a full turn: 15 deg = 15/360.
    layers.append(tf.keras.layers.RandomRotation(aug.get("rotation_degrees", 15) / 360.0, seed=seed + 1))
    # Symmetric zoom. NOTE: a tuple (0.1, 0.1) would mean a constant 10% zoom-out
    # (the v1 bug); (-z, +z) samples zoom-in and zoom-out. width_factor=None keeps aspect ratio.
    zoom = float(aug.get("zoom", 0.10))
    layers.append(tf.keras.layers.RandomZoom(height_factor=(-zoom, zoom), width_factor=None, seed=seed + 2))
    # Additive brightness shift of up to +/- factor x value_range.
    layers.append(
        tf.keras.layers.RandomBrightness(aug.get("brightness", 0.15), value_range=(0.0, 255.0), seed=seed + 3)
    )
    return tf.keras.Sequential(layers, name="train_augmentation")


def make_dataset(
    tf,
    rows: list[dict[str, str]],
    dataset_root: Path,
    labels: list[str],
    input_size: int,
    batch_size: int,
    seed: int,
    training: bool,
    augmentation=None,
):
    label_to_index = {label: index for index, label in enumerate(labels)}
    paths = [str(dataset_root / row["relative_path"]) for row in rows]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files missing; first: {missing[:3]}")
    targets = [label_to_index[row["label"]] for row in rows]

    def decode(path, target):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, [input_size, input_size], method="bicubic")
        image = tf.clip_by_value(image, 0.0, 255.0)
        return image, tf.one_hot(target, len(labels))

    ds = tf.data.Dataset.from_tensor_slices((paths, tf.constant(targets, dtype=tf.int32)))
    if training:
        ds = ds.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    if training and augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_datasets(tf, subsets, dataset_root: Path, run: dict[str, Any], batch_size: int | None = None):
    labels = list(run["class_order"])
    size = int(run["backbone_config"]["input_size"])
    bs = int(batch_size or run["batch_size"])
    seed = int(run["seed"])
    augmentation = build_augmentation(tf, run, seed)
    return {
        name: make_dataset(tf, rows, dataset_root, labels, size, bs, seed,
                           training=(name == "train"), augmentation=augmentation if name == "train" else None)
        for name, rows in subsets.items()
    }
