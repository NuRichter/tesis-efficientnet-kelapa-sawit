#!/usr/bin/env python3
"""EfficientNet-B0/B2 + GAP -> Dropout(0.3) -> Dense(2, softmax) with FE / PFT / FFT trainability."""
from __future__ import annotations

import math
from typing import Any


def import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "TensorFlow is required (Python <= 3.13). See README section 'Environment'."
        ) from exc
    return tf


def set_trainability(tf, backbone, strategy: str, from_layer: str | None) -> None:
    """FE: backbone frozen. PFT: from `from_layer` to the top. FFT: whole backbone.

    Batch normalisation is frozen in every strategy (Keras 3 then runs BN in inference mode).
    """
    if strategy == "FE":
        backbone.trainable = False
        return
    backbone.trainable = True
    names = [layer.name for layer in backbone.layers]
    if strategy == "PFT":
        if from_layer not in names:
            raise ValueError(f"Layer {from_layer!r} not found in {backbone.name}")
        start = names.index(from_layer)
    elif strategy == "FFT":
        start = 0
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")
    for index, layer in enumerate(backbone.layers):
        is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
        layer.trainable = index >= start and not is_bn


def build_model(run: dict[str, Any], weights: str | None = "imagenet"):
    tf = import_tensorflow()
    size = int(run["backbone_config"]["input_size"])
    factories = {
        "EfficientNetB0": tf.keras.applications.EfficientNetB0,
        "EfficientNetB2": tf.keras.applications.EfficientNetB2,
    }
    backbone = factories[run["backbone"]](include_top=False, weights=weights, input_shape=(size, size, 3))
    set_trainability(tf, backbone, run["strategy"], run["backbone_config"].get("pft_from_layer"))
    inputs = tf.keras.Input(shape=(size, size, 3), name="image_0_255")
    # training=False: BN statistics and EfficientNet's stochastic-depth dropout stay in
    # inference mode for every strategy, so strategies differ only in which weights update.
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(float(run["dropout_rate"]), seed=int(run["seed"]), name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="predictions")(x)
    # Same model name for FE/PFT/FFT so FE weights load into PFT/FFT by layer path.
    return tf.keras.Model(inputs, outputs, name=f"{run['backbone']}_classifier")


def count_trainable(model) -> int:
    return int(sum(math.prod(int(d) for d in w.shape) for w in model.trainable_weights))


def compile_model(model, learning_rate: float):
    tf = import_tensorflow()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.Recall(class_id=1, name="recall_diseased"),
            # threshold=None: arg-max of each softmax row -> epoch-level macro-F1
            tf.keras.metrics.F1Score(average="macro", threshold=None, name="macro_f1"),
        ],
    )
    return model
