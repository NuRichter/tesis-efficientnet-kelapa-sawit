#!/usr/bin/env python3
"""Download (once) and load the Keras ImageNet weights used by the FE runs.

Keras caches the files in ~/.keras/models and checks their hash on download.
Loading each backbone here proves the cached file is readable before any thesis run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import tensorflow as tf

BACKBONES = {"EfficientNetB0": 224, "EfficientNetB2": 260}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    print("TensorFlow", tf.__version__, "| Keras", tf.keras.__version__, flush=True)
    print("Devices:", [d.name for d in tf.config.list_physical_devices()], flush=True)
    cache = Path.home() / ".keras" / "models"
    report = {}
    for name, size in BACKBONES.items():
        model = getattr(tf.keras.applications, name)(include_top=False, weights="imagenet",
                                                     input_shape=(size, size, 3))
        path = cache / f"{name.lower()}_notop.h5"
        report[name] = {"file": str(path), "bytes": path.stat().st_size, "sha256": sha256(path),
                        "params": int(model.count_params())}
        print(f"{name}: ImageNet weights loaded ({report[name]['bytes']:,} bytes)", flush=True)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
