import hashlib
import json
import os
import tempfile
import numpy as np
import pickle

from pathlib import Path
from contracts import FeatureIndex
from features import extract_feature, get_feature_signature
from feature_validation import validate_index, validate_mode

SCHEMA_VERSION = 2

def prepare_config(config, mode):
    validate_mode(mode)

    if config is not None and not isinstance(config, dict):
        raise TypeError("config must be a dictionary or None.")

    result = dict(config or {})

    if "mode" in result and result["mode"] != mode:
        raise ValueError("config['mode'] conflicts with mode.")

    result["mode"] = mode
    return result

def get_dataset_signature(dataset):
    manifest = []

    for item in dataset:
        path = Path(item["path"])
        stat = path.stat()

        content_hash = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                content_hash.update(block)

        manifest.append({
            "image_id": item["filename"],
            "size": stat.st_size,
            "sha256": content_hash.hexdigest()
        })

    manifest.sort(key=lambda item: item["image_id"])

    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def build_feature_index(dataset, config=None, *, mode):
    config = prepare_config(config, mode)
    image_ids = []
    vectors = []

    for position, item in enumerate(dataset, start=1):
        image_ids.append(item["filename"])
        vectors.append(extract_feature(item["img_data"], config))

        if position % 100 == 0 or position == len(dataset):
            print(f"[Build] {position}/{len(dataset)}")

    index = FeatureIndex(
        image_ids=image_ids,
        vectors=vectors,
        feature_signature=get_feature_signature(config),
        dataset_signature=get_dataset_signature(dataset)
    )

    return validate_index(index, mode)

def save_feature_index(index, cache_path, *, mode):
    validate_index(index, mode)

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "image_ids": index.image_ids,
        "vectors": index.vectors,
        "feature_signature": index.feature_signature,
        "dataset_signature": index.dataset_signature
    }

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_path.parent,
            suffix=".tmp",
            delete=False
        ) as stream:
            temp_path = Path(stream.name)
            np.save(stream, payload, allow_pickle=True)

        os.replace(temp_path, cache_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

def load_feature_index(cache_path, *, mode):
    validate_mode(mode)

    payload = np.load(cache_path, allow_pickle=True).item()

    if not isinstance(payload, dict):
        raise ValueError("Invalid cache payload.")

    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported cache schema; rebuild required.")

    if payload.get("mode") != mode:
        raise ValueError(f"Cache mode mismatch: expected {mode}, got {payload.get('mode')}.")

    index = FeatureIndex(
        image_ids=payload["image_ids"],
        vectors=payload["vectors"],
        feature_signature=payload["feature_signature"],
        dataset_signature=payload["dataset_signature"]
    )

    return validate_index(index, mode)


def is_cache_valid(index, dataset_signature, feature_signature):
    return (index.dataset_signature == dataset_signature and index.feature_signature == feature_signature)


def load_or_build_index( dataset, config, cache_path, *, mode, rebuild=False):
    cache_path = Path(cache_path)
    config = prepare_config(config, mode)

    if not rebuild and cache_path.exists():
        try:
            index = load_feature_index(cache_path, mode=mode)
        except (OSError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            print(f"[Cache] Cannot use cache: {exc}")
        else:
            if is_cache_valid(index, get_dataset_signature(dataset), get_feature_signature(config)):
                print("[Cache] HIT: database features were not recomputed.")
                return index, True

            print("[Cache] STALE: rebuilding.")

    print("[Cache] BUILD")
    index = build_feature_index(dataset, config, mode=mode)
    save_feature_index(index, cache_path, mode=mode)

    return index, False
