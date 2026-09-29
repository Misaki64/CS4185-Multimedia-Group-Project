import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from feature_validation import validate_mode, validate_cv_feature, validate_cnn_feature


def get_mode(config):
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary.")

    return validate_mode(config.get("mode"))


def extract_feature(image, config):

    mode = get_mode(config)

    if image is None:
        raise ValueError("Unable to read image.")

    if mode == "cv":
        from features_CV import extract_features

        feature = extract_features(image)
        validate_cv_feature(feature, "input_image")

    else:
        from features_CNN import extract_features

        feature = extract_features(image)
        validate_cnn_feature(feature, "input_image")

    return feature


def get_feature_signature(config):

    mode = get_mode(config)

    filename = {"cv": "features_CV.py", "cnn": "features_CNN.py"}[mode]

    source_path = Path(__file__).resolve().parent / filename
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()

    metadata = {
        "signature_version": 1,
        "mode": mode,
        "extractor_source": source_hash,
        "opencv_python": version("opencv-python"),
        "numpy": version("numpy"),
    }

    if mode == "cnn":
        metadata.update({
            "torch": version("torch"),
            "torchvision": version("torchvision"),
            "pillow": version("Pillow"),
        })

    encoded = json.dumps(metadata,sort_keys=True).encode("utf-8")

    return f"{mode}:" + hashlib.sha256(encoded).hexdigest()