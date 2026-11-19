import hashlib
import json

import cv2
import numpy as np

from feature_validation import validate_mode, validate_cv_feature, validate_cnn_feature


# Increment the relevant value whenever the extractor changes in a way that
# changes stored features. Explicit versions also work in a PyInstaller build,
# where the original .py files do not necessarily exist on disk.
FEATURE_IMPLEMENTATION_VERSIONS = {
    "cv": "hsv-16x16x4-sift-v1",
    "cnn": "resnet18-imagenet1k-v1",
}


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

    metadata = {
        "signature_version": 2,
        "mode": mode,
        "extractor_version": FEATURE_IMPLEMENTATION_VERSIONS[mode],
        "opencv_python": cv2.__version__,
        "numpy": np.__version__
    }

    if mode == "cnn":
        import PIL
        import torch
        import torchvision

        metadata.update({
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__
        })

    encoded = json.dumps(metadata, sort_keys=True).encode("utf-8")

    return f"{mode}:" + hashlib.sha256(encoded).hexdigest()
