import numpy as np

from contracts import FeatureIndex


SUPPORTED_MODES = {"cv", "cnn"}


def validate_mode(mode):
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
        raise ValueError("mode must be 'cv' or 'cnn'.")
    return mode


def _validate_float_array(value, shape, name):
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name}: expected a NumPy array.")

    if value.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {value.shape}.")

    if not np.issubdtype(value.dtype, np.floating):
        raise ValueError(f"{name}: expected floating-point values.")

    if not np.isfinite(value).all():
        raise ValueError(f"{name}: contains NaN or infinity.")

    return value


def validate_cv_feature(feature, image_id):

    prefix = f"{image_id}: CV"

    if not isinstance(feature, dict):
        raise ValueError(f"{prefix}: expected a feature dictionary.")

    if "hist" not in feature or "sift" not in feature:
        raise ValueError(f"{prefix}: missing 'hist' or 'sift'.")

    hist = _validate_float_array(feature["hist"], (1024,), f"{prefix} histogram")

    if np.any(hist < 0):
        raise ValueError(f"{prefix}: histogram must be non-negative.")

    if not np.isclose(hist.sum(dtype=np.float64), 1.0, rtol=1e-4, atol=1e-6):
        raise ValueError(f"{prefix}: histogram must be L1-normalized.")

    sift = feature["sift"]

    if not isinstance(sift, dict):
        raise ValueError(f"{prefix}: SIFT must be a dictionary.")

    required = {"descriptors", "pts", "num_kp"}
    if not required.issubset(sift):
        raise ValueError(f"{prefix}: incomplete SIFT data.")

    count = sift["num_kp"]

    if (isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0):
        raise ValueError(f"{prefix}: invalid keypoint count.")

    if count == 0:
        if sift["descriptors"] is not None or sift["pts"] is not None:
            raise ValueError(f"{prefix}: zero keypoints require None descriptors and pts.")
        return

    _validate_float_array(sift["descriptors"], (count, 128), f"{prefix} SIFT descriptors")

    _validate_float_array(sift["pts"], (count, 1, 2), f"{prefix} SIFT points")

    if sift["descriptors"].dtype != np.float32:
        raise ValueError(f"{prefix}: SIFT descriptors must be float32.")


def validate_cnn_feature(feature, image_id):

    prefix = f"{image_id}: CNN"

    if not isinstance(feature, dict) or "dl_feature" not in feature:
        raise ValueError(f"{prefix}: missing 'dl_feature'.")

    vector = _validate_float_array(feature["dl_feature"], (512,), f"{prefix} embedding")

    norm = np.linalg.norm(vector.astype(np.float64))

    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"{prefix}: zero or near-zero feature vector.")


def validate_index(index, mode):

    validate_mode(mode)

    if not isinstance(index, FeatureIndex):
        raise TypeError("Expected a FeatureIndex.")

    ids = index.image_ids
    vectors = index.vectors

    if not isinstance(ids, list) or not isinstance(vectors, list):
        raise ValueError("Expected lists of image IDs and feature dictionaries.")

    if not ids or len(ids) != len(vectors):
        raise ValueError("Image IDs and features must have equal nonzero length.")

    if any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Image IDs must be non-empty strings.")

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs.")

    validator = validate_cv_feature if mode == "cv" else validate_cnn_feature

    for image_id, feature in zip(ids, vectors):
        validator(feature, image_id)

    return index