"""Shared retrieval configuration used by the UI and command-line tools."""

MODE_CONFIGS = {
    "cv": {
        "mode": "cv",
        "weight_hist": 0.6,
        "weight_sift": 0.4,
    },
    "cnn": {
        "mode": "cnn",
    },
}

DEFAULT_THRESHOLDS = {
    "cv": 0.60,
    "cnn": 0.815,
}

QUERY_LABELS = {
    "beach.jpg": "Beach",
    "dinosaur.jpg": "Dinosaur",
    "elephant.jpg": "Elephant",
    "flower.jpg": "Flower",
    "food.jpg": "Dish",
    "horse.jpg": "Horse",
    "mountain.jpg": "Mountain",
}
