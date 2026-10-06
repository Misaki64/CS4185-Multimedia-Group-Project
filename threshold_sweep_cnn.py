from pathlib import Path
import cv2

from dataset import load_database
from feature_store import load_or_build_index
from contracts import BenchmarkQuery
from evaluation import run_benchmark


DB_DIR = "image.orig"
QUERY_DIR = "image.query"
CACHE_PATH = "cache_cnn.npy"

CONFIG = {"mode": "cnn"}

QUERY_LABELS = {
    "beach.jpg": "Beach",
    "dinosaur.jpg": "Dinosaur",
    "elephant.jpg": "Elephant",
    "flower.jpg": "Flower",
    "food.jpg": "Dish",
    "horse.jpg": "Horse",
    "mountain.jpg": "Mountain",
}

# Broad sweep: keeps the overall trend for the report.
COARSE_THRESHOLDS = [
    0.70, 0.75, 0.80, 0.82, 0.84, 0.86,
    0.88, 0.90, 0.92, 0.94, 0.96, 0.98,
]

# Fine sweep: focuses on the useful operating region found by the coarse sweep.
FINE_THRESHOLDS = [0.805, 0.810, 0.815, 0.820, 0.825, 0.830, 0.835]

# Course-project target for the basic precision/recall requirements.
MIN_PRECISION = 0.60
MIN_RECALL = 0.60


def harmonic_mean(precision, recall):
    """F1 computed from the benchmark's mean precision and mean recall."""
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def run_sweep(name, thresholds, queries, index, labels):
    print()
    print("=" * 104)
    print(name)
    print("=" * 104)
    print(
        f"{'Threshold':>10} {'Top1':>9} {'Precision':>12} "
        f"{'Recall':>12} {'F1':>10} {'Mean N':>10} {'Time(s)':>12}"
    )
    print("-" * 104)

    rows = []

    for threshold in thresholds:
        report = run_benchmark(queries, index, labels, CONFIG, threshold)
        s = report.summary
        mean_retrieved = (
            sum(item.metrics.retrieved_count for item in report.items)
            / len(report.items)
        )
        f1 = harmonic_mean(s.mean_precision, s.mean_recall)

        row = {
            "threshold": threshold,
            "report": report,
            "top1": s.top1_accuracy,
            "precision": s.mean_precision,
            "recall": s.mean_recall,
            "f1": f1,
            "mean_retrieved": mean_retrieved,
            "time": s.mean_search_seconds,
        }
        rows.append(row)

        print(
            f"{threshold:>10.3f} "
            f"{s.top1_accuracy * 100:>8.2f}% "
            f"{s.mean_precision * 100:>11.2f}% "
            f"{s.mean_recall * 100:>11.2f}% "
            f"{f1 * 100:>9.2f}% "
            f"{mean_retrieved:>10.1f} "
            f"{s.mean_search_seconds:>11.4f}"
        )

    return rows


def choose_best_threshold(rows):
    """
    Prefer thresholds satisfying BOTH mean precision >= 60% and mean recall >= 60%.
    Among them, choose the highest F1. If none satisfy both constraints, choose the
    highest-F1 row and label it as a fallback.
    """
    feasible = [
        row
        for row in rows
        if row["precision"] >= MIN_PRECISION and row["recall"] >= MIN_RECALL
    ]

    candidates = feasible if feasible else rows
    best = max(
        candidates,
        key=lambda row: (row["f1"], row["precision"], row["recall"]),
    )
    return best, bool(feasible)


def print_per_query_detail(row):
    threshold = row["threshold"]
    report = row["report"]

    print()
    print("=" * 104)
    print(f"PER-QUERY DETAIL AT SELECTED THRESHOLD = {threshold:.3f}")
    print("=" * 104)

    for item in report.items:
        m = item.metrics
        best = item.response.best_match
        best_text = f"{best.image_id} ({best.score:.4f})" if best else "None"
        print(
            f"{item.query_id:<16} "
            f"Top1={'YES' if item.top1_correct else 'NO':<3} "
            f"N={m.retrieved_count:<4} "
            f"TP={m.true_positive_count:<4} "
            f"P={m.precision * 100:>6.2f}% "
            f"R={m.recall * 100:>6.2f}% "
            f"Best={best_text}"
        )

    s = report.summary
    print("-" * 104)
    print(
        f"SUMMARY: Top1={s.top1_accuracy * 100:.2f}% | "
        f"Precision={s.mean_precision * 100:.2f}% | "
        f"Recall={s.mean_recall * 100:.2f}% | "
        f"F1={row['f1'] * 100:.2f}% | "
        f"Mean N={row['mean_retrieved']:.1f} | "
        f"Mean time={s.mean_search_seconds:.4f}s"
    )


def main():
    print("=" * 104)
    print("CNN THRESHOLD SWEEP")
    print("=" * 104)
    print("Model     : ResNet18 pretrained (ImageNet)")
    print(f"Cache     : {CACHE_PATH}")
    print(f"Config    : {CONFIG}")
    print(f"Target    : Precision >= {MIN_PRECISION * 100:.0f}% and Recall >= {MIN_RECALL * 100:.0f}%")

    database = load_database(DB_DIR)
    index, cache_hit = load_or_build_index(
        database, CONFIG, CACHE_PATH, mode="cnn"
    )
    labels = {item["filename"]: item["label"] for item in database}

    queries = []
    for filename, label in QUERY_LABELS.items():
        query_path = Path(QUERY_DIR) / filename
        image = cv2.imread(str(query_path))
        if image is None:
            raise FileNotFoundError(f"Cannot read query image: {query_path}")
        queries.append(BenchmarkQuery(filename, image, label))

    print(f"[Benchmark] database images: {len(database)}")
    print(f"[Benchmark] queries: {len(queries)}")
    print(f"[Benchmark] cache hit: {cache_hit}")

    run_sweep("COARSE SWEEP", COARSE_THRESHOLDS, queries, index, labels)
    fine_rows = run_sweep("FINE SWEEP AROUND 0.82", FINE_THRESHOLDS, queries, index, labels)

    best, meets_target = choose_best_threshold(fine_rows)

    print()
    print("=" * 104)
    print("AUTOMATIC THRESHOLD SELECTION")
    print("=" * 104)
    print(f"Selected threshold : {best['threshold']:.3f}")
    print(f"Top-1 accuracy     : {best['top1'] * 100:.2f}%")
    print(f"Mean precision     : {best['precision'] * 100:.2f}%")
    print(f"Mean recall        : {best['recall'] * 100:.2f}%")
    print(f"F1                 : {best['f1'] * 100:.2f}%")
    print(f"Mean retrieved N   : {best['mean_retrieved']:.1f}")
    print(f"Meets P/R target   : {'YES' if meets_target else 'NO'}")

    print_per_query_detail(best)

    print()
    print("=" * 104)
    print("DONE")
    print("=" * 104)


if __name__ == "__main__":
    main()
