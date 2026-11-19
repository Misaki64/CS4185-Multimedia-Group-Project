from pathlib import Path
import cv2
from cache_bootstrap import install_seed_cache
from dataset import load_database
from feature_store import load_or_build_index
from contracts import BenchmarkQuery
from evaluation import run_benchmark
from project_config import DEFAULT_THRESHOLDS, MODE_CONFIGS, QUERY_LABELS
from project_paths import DEFAULT_CACHE_DIRECTORY, DEFAULT_DATABASE_DIRECTORY, DEFAULT_QUERY_DIRECTORY

DB_DIR = DEFAULT_DATABASE_DIRECTORY
QUERY_DIR = DEFAULT_QUERY_DIRECTORY
CACHE_PATH = DEFAULT_CACHE_DIRECTORY / "cache_cnn.npy"

CONFIG = dict(MODE_CONFIGS["cnn"])

# CNN similarity is (cosine + 1) / 2, so start with the same
# threshold used for the CV baseline, then sweep later.
THRESHOLD = DEFAULT_THRESHOLDS["cnn"]

print("=" * 88)
print("CNN BASELINE BENCHMARK")
print("=" * 88)
print("Model   : ResNet18 pretrained (ImageNet)")
print(f"Cache   : {CACHE_PATH}")
print(f"Config  : {CONFIG}")
print(f"Threshold: {THRESHOLD:.3f}")
print()
print("The bundled CNN cache is used when available; otherwise it is rebuilt.")
print()

database = load_database(DB_DIR)
install_seed_cache("cnn", CACHE_PATH)
index, cache_hit = load_or_build_index(
    database, CONFIG, CACHE_PATH, mode="cnn"
)

labels = {item["filename"]: item["label"] for item in database}

queries = []
for filename, label in QUERY_LABELS.items():
    image = cv2.imread(str(Path(QUERY_DIR) / filename))
    if image is None:
        raise FileNotFoundError(f"Cannot read query image: {filename}")
    queries.append(BenchmarkQuery(filename, image, label))

print(f"[Benchmark] database images: {len(database)}")
print(f"[Benchmark] cache hit: {cache_hit}")
print()
print("-" * 88)
print(
    f"{'Query':<16} {'Label':<12} {'Top-1':<8} "
    f"{'N':>5} {'TP':>5} {'Prec.':>9} {'Recall':>9}"
)
print("-" * 88)

report = run_benchmark(
    queries, index, labels, CONFIG, THRESHOLD
)

for item in report.items:
    m = item.metrics
    best = item.response.best_match
    best_text = (
        f"{best.image_id} score={best.score:.6f}"
        if best else "None"
    )
    print(
        f"{item.query_id:<16} "
        f"{item.relevant_label:<12} "
        f"{'CORRECT' if item.top1_correct else 'WRONG':<8} "
        f"{m.retrieved_count:>5} "
        f"{m.true_positive_count:>5} "
        f"{m.precision * 100:>8.2f}% "
        f"{m.recall * 100:>8.2f}%"
    )
    print(
        f"    Best: {best_text} "
        f"time={item.response.search_seconds:.4f}s"
    )

s = report.summary
print("-" * 88)
print(f"Queries             : {s.query_count}")
print(f"Top-1 correct       : {s.top1_correct_count}/{s.query_count}")
print(f"Top-1 accuracy      : {s.top1_accuracy * 100:.2f}%")
print(f"Mean precision      : {s.mean_precision * 100:.2f}%")
print(f"Mean recall         : {s.mean_recall * 100:.2f}%")
print(f"Mean search time    : {s.mean_search_seconds:.4f}s")
print("=" * 88)
