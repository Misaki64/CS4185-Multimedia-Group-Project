from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from dataset import load_database
from evaluation import evaluate_results
from export import export_results
from feature_store import load_or_build_index
from retrieval import search


DEFAULT_DATABASE = "image.orig"
DEFAULT_CACHE = "cache_cnn.npy"
DEFAULT_OUTPUT_ROOT = "retrieval_output"
DEFAULT_THRESHOLD = 0.815

CONFIG = {"mode": "cnn"}

# Ground-truth labels for the seven supplied query images.
# These labels follow dataset.py.
QUERY_LABELS = {
    "beach.jpg": "Beach",
    "dinosaur.jpg": "Dinosaur",
    "elephant.jpg": "Elephant",
    "flower.jpg": "Flower",
    "food.jpg": "Dish",
    "horse.jpg": "Horse",
    "mountain.jpg": "Mountain",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run CNN image retrieval, print retrieval metrics when a label is known, "
            "and export all images whose similarity is above the threshold."
        )
    )
    parser.add_argument(
        "query",
        help="Path to the query image, e.g. image.query/beach.jpg",
    )
    parser.add_argument(
        "--database",
        default=DEFAULT_DATABASE,
        help=f"Database directory (default: {DEFAULT_DATABASE})",
    )
    parser.add_argument(
        "--cache",
        default=DEFAULT_CACHE,
        help=f"CNN feature cache (default: {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Similarity threshold (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Parent directory for exported runs (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--label",
        default=None,
        help=(
            "Ground-truth class label for Precision/Recall evaluation. "
            "For the seven supplied query images this is inferred automatically."
        ),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of threshold-passing results to print (default: 10)",
    )
    return parser


def infer_label(query_path: Path, explicit_label: str | None) -> str | None:
    if explicit_label is not None:
        label = explicit_label.strip()
        if not label:
            raise ValueError("--label cannot be empty")
        return label

    return QUERY_LABELS.get(query_path.name.lower())


def make_unique_output_dir(
    output_root: Path,
    query_stem: str,
    threshold: float,
) -> Path:
    """Return a path that does not already exist.

    export_results() intentionally requires a new output folder, so repeated
    runs receive suffixes such as _2, _3, ... instead of overwriting results.
    """
    base_name = f"{query_stem}_t{threshold:.3f}"
    candidate = output_root / base_name

    if not candidate.exists() and not candidate.is_symlink():
        return candidate

    counter = 2
    while True:
        candidate = output_root / f"{base_name}_{counter}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        counter += 1


def print_header(
    query_path: Path,
    database_dir: Path,
    cache_path: Path,
    threshold: float,
    label: str | None,
) -> None:
    print("=" * 96)
    print("CNN IMAGE RETRIEVAL RUNNER")
    print("=" * 96)
    print("Model      : ResNet18 pretrained (ImageNet)")
    print(f"Query      : {query_path}")
    print(f"Database   : {database_dir}")
    print(f"Cache      : {cache_path}")
    print(f"Threshold  : {threshold:.3f}")
    print(f"Label      : {label if label is not None else 'N/A (metrics disabled)'}")
    print(f"Config     : {CONFIG}")
    print()


def print_matches(matches, limit: int) -> None:
    if not matches:
        print("No images passed the threshold.")
        return

    print(f"Top {min(limit, len(matches))} threshold-passing results:")
    print("-" * 48)
    print(f"{'Rank':>4}  {'Image':<18} {'Similarity':>12}")
    print("-" * 48)

    for rank, hit in enumerate(matches[:limit], start=1):
        print(f"{rank:>4}  {hit.image_id:<18} {hit.score:>12.6f}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    query_path = Path(args.query)
    database_dir = Path(args.database)
    cache_path = Path(args.cache)
    output_root = Path(args.output_root)

    if not query_path.is_file():
        parser.error(f"query image not found: {query_path}")

    if not database_dir.is_dir():
        parser.error(f"database directory not found: {database_dir}")

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")

    if args.top < 0:
        parser.error("--top must be >= 0")

    try:
        label = infer_label(query_path, args.label)
    except ValueError as exc:
        parser.error(str(exc))

    query_image = cv2.imread(str(query_path))
    if query_image is None:
        raise ValueError(f"Failed to read query image: {query_path}")

    print_header(
        query_path=query_path,
        database_dir=database_dir,
        cache_path=cache_path,
        threshold=args.threshold,
        label=label,
    )

    # 1. Load database and its cached CNN feature index.
    database = load_database(str(database_dir))
    index, cache_hit = load_or_build_index(
        database,
        CONFIG,
        str(cache_path),
        mode="cnn",
    )

    print(f"[Runner] database images: {len(database)}")
    print(f"[Runner] cache hit: {cache_hit}")
    print()

    # 2. Run retrieval. best_match is the global Top-1 result, while matches
    #    contains only results whose similarity is above the threshold.
    response = search(
        query_image=query_image,
        index=index,
        config=CONFIG,
        threshold=args.threshold,
    )

    print("=" * 96)
    print("RETRIEVAL RESULT")
    print("=" * 96)

    if response.best_match is None:
        print("Top-1 match : None")
    else:
        print(
            f"Top-1 match : {response.best_match.image_id} "
            f"(similarity={response.best_match.score:.6f})"
        )

    print(f"Retrieved   : {len(response.matches)} images above threshold")
    print(f"Search time : {response.search_seconds:.4f}s")
    print()

    if args.top > 0:
        print_matches(response.matches, args.top)
        print()

    # 3. Evaluate Precision / Recall when a ground-truth label is known.
    if label is not None:
        labels = {item["filename"]: item["label"] for item in database}
        relevant_ids = {
            image_id
            for image_id, database_label in labels.items()
            if database_label == label
        }

        if not relevant_ids:
            available_labels = sorted(set(labels.values()))
            raise ValueError(
                f"No database images have label {label!r}. "
                f"Available labels: {available_labels}"
            )

        metrics = evaluate_results(response.matches, relevant_ids)

        top1_correct = (
            response.best_match is not None
            and response.best_match.image_id in relevant_ids
        )

        print("=" * 96)
        print("EVALUATION")
        print("=" * 96)
        print(f"Ground truth label : {label}")
        print(f"Top-1 correct      : {'YES' if top1_correct else 'NO'}")
        print(f"Relevant images    : {metrics.relevant_count}")
        print(f"Retrieved images   : {metrics.retrieved_count}")
        print(f"True positives     : {metrics.true_positive_count}")
        print(f"Precision          : {metrics.precision * 100:.2f}%")
        print(f"Recall             : {metrics.recall * 100:.2f}%")
        print()
    else:
        print("=" * 96)
        print("EVALUATION")
        print("=" * 96)
        print(
            "Precision/Recall not calculated because no ground-truth label "
            "was provided."
        )
        print("Use --label <class> for an external query image.")
        print()

    # 4. Export all threshold-passing images and a results.json manifest.
    records = {
        item["filename"]: item["path"]
        for item in database
    }

    output_dir = make_unique_output_dir(
        output_root=output_root,
        query_stem=query_path.stem,
        threshold=args.threshold,
    )

    exported = export_results(
        hits=response.matches,
        records=records,
        output_dir=output_dir,
    )

    print("=" * 96)
    print("EXPORT")
    print("=" * 96)
    print(f"Exported images : {len(exported)}")
    print(f"Output folder   : {output_dir.resolve()}")
    print(f"Image folder    : {(output_dir / 'images').resolve()}")
    print(f"Manifest        : {(output_dir / 'results.json').resolve()}")
    print("=" * 96)
    print("DONE")
    print("=" * 96)


if __name__ == "__main__":
    main()
