from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real

from contracts import (
    BenchmarkItem,
    BenchmarkQuery,
    BenchmarkReport,
    BenchmarkSummary,
    FeatureIndex,
    Metrics,
    SearchHit,
)
from retrieval import search


def _validate_image_id(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty or whitespace-only")
    return value


def _validate_label(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty or whitespace-only")
    return value


def _collect_relevant_ids(relevant_ids: Iterable[str]) -> set[str]:
    if isinstance(relevant_ids, (str, bytes, bytearray)):
        raise TypeError("relevant_ids must be an ID collection or sequence, not a single string")
    try:
        iterator = iter(relevant_ids)
    except TypeError as exc:
        raise TypeError(
            "relevant_ids must be an iterable collection of IDs; "
            "do not call the evaluation function without ground-truth labels; None is not a substitute"
        ) from exc
    result: set[str] = set()
    for position, image_id in enumerate(iterator):
        result.add(_validate_image_id(image_id, f"relevant_ids[{position}]"))
    return result


def _collect_retrieved_ids(hits: Iterable[SearchHit]) -> set[str]:
    if isinstance(hits, (str, bytes, bytearray)):
        raise TypeError("hits must be a SearchHit sequence, not a string")
    try:
        iterator = iter(hits)
    except TypeError as exc:
        raise TypeError("hits must be an iterable SearchHit sequence") from exc
    result: set[str] = set()
    for position, hit in enumerate(iterator):
        if not isinstance(hit, SearchHit):
            raise TypeError(f"hits[{position}] must be a SearchHit object")
        image_id = _validate_image_id(hit.image_id, f"hits[{position}].image_id")
        if image_id in result:
            raise ValueError(f"search results contain a duplicate image ID: {image_id!r}")
        result.add(image_id)
    return result


def evaluate_results(
    hits: Iterable[SearchHit],
    relevant_ids: Iterable[str],
) -> Metrics:

    relevant = _collect_relevant_ids(relevant_ids)
    retrieved = _collect_retrieved_ids(hits)
    retrieved_count = len(retrieved)
    relevant_count = len(relevant)
    true_positive_count = len(retrieved & relevant)
    precision = true_positive_count / retrieved_count if retrieved_count else 0.0
    recall = true_positive_count / relevant_count if relevant_count else 0.0
    return Metrics(
        retrieved_count=retrieved_count,
        relevant_count=relevant_count,
        true_positive_count=true_positive_count,
        precision=precision,
        recall=recall,
    )


def evaluate_top1(
    best_match: SearchHit | None,
    relevant_ids: Iterable[str],
) -> bool:

    relevant = _collect_relevant_ids(relevant_ids)
    if best_match is None:
        return False
    if not isinstance(best_match, SearchHit):
        raise TypeError("best_match must be a SearchHit object or None")
    image_id = _validate_image_id(best_match.image_id, "best_match.image_id")
    return image_id in relevant


def _database_ids(index: FeatureIndex) -> list[str]:
    if not isinstance(index, FeatureIndex):
        raise TypeError("index must be a FeatureIndex object")
    if isinstance(index.image_ids, (str, bytes, bytearray)):
        raise TypeError("index.image_ids must be an image ID sequence")
    try:
        ids = list(index.image_ids)
    except TypeError as exc:
        raise TypeError("index.image_ids must be iterable") from exc
    seen: set[str] = set()
    for position, image_id in enumerate(ids):
        image_id = _validate_image_id(image_id, f"index.image_ids[{position}]")
        if image_id in seen:
            raise ValueError(f"index.image_ids contains a duplicate ID: {image_id!r}")
        seen.add(image_id)
    return ids


def _validate_labels(labels: Mapping[str, str], database_ids: list[str]) -> dict[str, str]:
    if not isinstance(labels, Mapping):
        raise TypeError("labels must be a mapping from image_id to class label")
    normalized: dict[str, str] = {}
    for image_id in database_ids:
        if image_id not in labels:
            raise KeyError(f"labels is missing database image ID: {image_id!r}")
        normalized[image_id] = _validate_label(labels[image_id], f"labels[{image_id!r}]")
    return normalized


def run_benchmark(
    queries: Iterable[BenchmarkQuery],
    index: FeatureIndex,
    labels: Mapping[str, str],
    config,
    threshold: float,
) -> BenchmarkReport:


    if isinstance(queries, (str, bytes, bytearray)):
        raise TypeError("queries must be a BenchmarkQuery sequence, not a string")
    try:
        query_list = list(queries)
    except TypeError as exc:
        raise TypeError("queries must be an iterable BenchmarkQuery sequence") from exc

    database_ids = _database_ids(index)
    db_labels = _validate_labels(labels, database_ids)

    prepared: list[tuple[BenchmarkQuery, str, str, set[str]]] = []
    seen_query_ids: set[str] = set()
    for position, query in enumerate(query_list):
        if not isinstance(query, BenchmarkQuery):
            raise TypeError(f"queries[{position}] must be a BenchmarkQuery object")
        query_id = _validate_image_id(query.query_id, f"queries[{position}].query_id")
        if query_id in seen_query_ids:
            raise ValueError(f"duplicate query_id found: {query_id!r}")
        seen_query_ids.add(query_id)
        label = _validate_label(query.relevant_label, f"queries[{position}].relevant_label")
        relevant_ids = {
            image_id for image_id in database_ids if db_labels[image_id] == label
        }
        if not relevant_ids:
            raise ValueError(
                f"query {query_id!r} has label {label!r}, but the database index contains no relevant images"
            )
        prepared.append((query, query_id, label, relevant_ids))

    items: list[BenchmarkItem] = []
    for query, query_id, label, relevant_ids in prepared:
        response = search(query.image, index, config, threshold)
        value = response.search_seconds
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
            raise ValueError("search_seconds must be a finite real number")
        if float(value) < 0:
            raise ValueError("search_seconds cannot be negative")
        metrics = evaluate_results(response.matches, relevant_ids)
        top1_correct = evaluate_top1(response.best_match, relevant_ids)
        items.append(
            BenchmarkItem(
                query_id=query_id,
                relevant_label=label,
                response=response,
                metrics=metrics,
                top1_correct=top1_correct,
            )
        )

    count = len(items)
    correct = sum(item.top1_correct for item in items)
    if count:
        mean_precision = sum(item.metrics.precision for item in items) / count
        mean_recall = sum(item.metrics.recall for item in items) / count
        mean_seconds = sum(item.response.search_seconds for item in items) / count
        top1_accuracy = correct / count
    else:
        mean_precision = 0.0
        mean_recall = 0.0
        mean_seconds = 0.0
        top1_accuracy = 0.0

    summary = BenchmarkSummary(
        query_count=count,
        top1_correct_count=correct,
        top1_accuracy=top1_accuracy,
        mean_precision=mean_precision,
        mean_recall=mean_recall,
        mean_search_seconds=mean_seconds,
    )
    return BenchmarkReport(items=tuple(items), summary=summary)
