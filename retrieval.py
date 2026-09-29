from collections.abc import Iterable
from math import isfinite
from numbers import Real
from time import perf_counter

import feature_store
import similarity
from contracts import FeatureIndex, SearchHit, SearchResponse


def _as_finite_float(value: object, name: str) -> float:

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, not a boolean or string")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the range representable by float") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite numeric value, not NaN or infinity")
    return result


def _validate_index(index: FeatureIndex) -> tuple[list[str], object]:
    if not isinstance(index, FeatureIndex):
        raise TypeError("index must be a FeatureIndex object")
    if isinstance(index.image_ids, (str, bytes, bytearray)):
        raise TypeError("index.image_ids must be an image ID sequence, not a single string")
    try:
        image_ids = list(index.image_ids)
    except TypeError as exc:
        raise TypeError("index.image_ids must be an iterable image ID sequence") from exc


    try:
        vector_count = len(index.vectors)
    except TypeError:
        vector_count = None
    if vector_count is not None and vector_count != len(image_ids):
        raise ValueError(
            "index.image_ids count does not match the number of index.vectors rows: "
            f"{len(image_ids)} != {vector_count}"
        )
    return image_ids, index.vectors


def rank_results(
    image_ids: Iterable[str],
    scores: Iterable[float],
) -> list[SearchHit]:

    if isinstance(image_ids, (str, bytes, bytearray)):
        raise TypeError("image_ids must be an ID sequence, not a single string")
    if isinstance(scores, (str, bytes, bytearray)):
        raise TypeError("scores must be a numeric sequence, not a single string")

    ids = list(image_ids)
    values = list(scores)
    if len(ids) != len(values):
        raise ValueError(
            f"image ID count does not match score count: {len(ids)} != {len(values)}"
        )

    seen_ids: set[str] = set()
    hits: list[SearchHit] = []
    for position, (image_id, raw_score) in enumerate(zip(ids, values)):
        if not isinstance(image_id, str):
            raise TypeError(f"image_ids[{position}] must be a string")
        if not image_id.strip():
            raise ValueError(f"image_ids[{position}] cannot be empty or whitespace-only")
        if image_id in seen_ids:
            raise ValueError(f"duplicate image ID found: {image_id!r}")
        seen_ids.add(image_id)
        score = _as_finite_float(raw_score, f"scores[{position}]")
        hits.append(SearchHit(image_id=image_id, score=score))
    return sorted(hits, key=lambda hit: (-hit.score, hit.image_id))


def filter_results(
    ranked_hits: Iterable[SearchHit],
    threshold: float,
) -> list[SearchHit]:

    cutoff = _as_finite_float(threshold, "threshold")
    matches: list[SearchHit] = []
    for hit in ranked_hits:
        if not isinstance(hit, SearchHit):
            raise TypeError("every item in ranked_hits must be a SearchHit")
        score = _as_finite_float(hit.score, f"score[{hit.image_id!r}]")
        if score > cutoff:
            matches.append(hit)
    return matches


def search(
    query_image,
    index: FeatureIndex,
    config,
    threshold: float,
) -> SearchResponse:


    cutoff = _as_finite_float(threshold, "threshold")
    image_ids, database_vectors = _validate_index(index)

    start = perf_counter()
    query_vector = feature_store.extract_feature(query_image, config)
    scores = similarity.score_database(query_vector, database_vectors, config)
    ranked_hits = rank_results(image_ids, scores)
    matches = filter_results(ranked_hits, cutoff)
    elapsed = perf_counter() - start

    best_match = ranked_hits[0] if ranked_hits else None
    return SearchResponse(
        best_match=best_match,
        matches=matches,
        threshold=cutoff,
        search_seconds=elapsed,
    )
