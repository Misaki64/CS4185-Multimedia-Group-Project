from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SearchHit:


    image_id: str
    score: float


@dataclass(frozen=True)
class Metrics:


    retrieved_count: int
    relevant_count: int
    true_positive_count: int
    precision: float
    recall: float


@dataclass(frozen=True)
class ImageRecord:


    image_id: str
    path: str | Path


@dataclass(frozen=True)
class FeatureIndex:


    image_ids: Any
    vectors: Any
    feature_signature: str = ""
    dataset_signature: str = ""


@dataclass(frozen=True)
class SearchResponse:


    best_match: SearchHit | None
    matches: list[SearchHit]
    threshold: float
    search_seconds: float


@dataclass(frozen=True)
class ExportItem:


    rank: int
    image_id: str
    score: float
    source_path: Path
    exported_path: Path


@dataclass(frozen=True)
class BenchmarkQuery:


    query_id: str
    image: Any
    relevant_label: str


@dataclass(frozen=True)
class BenchmarkItem:


    query_id: str
    relevant_label: str
    response: SearchResponse
    metrics: Metrics
    top1_correct: bool


@dataclass(frozen=True)
class BenchmarkSummary:


    query_count: int
    top1_correct_count: int
    top1_accuracy: float
    mean_precision: float
    mean_recall: float
    mean_search_seconds: float


@dataclass(frozen=True)
class BenchmarkReport:


    items: tuple[BenchmarkItem, ...]
    summary: BenchmarkSummary
