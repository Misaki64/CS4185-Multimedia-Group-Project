"""Application-facing adapter between the UI and retrieval modules."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path

import cv2

from contracts import FeatureIndex, SearchResponse
from dataset import get_label_by_filename, load_database
from evaluation import evaluate_results, evaluate_top1
from export import export_results
from feature_store import load_or_build_index
from feature_validation import validate_mode
from retrieval import search as run_retrieval


def _default_cache_directory() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "CS4185VisualRetrieval" / "cache"
    return Path.home() / ".cache" / "CS4185VisualRetrieval"


PROJECT_DIRECTORY = _default_cache_directory()

UI_MODE_TO_CORE = {
    "Traditional CV": "cv",
    "Deep Learning CNN": "cnn"
}

MODE_CONFIGS = {
    "cv": {
        "mode": "cv",
        "weight_hist": 0.6,
        "weight_sift": 0.4
    },
    "cnn": {
        "mode": "cnn"
    }
}

DEFAULT_THRESHOLDS = {
    "cv": 0.60,
    "cnn": 0.815
}

QUERY_LABELS = {
    "beach.jpg": "Beach",
    "dinosaur.jpg": "Dinosaur",
    "elephant.jpg": "Elephant",
    "flower.jpg": "Flower",
    "food.jpg": "Dish",
    "horse.jpg": "Horse",
    "mountain.jpg": "Mountain"
}


@dataclass(frozen=True)
class DatabaseView:
    directory: Path
    image_count: int
    mode: str
    cache_hit: bool


@dataclass(frozen=True)
class ResultView:
    image_id: str
    score: float
    path: Path
    label: str


@dataclass(frozen=True)
class SearchView:
    best_match: ResultView | None
    matches: tuple[ResultView, ...]
    threshold: float
    search_seconds: float
    precision: float | None
    recall: float | None
    top1_correct: bool | None


def core_mode(ui_mode: str) -> str:
    try:
        return UI_MODE_TO_CORE[ui_mode]
    except KeyError as exc:
        raise ValueError(f"Unsupported UI search mode: {ui_mode!r}") from exc


def config_for_mode(mode: str) -> dict[str, object]:
    mode = validate_mode(mode)
    return dict(MODE_CONFIGS[mode])


def default_threshold(mode: str) -> float:
    mode = validate_mode(mode)
    return DEFAULT_THRESHOLDS[mode]


def ensure_mode_dependencies(mode: str) -> None:
    """Fail before database loading when a mode's runtime is unavailable."""
    mode = validate_mode(mode)
    if mode != "cnn":
        return
    required = {
        "torch": "torch",
        "torchvision": "torchvision",
        "Pillow": "PIL"
    }
    missing = [package for package, module in required.items() if find_spec(module) is None]
    if missing:
        names = ", ".join(missing)
        raise ModuleNotFoundError(
            f"CNN mode requires the following missing dependencies: {names}.",
            name=missing[0]
        )


class RetrievalSession:
    """Own the mutable state for one UI retrieval session."""

    def __init__(self, cache_directory: str | Path = PROJECT_DIRECTORY) -> None:
        self.cache_directory = Path(cache_directory)
        self.database_directory: Path | None = None
        self.dataset: list[dict] = []
        self.records: dict[str, Path] = {}
        self.labels: dict[str, str] = {}
        self.indexes_by_mode: dict[str, FeatureIndex] = {}
        self.query_path: Path | None = None
        self.query_image = None
        self.last_response: SearchResponse | None = None
        self.last_search_view: SearchView | None = None
        self.last_mode: str | None = None
        self.last_threshold: float | None = None

    def select_database(self, directory: str | Path) -> Path:
        candidate = Path(directory).expanduser().resolve(strict=True)
        if not candidate.is_dir():
            raise NotADirectoryError(f"Database path is not a directory: {candidate}")

        if candidate != self.database_directory:
            self.database_directory = candidate
            self.dataset = []
            self.records = {}
            self.labels = {}
            self.indexes_by_mode = {}
            self.reset_results()
        return candidate

    def prepare_database(self, mode: str, *, rebuild: bool = False) -> DatabaseView:
        mode = validate_mode(mode)
        ensure_mode_dependencies(mode)
        if self.database_directory is None:
            raise ValueError("Please select a database directory first.")

        try:
            database = load_database(str(self.database_directory))
        except ValueError as exc:
            raise ValueError("Database JPG filenames must use numeric IDs, for example 45.jpg.") from exc

        if not database:
            raise ValueError("The selected directory contains no readable JPG images.")

        records = {item["filename"]: Path(item["path"]).resolve() for item in database}
        labels = {item["filename"]: item["label"] for item in database}
        cache_path = self.cache_directory / f"cache_{mode}.npy"
        index, cache_hit = load_or_build_index(
            database,
            config_for_mode(mode),
            cache_path,
            mode=mode,
            rebuild=rebuild
        )

        self.dataset = database
        self.records = records
        self.labels = labels

        self.indexes_by_mode = {mode: index}
        self.reset_results()
        return DatabaseView(
            directory=self.database_directory,
            image_count=len(database),
            mode=mode,
            cache_hit=cache_hit
        )

    def is_mode_prepared(self, mode: str) -> bool:
        return validate_mode(mode) in self.indexes_by_mode

    def select_query(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser().resolve(strict=True)
        if not candidate.is_file():
            raise FileNotFoundError(f"Query image is not a file: {candidate}")
        image = cv2.imread(str(candidate))
        if image is None:
            raise ValueError("The selected query image cannot be read.")

        self.query_path = candidate
        self.query_image = image
        self.reset_results()
        return candidate

    def search(self, mode: str, threshold: float) -> SearchView:
        mode = validate_mode(mode)
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Similarity threshold must be between 0.00 and 1.00.")
        if not self.dataset or not self.records:
            raise ValueError("Please update the database first.")
        if mode not in self.indexes_by_mode:
            raise ValueError(f"Please update the database for {mode.upper()} mode.")
        if self.query_image is None or self.query_path is None:
            raise ValueError("Please upload a query image first.")

        response = run_retrieval(
            query_image=self.query_image,
            index=self.indexes_by_mode[mode],
            config=config_for_mode(mode),
            threshold=threshold
        )
        matches = tuple(self._result_view(hit.image_id, hit.score) for hit in response.matches)
        best_match = (
            self._result_view(response.best_match.image_id, response.best_match.score)
            if response.best_match is not None
            else None
        )

        precision = None
        recall = None
        top1_correct = None
        query_label = self._query_label()
        if query_label is not None:
            relevant_ids = {
                image_id
                for image_id, label in self.labels.items()
                if label == query_label
            }
            if relevant_ids:
                metrics = evaluate_results(response.matches, relevant_ids)
                precision = metrics.precision
                recall = metrics.recall
                top1_correct = evaluate_top1(response.best_match, relevant_ids)

        view = SearchView(
            best_match=best_match,
            matches=matches,
            threshold=response.threshold,
            search_seconds=response.search_seconds,
            precision=precision,
            recall=recall,
            top1_correct=top1_correct
        )
        self.last_response = response
        self.last_search_view = view
        self.last_mode = mode
        self.last_threshold = threshold
        return view

    def export(self, parent_directory: str | Path) -> Path:
        if self.last_response is None or not self.last_response.matches:
            raise ValueError("There are no search results to export.")
        if self.query_path is None or self.last_mode is None or self.last_threshold is None:
            raise RuntimeError("Search state is incomplete; run the search again.")

        parent = Path(parent_directory).expanduser().resolve(strict=True)
        if not parent.is_dir():
            raise NotADirectoryError(f"Export parent is not a directory: {parent}")

        output = self._unique_output_directory(parent)
        export_results(
            hits=self.last_response.matches,
            records=self.records,
            output_dir=output
        )
        return output

    def reset_results(self) -> None:
        self.last_response = None
        self.last_search_view = None
        self.last_mode = None
        self.last_threshold = None

    def _result_view(self, image_id: str, score: float) -> ResultView:
        try:
            path = self.records[image_id]
        except KeyError as exc:
            raise KeyError(f"Database record is missing for result {image_id!r}.") from exc
        return ResultView(
            image_id=image_id,
            score=float(score),
            path=path,
            label=self.labels.get(image_id, "Unknown")
        )

    def _query_label(self) -> str | None:
        if self.query_path is None:
            return None
        known = QUERY_LABELS.get(self.query_path.name.lower())
        if known is not None:
            return known
        if self.query_path.stem.isdigit():
            label = get_label_by_filename(self.query_path.name)
            return None if label == "Unknown" else label
        return None

    def _unique_output_directory(self, parent: Path) -> Path:
        assert self.query_path is not None
        assert self.last_mode is not None
        assert self.last_threshold is not None

        base_name = f"{self.query_path.stem}_{self.last_mode}_t{self.last_threshold:.3f}"
        candidate = parent / base_name
        counter = 2
        while candidate.exists() or candidate.is_symlink():
            candidate = parent / f"{base_name}_{counter}"
            counter += 1
        return candidate
