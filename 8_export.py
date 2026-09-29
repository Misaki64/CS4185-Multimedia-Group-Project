from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real
from pathlib import Path
import json
import re
import shutil

from contracts import ExportItem, ImageRecord, SearchHit


def _image_id(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty or whitespace-only")
    return value


def _score(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, not a boolean or string")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the range representable by float") from exc
    if not isfinite(result):
        raise ValueError(f"{name} cannot be NaN or infinity")
    return result


def _path(value: object, name: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be str or pathlib.Path")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} cannot be empty or whitespace-only")
    if "\x00" in str(value):
        raise ValueError(f"{name} cannot contain a null character")
    return Path(value)


def _new_output_path(value: str | Path) -> Path:
    output = _path(value, "output_dir")

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output path already exists; use a new folder name: {output}")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"output path already exists: {output}")
    return output


def _prepare_items(
    hits: Iterable[SearchHit],
    records: Mapping[str, ImageRecord | str | Path],
    output: Path,
) -> list[ExportItem]:

    if not isinstance(records, Mapping):
        raise TypeError("records must map image IDs to ImageRecord objects or source image paths")
    if isinstance(hits, (str, bytes, bytearray)):
        raise TypeError("hits must be a SearchHit sequence, not a string")
    try:
        iterator = iter(hits)
    except TypeError as exc:
        raise TypeError("hits must be an iterable SearchHit sequence") from exc

    result: list[ExportItem] = []
    seen: set[str] = set()
    for rank, hit in enumerate(iterator, start=1):
        if not isinstance(hit, SearchHit):
            raise TypeError(f"hits[{rank - 1}] must be a SearchHit object")
        image_id = _image_id(hit.image_id, f"hits[{rank - 1}].image_id")
        score = _score(hit.score, f"score[{image_id!r}]")
        if image_id in seen:
            raise ValueError(f"search results contain a duplicate image ID: {image_id!r}")
        seen.add(image_id)
        if image_id not in records:
            raise KeyError(f"records does not contain image ID: {image_id!r}")

        record = records[image_id]
        if isinstance(record, ImageRecord):
            record_id = _image_id(record.image_id, f"records[{image_id!r}].image_id")
            if record_id != image_id:
                raise ValueError(f"mapping key {image_id!r} does not match ImageRecord.image_id")
            value = record.path
        else:
            value = record
        source = _path(value, f"source image path for records[{image_id!r}]").resolve(strict=True)
        if source.is_dir():
            raise IsADirectoryError(f"image path points to a directory, not a file: {source}")
        if not source.is_file():
            raise ValueError(f"source image path must point to a regular file: {source}")


        suffix = source.suffix
        if suffix and re.fullmatch(r"\.[A-Za-z0-9]{1,16}", suffix) is None:
            raise ValueError(f"file extension does not meet the current cross-platform naming convention: {suffix!r}")
        exported = output / "images" / f"{rank:04d}{suffix}"
        result.append(ExportItem(rank, image_id, score, source, exported))
    return result


def _write_manifest(items: list[ExportItem], output: Path) -> None:
    manifest = {
        "schema_version": 1,
        "exported_count": len(items),
        "items": [
            {
                "rank": item.rank,
                "image_id": item.image_id,
                "score": item.score,
                "source_path": str(item.source_path),

                "exported_path": item.exported_path.relative_to(output).as_posix(),
            }
            for item in items
        ],
    }
    with (output / "results.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def export_results(
    hits: Iterable[SearchHit],
    records: Mapping[str, ImageRecord | str | Path],
    output_dir: str | Path,
) -> list[ExportItem]:


    output = _new_output_path(output_dir)
    items = _prepare_items(hits, records, output)

    output.parent.mkdir(parents=True, exist_ok=True)

    output.mkdir(exist_ok=False)
    try:
        (output / "images").mkdir()
        for item in items:
            shutil.copy2(item.source_path, item.exported_path)
        _write_manifest(items, output)
    except BaseException as exc:
        try:
            shutil.rmtree(output)
        except OSError as cleanup_error:
            exc.add_note(
                f"export failed and the output directory {output} could not be cleaned up: {cleanup_error}. "
                "Check the residual directory and do not treat it as a successful export."
            )
        raise
    return items
