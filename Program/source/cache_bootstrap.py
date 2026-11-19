"""Install bundled feature caches into a writable runtime location."""

from __future__ import annotations

from pathlib import Path
import shutil

from feature_validation import validate_mode
from project_paths import SEED_CACHE_DIRECTORY


def install_seed_cache(
    mode: str,
    cache_path: str | Path,
    *,
    rebuild: bool = False,
) -> Path:
    """Copy a bundled cache once and return the writable cache path."""
    mode = validate_mode(mode)
    destination = Path(cache_path)
    if rebuild or destination.exists():
        return destination

    seed_path = SEED_CACHE_DIRECTORY / f"cache_{mode}.npy"
    if seed_path.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_path, destination)

    return destination
