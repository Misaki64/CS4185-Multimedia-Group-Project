"""Canonical runtime paths for source, demo data, and bundled assets."""

from __future__ import annotations

import os
from pathlib import Path
import sys


SOURCE_DIRECTORY = Path(__file__).resolve().parent
PROGRAM_DIRECTORY = SOURCE_DIRECTORY.parent


def _bundle_directory() -> Path | None:
    """Return PyInstaller's extraction directory when running as an executable."""
    value = getattr(sys, "_MEIPASS", None)
    return Path(value) if value else None


def resource_path(*parts: str) -> Path:
    """Resolve a file stored beside source code or bundled by PyInstaller."""
    base = _bundle_directory() or SOURCE_DIRECTORY
    return base.joinpath(*parts)


def demo_path(*parts: str) -> Path:
    """Resolve demo data, which is a sibling of ``source`` during development."""
    bundle = _bundle_directory()
    base = bundle / "Demo" if bundle else PROGRAM_DIRECTORY / "Demo"
    return base.joinpath(*parts)


def default_cache_directory() -> Path:
    """Return a writable per-user cache directory on packaged and source runs."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "CS4185VisualRetrieval" / "cache"
    return Path.home() / ".cache" / "CS4185VisualRetrieval"


DEFAULT_DATABASE_DIRECTORY = demo_path("image.orig")
DEFAULT_QUERY_DIRECTORY = demo_path("image.query")
MODEL_WEIGHTS_PATH = resource_path("assets", "models", "resnet18-f37072fd.pth")
SEED_CACHE_DIRECTORY = resource_path("assets", "cache")
DEFAULT_CACHE_DIRECTORY = default_cache_directory()
