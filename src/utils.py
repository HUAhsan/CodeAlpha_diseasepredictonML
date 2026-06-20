"""
utils.py
========
Shared utility functions: logging configuration, joblib persistence
helpers, and small reusable helpers used across the pipeline.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import joblib

from src.config import LOGS_DIR


def get_logger(name: str, log_filename: str = "pipeline.log") -> logging.Logger:
    """
    Create (or fetch) a configured logger that writes to both the console
    and a rotating log file under ``LOGS_DIR``.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        log_filename: File name (under LOGS_DIR) to write log records to.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured (avoid duplicate handlers on repeated calls)
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        file_handler = logging.FileHandler(LOGS_DIR / log_filename, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # If the filesystem is read-only or unavailable, fall back to
        # console-only logging rather than crashing the pipeline.
        pass

    logger.propagate = False
    return logger


def save_joblib(obj: Any, path: Path) -> None:
    """Persist any Python object to disk using joblib, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    """Load a joblib-serialized object from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such artifact: {path}")
    return joblib.load(path)


def save_json(obj: Dict, path: Path) -> None:
    """Persist a dictionary as a pretty-printed JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> Dict:
    """Load a dictionary from a JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if it doesn't already exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
