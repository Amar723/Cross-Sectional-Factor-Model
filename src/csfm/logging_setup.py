"""Project-wide logging configuration."""

from __future__ import annotations

import logging
import sys

from .config import get_settings


def setup_logging(level: str | None = None) -> None:
    """Idempotent logger setup. Call once at process entry."""
    cfg = get_settings().logging
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(cfg.format))
    root.addHandler(handler)
    root.setLevel(getattr(logging, (level or cfg.level).upper(), logging.INFO))
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
