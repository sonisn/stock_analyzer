"""Where the chart images are cached (data/chart_img.py)."""

from __future__ import annotations

from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent.parent / ".cache"
