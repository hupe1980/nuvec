"""Shared paths for offline script tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "site/static/experiments"
