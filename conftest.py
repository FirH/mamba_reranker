"""Ensure the project root is importable so tests can ``import mamba_reranker``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
