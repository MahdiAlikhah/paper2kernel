"""Make the flat top-level modules importable from the tests folder.

The app modules (agent, app, bench, ...) live at the repo root so
`python app.py` and `python bench.py` work with no install step.
Tests import them by name, so put the repo root on sys.path.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
