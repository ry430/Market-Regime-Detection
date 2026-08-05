"""
conftest.py

Makes the project root importable as top-level packages (data, models,
labeling, evaluation) when running `pytest` from anywhere in the project,
without requiring `pip install -e .`. See README "Running the project".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
