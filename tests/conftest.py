"""Test path setup: import both the CLI package and the Kaggle worker modules."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for entry in (ROOT, ROOT / "kaggle_worker"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
