"""Allow pytest to import each project folder and the shared evaluation helpers."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in [HERE / "_shared", *sorted(p for p in HERE.iterdir() if p.is_dir() and p.name[:2].isdigit())]:
    sys.path.insert(0, str(path))
