"""
Core package for Topic 8 — Anthropomorphic 4R Camera Positioning Arm.
"""
import importlib.abc
import importlib.util
from pathlib import Path
import sys

_PKG_DIR = Path(__file__).resolve().parent

class _DirectFileFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        parts = fullname.split(".")
        if len(parts) == 2 and parts[0] in ("src", "config", "scripts", "tests"):
            cand = _PKG_DIR.parent / parts[0] / f"{parts[1]}.py"
            if cand.is_file():
                return importlib.util.spec_from_file_location(fullname, str(cand))
        return None

if not any(type(f).__name__ == "_DirectFileFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _DirectFileFinder())
