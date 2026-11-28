import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import src  # noqa
"""
Master experiment runner across work packages. Currently executes WP1 experiments and figure generation.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_validation import main as run_wp1_validation
from scripts.generate_figures import main as run_wp1_figures


def main():
    print(">>> Running WP1 Validation & Experiments...")
    run_wp1_validation()
    print(">>> Generating WP1 3D Figures...")
    run_wp1_figures()
    print(">>> All WP1 tasks completed and verified.")


if __name__ == "__main__":
    main()
