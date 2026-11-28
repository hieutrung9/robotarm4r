"""
Main entry point for Topic 8 — Anthropomorphic 4R Camera Positioning Arm (`camera-arm-4r`).

Executes:
1. WP1 (Section V): Geometric & Standard DH Model, Forward Kinematics, Camera Orientation, 3D Model, and T1 FK Verification (25 configs).
2. WP2 (Section VI): Geometric/Analytical Jacobians, Central Finite-Difference Verification (31 configs),
   Analytical 3-DOF+Roll IK, Self-Implemented Numerical IK (DLS & Pseudoinverse), SVD Singularity Analysis (T3),
   and 26-Target IK Benchmark & Sensitivity Analysis (T2).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # Registers package resolver
from scripts.run_validation import main as run_validation_main
from scripts.generate_figures import main as generate_figures_main


def main():
    print("==========================================================================")
    print(" PROJECT: TOPIC 8 — ANTHROPOMORPHIC 4R CAMERA POSITIONING ARM (Rz-Ry-Ry-Rx)")
    print(" CURRENT MILESTONE: SECTION I -> SECTION VI (WP1 & WP2 COMPLETE VERIFICATION)")
    print("==========================================================================")
    run_validation_main()
    generate_figures_main()
    print("All WP1 & WP2 outputs have been saved to `results/data/`, `results/tables/`, `results/figures/`, and `results/logs/`.")


if __name__ == "__main__":
    main()
