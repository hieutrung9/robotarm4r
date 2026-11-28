"""
Script to generate all WP1 (Section V) and WP2 (Section VI) high-resolution (300 DPI) figures
and save them in `results/wp1/figures/` and `results/wp2/figures/`.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
from src.metrics import (
    run_wp1_fk_validation_suite,
    run_wp2_jacobian_and_ik_validation_suite,
)
from src.visualization import (
    plot_wp1_fk_verification_summary,
    plot_wp1_robot_model_and_frames,
    plot_wp1_six_viewpoints,
    plot_wp2_26targets_and_sensitivity,
    plot_wp2_ik_convergence_histories,
    plot_wp2_jacobian_fd_verification,
    plot_wp2_singularity_and_manipulability,
)


def main():
    wp1_fig_dir = ROOT / "results" / "wp1" / "figures"
    wp2_fig_dir = ROOT / "results" / "wp2" / "figures"
    wp1_fig_dir.mkdir(parents=True, exist_ok=True)
    wp2_fig_dir.mkdir(parents=True, exist_ok=True)

    # WP1 Figures
    suite1 = run_wp1_fk_validation_suite()
    f1 = plot_wp1_robot_model_and_frames(wp1_fig_dir / "wp1_fig1_robot_3d_model_frames.png")
    f2 = plot_wp1_six_viewpoints(wp1_fig_dir / "wp1_fig2_six_camera_viewpoints_3d.png")
    f3 = plot_wp1_fk_verification_summary(suite1["df_fk_tests"], wp1_fig_dir / "wp1_fig3_fk_verification_summary.png")

    # WP2 Figures
    suite2 = run_wp2_jacobian_and_ik_validation_suite()
    f4 = plot_wp2_jacobian_fd_verification(suite2["df_fd"], wp2_fig_dir / "wp2_fig1_jacobian_fd_verification.png")
    f5 = plot_wp2_singularity_and_manipulability(
        suite2["df_sing"], suite2["df_sweep"], wp2_fig_dir / "wp2_fig2_singularity_svd_profile.png"
    )
    f6 = plot_wp2_ik_convergence_histories(
        suite2["convergence_histories"], wp2_fig_dir / "wp2_fig3_ik_convergence_history.png"
    )
    f7 = plot_wp2_26targets_and_sensitivity(
        suite2["df_ik"], suite2["df_sens"], wp2_fig_dir / "wp2_fig4_initial_guess_sensitivity_and_24targets.png"
    )

    print("Generated WP1 & WP2 Figures (300 DPI):")
    for f in (f1, f2, f3, f4, f5, f6, f7):
        print(f"  - {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
