from __future__ import annotations

import argparse

from sparse_stability.config import preset_config
from sparse_stability.experiments import run_suite


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sparse Kaczmarz forward-stability experiments."
    )
    parser.add_argument(
        "--preset",
        choices=["smoke", "quick", "paper"],
        default="quick",
        help="Experiment size preset.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for raw results, figures, and tables.",
    )
    parser.add_argument(
        "--no-scalar",
        action="store_true",
        help="Skip the one-dimensional RSK counterexample figure.",
    )
    args = parser.parse_args()

    cfg = preset_config(args.preset)
    run_suite(cfg, output_dir=args.output_dir, include_scalar=not args.no_scalar)


if __name__ == "__main__":
    main()

