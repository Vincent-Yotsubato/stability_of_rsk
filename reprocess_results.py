from __future__ import annotations

import argparse
import json
from pathlib import Path

from sparse_stability.experiments import _dtype_from_name, _estimate_rsk_plateau
from sparse_stability.plotting import (
    save_plateau_scaling_figure,
    save_scalar_counterexample,
    save_suite_figures,
)
from sparse_stability.tables import write_latex_table, write_summary_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute postprocessed CSV/table/figures from an existing "
            "sparse-stability results.json file without rerunning RSK."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory containing raw/results.json and raw/config.json.",
    )
    parser.add_argument(
        "--no-scalar",
        action="store_true",
        help="Do not regenerate the scalar counterexample figure.",
    )
    args = parser.parse_args()

    out = Path(args.output_dir)
    raw_dir = out / "raw"
    fig_dir = out / "figures"
    table_dir = out / "tables"

    rows_path = raw_dir / "results.json"
    config_path = raw_dir / "config.json"
    if not rows_path.exists():
        raise FileNotFoundError(rows_path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dtype = _dtype_from_name(str(config.get("dtype", "float32")))

    for row in rows:
        row.update(_estimate_rsk_plateau(row.get("checkpoints", []), row.get("rsk_errors", [])))

    rows_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_summary_csv(rows, raw_dir / "summary.csv")
    write_latex_table(rows, table_dir / "summary_table.tex")
    if not args.no_scalar:
        save_scalar_counterexample(fig_dir)
    save_suite_figures(rows, fig_dir)
    save_plateau_scaling_figure(rows, fig_dir, dtype=dtype)

    print(f"Reprocessed {len(rows)} rows from {rows_path}")


if __name__ == "__main__":
    main()
