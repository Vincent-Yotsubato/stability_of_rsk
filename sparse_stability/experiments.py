from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .algorithms import (
    certified_active_set_lsir,
    make_checkpoints,
    randomized_sparse_kaczmarz,
)
from .config import ExperimentConfig
from .plotting import save_scalar_counterexample, save_suite_figures
from .problems import generate_sparse_problem
from .tables import write_latex_table, write_summary_csv


def _dtype_from_name(name: str) -> np.dtype:
    if name == "float32":
        return np.dtype(np.float32)
    if name == "float64":
        return np.dtype(np.float64)
    raise ValueError(f"Unsupported dtype: {name}")


def _json_default(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f"Object is not JSON serializable: {type(obj)!r}")


def run_suite(
    cfg: ExperimentConfig,
    *,
    output_dir: str | Path = "results",
    include_scalar: bool = True,
) -> list[dict[str, object]]:
    out = Path(output_dir)
    raw_dir = out / "raw"
    fig_dir = out / "figures"
    table_dir = out / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    for pattern in (
        "scalar_rsk_counterexample.*",
        "sparse_stability_suite_kappa_*.*",
    ):
        for path in fig_dir.glob(pattern):
            path.unlink()
    for path in table_dir.glob("summary_table.tex"):
        path.unlink()
    for path in raw_dir.glob("*.json"):
        path.unlink()
    for path in raw_dir.glob("*.csv"):
        path.unlink()

    dtype = _dtype_from_name(cfg.dtype)
    rng = np.random.default_rng(cfg.seed)
    checkpoints = make_checkpoints(cfg.rsk_iters, cfg.checkpoint_count)
    rows: list[dict[str, object]] = []

    if include_scalar:
        save_scalar_counterexample(fig_dir)

    total = len(cfg.profiles) * len(cfg.kappa_values) * cfg.trials
    counter = 0
    for trial in range(cfg.trials):
        for kappa in cfg.kappa_values:
            for profile in cfg.profiles:
                counter += 1
                print(
                    f"[{counter}/{total}] profile={profile}, "
                    f"target_kappa={kappa:.1e}, trial={trial}"
                )
                problem = generate_sparse_problem(
                    m=cfg.m,
                    n=cfg.n,
                    sparsity=cfg.sparsity,
                    lambda_=cfg.lambda_,
                    profile=profile,
                    target_kappa=kappa,
                    rng=rng,
                )

                rsk = randomized_sparse_kaczmarz(
                    problem.A,
                    problem.b,
                    problem.lambda_,
                    num_iters=cfg.rsk_iters,
                    checkpoints=checkpoints,
                    rng=rng,
                    x_ref=problem.x_star,
                    true_support=problem.support,
                    dtype=dtype,
                )
                cas = certified_active_set_lsir(
                    problem.A,
                    problem.b,
                    problem.lambda_,
                    candidate_records=rsk.candidate_records,
                    true_support=problem.support,
                    true_signs=problem.signs,
                    x_ref=problem.x_star,
                    lsir_steps=cfg.lsir_steps,
                    cert_tol=cfg.cert_tol,
                    tail_iteration=int(cfg.rsk_iters * cfg.certificate_tail_fraction),
                    dtype=dtype,
                )

                row = {
                    "preset": cfg.name,
                    "trial": trial,
                    "profile": profile,
                    "target_kappa": float(kappa),
                    "active_demmel": problem.active_demmel,
                    "active_spectral": problem.active_spectral,
                    "kkt_margin": problem.kkt_margin,
                    "checkpoints": rsk.checkpoints,
                    "rsk_errors": rsk.rel_errors,
                    "rsk_residuals": rsk.residuals,
                    "rsk_final_error": float(rsk.rel_errors[-1]),
                    "cas_error": cas.rel_error,
                    "direct_error": cas.direct_rel_error,
                    "cas_lsir_errors": cas.lsir_errors,
                    "cas_accept_iter": cas.accepted_iteration,
                    "certificate_source": cas.certificate_source,
                    "certificate_margin": cas.certificate.inactive_margin,
                    "certificate_residual": cas.certificate.residual_norm,
                    "support_precision": cas.support_precision,
                    "support_recall": cas.support_recall,
                    "support_exact": cas.support_exact,
                }
                rows.append(row)

    (raw_dir / "config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2), encoding="utf-8"
    )
    (raw_dir / "results.json").write_text(
        json.dumps(rows, indent=2, default=_json_default), encoding="utf-8"
    )
    write_summary_csv(rows, raw_dir / "summary.csv")
    write_latex_table(rows, table_dir / "summary_table.tex")
    save_suite_figures(rows, fig_dir)

    print(f"Wrote raw results to {raw_dir}")
    print(f"Wrote figures to {fig_dir}")
    print(f"Wrote tables to {table_dir}")
    return rows
