from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 14,
            "axes.labelsize": 17,
            "axes.titlesize": 15,
            "legend.fontsize": 13,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "lines.linewidth": 3.0,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def save_scalar_counterexample(out_dir: Path, p: int = 24) -> None:
    configure_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    u = 2.0 ** (-p)
    b = u * u
    lambda_ = 1.0
    stall_iter = 2**p
    iterations = np.unique(
        np.concatenate(
            [
                np.geomspace(1, stall_iter, 140).astype(np.int64),
                np.array([stall_iter, stall_iter * 2, stall_iter * 8], dtype=np.int64),
            ]
        )
    )
    z_hat = np.minimum(iterations.astype(np.float64) * b, u)
    rsk_rel_error = np.ones_like(iterations, dtype=np.float64)
    stable_scale = np.full_like(iterations, u, dtype=np.float64)

    fig, (ax_err, ax_dual) = plt.subplots(
        2,
        1,
        figsize=(7.8, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0]},
    )
    ax_err.loglog(
        iterations,
        rsk_rel_error,
        color="#5b7fff",
        linewidth=3.4,
        label="fixed-threshold RSK",
    )
    ax_err.loglog(
        iterations,
        stable_scale,
        "--",
        color="#e67300",
        linewidth=3.2,
        label=r"forward-stable scale $u$",
    )
    ax_err.axvline(stall_iter, color="#222222", linestyle=":", linewidth=1.8)
    ax_err.set_ylabel("Rel. forward error")
    ax_err.text(
        0.03,
        0.88,
        r"$A=[1],\ \lambda=1,\ b=u^2$",
        transform=ax_err.transAxes,
        fontsize=15,
    )
    ax_err.grid(True, which="both", color="#d9d9d9", linestyle=":", linewidth=0.8)
    ax_err.set_ylim(1e-8, 2.0)
    ax_err.legend(
        loc="center left",
        bbox_to_anchor=(0.02, 0.48),
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#222222",
    )

    ax_dual.loglog(
        iterations,
        z_hat,
        color="#00876c",
        linewidth=3.2,
        label=r"computed dual $\widehat z_k$",
    )
    ax_dual.axhline(lambda_, color="#7f3c8d", linestyle="-.", linewidth=2.5, label=r"threshold $\lambda$")
    ax_dual.axhline(u, color="#222222", linestyle=":", linewidth=1.8, label=r"stagnation level $u$")
    ax_dual.axvline(stall_iter, color="#222222", linestyle=":", linewidth=1.8)
    ax_dual.text(
        stall_iter / 1.25,
        1.7 * u,
        "rounding stagnation",
        rotation=0,
        va="bottom",
        ha="right",
        fontsize=13,
    )
    ax_dual.set_xlabel("Iteration")
    ax_dual.set_ylabel("Dual variable")
    ax_dual.set_ylim(b / 2.0, 2.0)
    ax_dual.grid(True, which="both", color="#d9d9d9", linestyle=":", linewidth=0.8)
    ax_dual.legend(
        loc="lower left",
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#222222",
    )
    fig.tight_layout(pad=0.4)
    fig.subplots_adjust(left=0.16, right=0.985, hspace=0.18)
    fig.savefig(out_dir / "scalar_rsk_counterexample.png")
    fig.savefig(out_dir / "scalar_rsk_counterexample.pdf")
    plt.close(fig)


def _cas_step_curve(
    checkpoints: Iterable[int],
    rsk_errors: Iterable[float],
    accepted_iteration: int,
    cas_error: float,
) -> np.ndarray:
    values = []
    last_rsk = None
    for iteration, err in zip(checkpoints, rsk_errors):
        last_rsk = err
        if iteration < accepted_iteration:
            values.append(err)
        else:
            values.append(cas_error)
    if values and accepted_iteration > list(checkpoints)[-1]:
        values[-1] = cas_error
    if not values and last_rsk is not None:
        return np.array([last_rsk], dtype=np.float64)
    return np.array(values, dtype=np.float64)


def save_suite_figures(results: list[dict[str, object]], out_dir: Path) -> None:
    configure_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    kappas = sorted({float(row["target_kappa"]) for row in results})
    profile_order = {"exp": 0, "poly": 1, "highrank": 2, "harmonic": 3}
    for kappa in kappas:
        subset = [row for row in results if float(row["target_kappa"]) == kappa]
        profiles = sorted(
            {str(row["profile"]) for row in subset},
            key=lambda item: profile_order.get(item, len(profile_order)),
        )
        cols = min(2, len(profiles))
        rows = int(np.ceil(len(profiles) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 4.45 * rows), squeeze=False)

        y_values: list[float] = []
        for row in subset:
            y_values.extend(float(value) for value in row["rsk_errors"])
            y_values.extend(float(value) for value in row["cas_lsir_errors"])
            y_values.append(float(row["cas_error"]))
            y_values.append(float(row["direct_error"]))
        positive_y = [value for value in y_values if value > 0.0]
        y_bottom = max(1e-9, min(positive_y) / 8.0) if positive_y else 1e-9
        y_top = 2.0

        for plot_index, (ax, profile) in enumerate(zip(axes.ravel(), profiles)):
            group = [row for row in subset if str(row["profile"]) == profile]
            group.sort(key=lambda item: int(item["trial"]))

            checkpoints = np.array(group[0]["checkpoints"], dtype=np.float64)
            checkpoints[checkpoints == 0] = 1.0
            rsk_matrix = np.array([row["rsk_errors"] for row in group], dtype=np.float64)
            cas_matrix = np.array(
                [
                    _cas_step_curve(
                        row["checkpoints"],
                        row["rsk_errors"],
                        int(row["cas_accept_iter"]),
                        float(row["cas_error"]),
                    )
                    for row in group
                ],
                dtype=np.float64,
            )
            rsk_median = np.median(rsk_matrix, axis=0)
            cas_median = np.median(cas_matrix, axis=0)
            direct_median = float(np.median([float(row["direct_error"]) for row in group]))
            active_demmel = float(np.median([float(row["active_demmel"]) for row in group]))
            accept_iter = int(np.median([int(row["cas_accept_iter"]) for row in group]))

            for rsk_errors in rsk_matrix:
                ax.loglog(checkpoints, rsk_errors, color="#5b7fff", alpha=0.18, linewidth=1.3)
            for cas_curve in cas_matrix:
                ax.loglog(checkpoints, cas_curve, "--", color="#e67300", alpha=0.18, linewidth=1.3)

            ax.loglog(checkpoints, rsk_median, color="#5b7fff", linewidth=3.2, label="Plain RSK")
            ax.loglog(
                checkpoints,
                cas_median,
                "--",
                color="#e67300",
                linewidth=3.0,
                label="CAS-RSK-LSIR",
            )
            ax.axhline(
                direct_median,
                color="#555555",
                linestyle=(0, (5, 4)),
                linewidth=2.7,
                label="Direct active LS",
            )
            ax.axvline(
                max(1, accept_iter),
                color="#8c8c8c",
                linestyle=":",
                linewidth=1.5,
            )
            ax.set_title(
                f"{profile}  "
                + r"$\kappa_{\rm e}(A_J)\approx$"
                + f"{active_demmel:.1e}"
                + f"  ({len(group)} trials)"
            )
            ax.set_xlabel("Iteration")
            if plot_index % cols == 0:
                ax.set_ylabel("Relative forward error")
            ax.grid(True, which="both", color="#d9d9d9", linestyle=":", linewidth=0.8)
            ax.set_ylim(y_bottom, y_top)

        for ax in axes.ravel()[len(profiles) :]:
            ax.axis("off")

        handles, labels = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            edgecolor="#222222",
            bbox_to_anchor=(0.5, 0.995),
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        stem = f"sparse_stability_suite_kappa_{kappa:.0e}".replace("+", "")
        fig.savefig(out_dir / f"{stem}.png")
        fig.savefig(out_dir / f"{stem}.pdf")
        plt.close(fig)


def _unit_roundoff(dtype: np.dtype | str | type) -> float:
    return float(np.finfo(np.dtype(dtype)).eps / 2.0)


def _support_identified(row: dict[str, object], plateau: float) -> bool:
    value = row.get("rsk_final_support_exact", None)
    if value not in (None, ""):
        try:
            return bool(float(value) >= 0.5)
        except (TypeError, ValueError):
            pass
    # Backward-compatible proxy for old results that did not serialize the final
    # top-s support: large relative tail error means the support was not found.
    return plateau <= 0.5


def save_plateau_scaling_figure(
    results: list[dict[str, object]],
    out_dir: Path,
    *,
    dtype: np.dtype | str | type = np.float32,
) -> None:
    configure_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        row
        for row in results
        if np.isfinite(float(row.get("rsk_plateau", np.nan)))
        and float(row.get("active_demmel", np.nan)) > 0.0
    ]
    if not rows:
        return

    kappa_values = np.array([float(row["active_demmel"]) for row in rows], dtype=np.float64)
    plateau_values = np.array([float(row["rsk_plateau"]) for row in rows], dtype=np.float64)
    converged = np.array([bool(row.get("rsk_plateau_converged", False)) for row in rows])
    support_identified = np.array(
        [_support_identified(row, plateau) for row, plateau in zip(rows, plateau_values)]
    )
    u = _unit_roundoff(dtype)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    plateau_mask = support_identified & converged
    tail_mask = support_identified & ~converged
    support_fail_mask = ~support_identified

    if np.any(plateau_mask):
        ax.loglog(
            kappa_values[plateau_mask],
            plateau_values[plateau_mask],
            "o",
            color="#5b7fff",
            markersize=8,
            label="tail plateau estimate",
        )
    if np.any(tail_mask):
        ax.loglog(
            kappa_values[tail_mask],
            plateau_values[tail_mask],
            "^",
            markerfacecolor="none",
            markeredgecolor="#5b7fff",
            markeredgewidth=2.0,
            markersize=8,
            label="tail value, not flat",
        )
    if np.any(support_fail_mask):
        ax.loglog(
            kappa_values[support_fail_mask],
            plateau_values[support_fail_mask],
            "x",
            color="#b23a48",
            markeredgewidth=2.2,
            markersize=8,
            label="support not identified",
        )

    x_min = float(np.min(kappa_values))
    x_max = float(np.max(kappa_values))
    if np.isclose(x_min, x_max):
        x_min /= np.sqrt(10.0)
        x_max *= np.sqrt(10.0)
    x_ref = np.geomspace(x_min, x_max, 200)
    ax.loglog(x_ref, x_ref * u, "--", color="#e67300", linewidth=2.8, label=r"$\kappa_{\rm e}u$")
    ax.loglog(
        x_ref,
        x_ref * x_ref * u,
        "-.",
        color="#555555",
        linewidth=2.8,
        label=r"$\kappa_{\rm e}^2u$",
    )
    ax.set_xlabel(r"Active Demmel condition number $\kappa_{\rm e}(A_J)$")
    ax.set_ylabel("Plain RSK tail error")
    ax.grid(True, which="both", color="#d9d9d9", linestyle=":", linewidth=0.8)
    ax.legend(
        loc="best",
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#222222",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "rsk_plateau_scaling.png")
    fig.savefig(out_dir / "rsk_plateau_scaling.pdf")
    plt.close(fig)
