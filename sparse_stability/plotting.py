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
    stall_iter = 2**p
    iterations = np.unique(
        np.concatenate(
            [
                np.geomspace(1, stall_iter, 140).astype(np.int64),
                np.array([stall_iter, stall_iter * 2, stall_iter * 8], dtype=np.int64),
            ]
        )
    )
    rsk_rel_error = np.ones_like(iterations, dtype=np.float64)
    stable_scale = np.full_like(iterations, u, dtype=np.float64)
    direct = np.full_like(iterations, np.finfo(np.float32).eps * 0.25, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.loglog(iterations, rsk_rel_error, color="#5b7fff", linewidth=3.4, label="fixed-threshold RSK")
    ax.loglog(iterations, stable_scale, "--", color="#e67300", linewidth=3.2, label=r"forward-stable scale $u$")
    ax.loglog(iterations, direct, "-.", color="#555555", linewidth=3.2, label="direct solve")
    ax.axvline(stall_iter, color="#222222", linestyle=":", linewidth=1.8)
    ax.text(
        stall_iter / 1.25,
        1.4e-8,
        "rounding stagnation",
        rotation=0,
        va="bottom",
        ha="right",
        fontsize=13,
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Relative forward error")
    ax.set_title("Threshold stagnation in fixed-threshold RSK", fontsize=16, pad=8)
    ax.text(
        0.03,
        0.92,
        r"$A=[1],\ \lambda=1,\ b=u^2$",
        transform=ax.transAxes,
        fontsize=15,
    )
    ax.grid(True, which="both", color="#d9d9d9", linestyle=":", linewidth=0.8)
    ax.set_ylim(1e-9, 2.0)
    ax.legend(
        loc="lower left",
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#222222",
    )
    fig.tight_layout()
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

        for ax, profile in zip(axes.ravel(), profiles):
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
                + r"$\tilde\kappa(A_J)\approx$"
                + f"{active_demmel:.1e}"
                + f"  ({len(group)} trials)"
            )
            ax.set_xlabel("Iteration")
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
