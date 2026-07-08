from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CertificateResult:
    accepted: bool
    support: np.ndarray
    signs: np.ndarray
    x_candidate: np.ndarray | None
    y_certificate: np.ndarray | None
    reason: str
    residual_norm: float
    inactive_margin: float
    rank: int


def kkt_certificate(
    A: np.ndarray,
    b: np.ndarray,
    lambda_: float,
    support: np.ndarray,
    signs: np.ndarray,
    *,
    tol: float = 1e-6,
) -> CertificateResult:
    support = np.array(sorted(set(int(i) for i in support)), dtype=int)
    signs = np.asarray(signs, dtype=np.float64)
    n = A.shape[1]

    if support.size == 0:
        residual = float(np.linalg.norm(b))
        return CertificateResult(
            accepted=residual <= tol,
            support=support,
            signs=signs,
            x_candidate=np.zeros(n, dtype=np.float64) if residual <= tol else None,
            y_certificate=None,
            reason="empty-support" if residual <= tol else "empty-support-infeasible",
            residual_norm=residual,
            inactive_margin=float("nan"),
            rank=0,
        )

    if signs.shape[0] != support.shape[0]:
        return CertificateResult(
            accepted=False,
            support=support,
            signs=signs,
            x_candidate=None,
            y_certificate=None,
            reason="sign-size-mismatch",
            residual_norm=float("inf"),
            inactive_margin=float("-inf"),
            rank=0,
        )

    B = A[:, support]
    singulars = np.linalg.svd(B, compute_uv=False)
    # Rank is a structural condition, so it should not use the comparatively
    # loose KKT residual tolerance. Ill-conditioned but full-rank active
    # matrices are exactly the regime these stability experiments probe.
    rank_tol = 100.0 * np.finfo(np.float64).eps * max(B.shape) * float(singulars[0])
    rank = int(np.sum(singulars > rank_tol))
    if rank < support.size:
        return CertificateResult(
            accepted=False,
            support=support,
            signs=signs,
            x_candidate=None,
            y_certificate=None,
            reason="rank-deficient-active-matrix",
            residual_norm=float("inf"),
            inactive_margin=float("-inf"),
            rank=rank,
        )

    xJ, *_ = np.linalg.lstsq(B, b, rcond=None)
    residual = float(np.linalg.norm(B @ xJ - b))
    residual_scale = 1.0 + float(np.linalg.norm(B) * np.linalg.norm(xJ) + np.linalg.norm(b))
    if residual > tol * residual_scale:
        return CertificateResult(
            accepted=False,
            support=support,
            signs=signs,
            x_candidate=None,
            y_certificate=None,
            reason="active-system-infeasible",
            residual_norm=residual,
            inactive_margin=float("-inf"),
            rank=rank,
        )

    inferred_signs = np.sign(xJ)
    if np.any(inferred_signs == 0.0) or not np.array_equal(inferred_signs, signs):
        return CertificateResult(
            accepted=False,
            support=support,
            signs=signs,
            x_candidate=None,
            y_certificate=None,
            reason="sign-mismatch",
            residual_norm=residual,
            inactive_margin=float("-inf"),
            rank=rank,
        )

    y_rhs = xJ + lambda_ * signs
    y, *_ = np.linalg.lstsq(B.T, y_rhs, rcond=None)
    inactive_mask = np.ones(n, dtype=bool)
    inactive_mask[support] = False
    if np.any(inactive_mask):
        inactive_max = float(np.max(np.abs(A[:, inactive_mask].T @ y)))
    else:
        inactive_max = 0.0
    margin = float(lambda_ - inactive_max)
    cert_scale = 1.0 + float(np.linalg.norm(A) * np.linalg.norm(y) + abs(lambda_))

    if margin < -tol * cert_scale:
        return CertificateResult(
            accepted=False,
            support=support,
            signs=signs,
            x_candidate=None,
            y_certificate=y,
            reason="inactive-kkt-violation",
            residual_norm=residual,
            inactive_margin=margin,
            rank=rank,
        )

    x = np.zeros(n, dtype=np.float64)
    x[support] = xJ
    return CertificateResult(
        accepted=True,
        support=support,
        signs=signs,
        x_candidate=x,
        y_certificate=y,
        reason="accepted",
        residual_norm=residual,
        inactive_margin=margin,
        rank=rank,
    )
