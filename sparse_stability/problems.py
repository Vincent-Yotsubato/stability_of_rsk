from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import demmel_condition, spectral_condition


@dataclass(frozen=True)
class SparseProblem:
    A: np.ndarray
    b: np.ndarray
    x_star: np.ndarray
    support: np.ndarray
    signs: np.ndarray
    lambda_: float
    profile: str
    target_kappa: float
    active_demmel: float
    active_spectral: float
    kkt_margin: float


def _orthonormal_matrix(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((rows, cols)))
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs


def _demmel_from_singulars(singulars: np.ndarray) -> float:
    return float(np.linalg.norm(singulars) / singulars[-1])


def _profile_singulars(profile: str, s: int, param: float) -> np.ndarray:
    k = np.arange(1, s + 1, dtype=np.float64)
    if profile == "exp":
        return np.exp(-param * (k - 1.0))
    if profile == "poly":
        return k ** (-param)
    if profile == "harmonic":
        return 1.0 / (1.0 + param * (k - 1.0))
    if profile == "highrank":
        cutoff = max(1, int(np.ceil(0.9 * s)))
        eps = param
        singulars = np.empty(s, dtype=np.float64)
        if cutoff == 1:
            singulars[0] = 1.0
        else:
            singulars[:cutoff] = np.linspace(1.0, eps, cutoff)
        singulars[cutoff:] = eps
        return singulars
    raise ValueError(f"Unknown singular-value profile: {profile}")


def singular_values_for_demmel(profile: str, s: int, target_kappa: float) -> np.ndarray:
    min_possible = np.sqrt(s)
    if target_kappa <= min_possible:
        return np.ones(s, dtype=np.float64)

    if profile == "highrank":
        lo, hi = 1e-14, 1.0
        for _ in range(100):
            mid = np.sqrt(lo * hi)
            val = _demmel_from_singulars(_profile_singulars(profile, s, mid))
            if val > target_kappa:
                lo = mid
            else:
                hi = mid
        singulars = _profile_singulars(profile, s, hi)
    else:
        lo, hi = 0.0, 1.0
        while _demmel_from_singulars(_profile_singulars(profile, s, hi)) < target_kappa:
            hi *= 2.0
            if hi > 1e6:
                break
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            val = _demmel_from_singulars(_profile_singulars(profile, s, mid))
            if val < target_kappa:
                lo = mid
            else:
                hi = mid
        singulars = _profile_singulars(profile, s, hi)

    return singulars / singulars[0]


def generate_sparse_problem(
    *,
    m: int,
    n: int,
    sparsity: int,
    lambda_: float,
    profile: str,
    target_kappa: float,
    rng: np.random.Generator,
) -> SparseProblem:
    if sparsity >= m:
        raise ValueError("sparsity must be smaller than m so A_J is tall.")
    if sparsity >= n:
        raise ValueError("sparsity must be smaller than n.")

    support = np.sort(rng.choice(n, size=sparsity, replace=False))
    signs = rng.choice(np.array([-1.0, 1.0]), size=sparsity)
    magnitudes = 1.0 + 0.35 * rng.random(sparsity)
    x_support = signs * magnitudes

    U = _orthonormal_matrix(rng, m, sparsity)
    V = _orthonormal_matrix(rng, sparsity, sparsity)
    singulars = singular_values_for_demmel(profile, sparsity, target_kappa)
    B = U @ np.diag(singulars) @ V.T

    A = np.zeros((m, n), dtype=np.float64)
    A[:, support] = B
    x_star = np.zeros(n, dtype=np.float64)
    x_star[support] = x_support
    b = A @ x_star

    rhs = x_support + lambda_ * signs
    y, *_ = np.linalg.lstsq(B.T, rhs, rcond=None)
    y_norm_sq = float(y @ y)

    inactive = [j for j in range(n) if j not in set(int(i) for i in support)]
    active_col_norm = float(np.mean(np.linalg.norm(B, axis=0)))
    if active_col_norm == 0.0:
        active_col_norm = 1.0

    for j in inactive:
        g = rng.standard_normal(m)
        if y_norm_sq > 0.0:
            g = g - y * float(y @ g) / y_norm_sq
        norm = float(np.linalg.norm(g))
        if norm == 0.0:
            g = rng.standard_normal(m)
            norm = float(np.linalg.norm(g))
        A[:, j] = active_col_norm * g / norm

    b = A @ x_star
    inactive_corr = np.abs(A[:, inactive].T @ y) if inactive else np.array([0.0])
    margin = float(lambda_ - np.max(inactive_corr))

    return SparseProblem(
        A=A,
        b=b,
        x_star=x_star,
        support=support,
        signs=signs,
        lambda_=lambda_,
        profile=profile,
        target_kappa=float(target_kappa),
        active_demmel=demmel_condition(B),
        active_spectral=spectral_condition(B),
        kkt_margin=margin,
    )

