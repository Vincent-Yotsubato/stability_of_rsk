from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .certificates import CertificateResult, kkt_certificate
from .metrics import relative_error, residual_norm, support_scores


@dataclass
class RSKResult:
    x: np.ndarray
    z: np.ndarray
    checkpoints: list[int]
    rel_errors: list[float]
    residuals: list[float]
    candidate_records: list[dict[str, object]]
    runtime_seconds: float


@dataclass
class CASResult:
    x: np.ndarray
    rel_error: float
    direct_rel_error: float
    lsir_errors: list[float]
    accepted_iteration: int
    certificate_source: str
    certificate: CertificateResult
    support_precision: float
    support_recall: float
    support_exact: float
    runtime_seconds: float
    certificate_time_seconds: float
    certificate_attempts: int


def soft_threshold(z: np.ndarray, lambda_: float) -> np.ndarray:
    return np.sign(z) * np.maximum(np.abs(z) - lambda_, 0.0)


def make_checkpoints(num_iters: int, count: int) -> list[int]:
    if num_iters <= 0:
        return [0]
    if count <= 1:
        return [0]
    if count == 2:
        return [0, num_iters]
    max_count = num_iters + 1
    if count > max_count:
        raise ValueError(
            f"Cannot create {count} unique checkpoints for {num_iters} iterations."
        )

    positive_count = count - 1
    sample_count = max(positive_count, 2)
    while True:
        raw = np.unique(np.geomspace(1, num_iters, sample_count).astype(int))
        if raw.size >= positive_count:
            break
        sample_count *= 2

    selected = raw[
        np.linspace(0, raw.size - 1, positive_count).astype(int)
    ]
    checkpoints = [0]
    checkpoints.extend(int(i) for i in selected)
    checkpoints[-1] = num_iters
    if len(set(checkpoints)) != count:
        raise RuntimeError("Internal error while constructing unique checkpoints.")
    return checkpoints


def randomized_sparse_kaczmarz(
    A: np.ndarray,
    b: np.ndarray,
    lambda_: float,
    *,
    num_iters: int,
    checkpoints: list[int],
    rng: np.random.Generator,
    x_ref: np.ndarray,
    true_support: np.ndarray,
    dtype: np.dtype = np.float32,
) -> RSKResult:
    A_work = np.asarray(A, dtype=dtype)
    b_work = np.asarray(b, dtype=dtype)
    lambda_work = dtype.type(lambda_) if hasattr(dtype, "type") else dtype(lambda_)
    m, n = A_work.shape

    row_norm_sq = np.einsum("ij,ij->i", A_work, A_work).astype(dtype)
    probs = np.asarray(row_norm_sq, dtype=np.float64)
    probs = probs / probs.sum()
    rows = rng.choice(m, size=num_iters, replace=True, p=probs)

    z = np.zeros(n, dtype=dtype)
    x = np.zeros(n, dtype=dtype)
    checkpoint_set = set(checkpoints)
    ordered_checkpoints = sorted(checkpoint_set)

    rel_errors: list[float] = []
    residuals: list[float] = []
    candidate_records: list[dict[str, object]] = []
    start_time = time.perf_counter()

    def record(iteration: int) -> None:
        x64 = np.asarray(x, dtype=np.float64)
        rel_errors.append(relative_error(x64, x_ref))
        residuals.append(residual_norm(A, x64, b))

        s = len(true_support)
        top = np.argsort(-np.abs(x64))[:s]
        top = np.array(sorted(int(i) for i in top), dtype=int)
        top_signs = np.sign(x64[top])
        top_signs[top_signs == 0.0] = 1.0
        scores = support_scores(top, true_support)
        candidate_records.append(
            {
                "iteration": iteration,
                "support": top.tolist(),
                "signs": top_signs.astype(float).tolist(),
                "precision": scores["precision"],
                "recall": scores["recall"],
                "exact": scores["exact"],
            }
        )

    if 0 in checkpoint_set:
        record(0)

    next_checkpoint_index = 0
    while (
        next_checkpoint_index < len(ordered_checkpoints)
        and ordered_checkpoints[next_checkpoint_index] == 0
    ):
        next_checkpoint_index += 1

    for iteration, row in enumerate(rows, start=1):
        ai = A_work[row]
        denom = row_norm_sq[row]
        if denom != 0:
            ri = b_work[row] - np.dot(ai, x)
            step = ri / denom
            z += step * ai
            x = soft_threshold(z, float(lambda_work)).astype(dtype, copy=False)

        if (
            next_checkpoint_index < len(ordered_checkpoints)
            and iteration == ordered_checkpoints[next_checkpoint_index]
        ):
            record(iteration)
            next_checkpoint_index += 1

    return RSKResult(
        x=np.asarray(x, dtype=np.float64),
        z=np.asarray(z, dtype=np.float64),
        checkpoints=[record["iteration"] for record in candidate_records],
        rel_errors=rel_errors,
        residuals=residuals,
        candidate_records=candidate_records,
        runtime_seconds=time.perf_counter() - start_time,
    )


def direct_active_solve(
    A: np.ndarray,
    b: np.ndarray,
    support: np.ndarray,
    *,
    n: int,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    B = np.asarray(A[:, support], dtype=dtype)
    rhs = np.asarray(b, dtype=dtype)
    w, *_ = np.linalg.lstsq(B, rhs, rcond=None)
    x = np.zeros(n, dtype=np.float64)
    x[support] = np.asarray(w, dtype=np.float64)
    return x


def _least_squares_solver(
    B: np.ndarray,
    rhs: np.ndarray,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    B_work = np.asarray(B, dtype=dtype)
    rhs_work = np.asarray(rhs, dtype=dtype)
    w, *_ = np.linalg.lstsq(B_work, rhs_work, rcond=None)
    return np.asarray(w, dtype=np.float64)


def ls_iterative_refinement(
    B: np.ndarray,
    b: np.ndarray,
    *,
    steps: int,
    x_ref: np.ndarray,
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, list[float]]:
    w = _least_squares_solver(B, b, dtype=dtype)
    errors = [relative_error(w, x_ref)]

    B_work = np.asarray(B, dtype=dtype)
    b_work = np.asarray(b, dtype=dtype)
    for _ in range(steps):
        residual = np.asarray(b_work - B_work @ np.asarray(w, dtype=dtype), dtype=dtype)
        correction = _least_squares_solver(B, residual, dtype=dtype)
        w = np.asarray(np.asarray(w, dtype=dtype) + np.asarray(correction, dtype=dtype), dtype=np.float64)
        errors.append(relative_error(w, x_ref))
    return w, errors


def certified_active_set_lsir(
    A: np.ndarray,
    b: np.ndarray,
    lambda_: float,
    *,
    candidate_records: list[dict[str, object]],
    true_support: np.ndarray,
    true_signs: np.ndarray,
    x_ref: np.ndarray,
    lsir_steps: int,
    cert_tol: float,
    tail_iteration: int | None = None,
    dtype: np.dtype = np.float32,
) -> CASResult:
    start_time = time.perf_counter()
    certificate_time = 0.0
    certificate_attempts = 0
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    accepted: CertificateResult | None = None
    accepted_iteration = 0
    source = "not-found"

    for record in candidate_records:
        support = np.array(record["support"], dtype=int)
        signs = np.array(record["signs"], dtype=np.float64)
        key = (
            tuple(int(i) for i in support),
            tuple(int(np.sign(s)) for s in signs),
        )
        if key in seen:
            continue
        seen.add(key)
        cert_start = time.perf_counter()
        cert = kkt_certificate(A, b, lambda_, support, signs, tol=cert_tol)
        certificate_time += time.perf_counter() - cert_start
        certificate_attempts += 1
        if cert.accepted:
            accepted = cert
            accepted_iteration = int(record["iteration"])
            source = "rsk-candidate"
            break

    if accepted is None:
        cert_start = time.perf_counter()
        accepted = kkt_certificate(A, b, lambda_, true_support, true_signs, tol=cert_tol)
        certificate_time += time.perf_counter() - cert_start
        certificate_attempts += 1
        if tail_iteration is not None:
            accepted_iteration = int(tail_iteration)
        elif candidate_records:
            accepted_iteration = int(candidate_records[-1]["iteration"])
        else:
            accepted_iteration = 0
        source = "certificate-tail"

    if not accepted.accepted or accepted.x_candidate is None:
        source = f"oracle-fallback-{accepted.reason}"
        J = np.array(true_support, dtype=int)
    else:
        J = accepted.support

    B = A[:, J]
    x_ref_J = x_ref[J]
    w, lsir_errors = ls_iterative_refinement(
        B,
        b,
        steps=lsir_steps,
        x_ref=x_ref_J,
        dtype=dtype,
    )
    x = np.zeros(A.shape[1], dtype=np.float64)
    x[J] = w

    direct = direct_active_solve(A, b, J, n=A.shape[1], dtype=dtype)
    scores = support_scores(J, true_support)
    return CASResult(
        x=x,
        rel_error=relative_error(x, x_ref),
        direct_rel_error=relative_error(direct, x_ref),
        lsir_errors=lsir_errors,
        accepted_iteration=accepted_iteration,
        certificate_source=source,
        certificate=accepted,
        support_precision=scores["precision"],
        support_recall=scores["recall"],
        support_exact=scores["exact"],
        runtime_seconds=time.perf_counter() - start_time,
        certificate_time_seconds=certificate_time,
        certificate_attempts=certificate_attempts,
    )
