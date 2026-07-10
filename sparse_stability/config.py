from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    m: int
    n: int
    sparsity: int
    lambda_: float
    profiles: tuple[str, ...]
    kappa_values: tuple[float, ...]
    trials: int
    rsk_iters: int
    checkpoint_count: int
    lsir_steps: int
    certificate_tail_fraction: float = 0.20
    dtype: str = "float32"
    cert_tol: float = 1e-8

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["profiles"] = list(self.profiles)
        data["kappa_values"] = list(self.kappa_values)
        return data


def preset_config(name: str) -> ExperimentConfig:
    if name == "smoke":
        return ExperimentConfig(
            name="smoke",
            seed=20260626,
            m=24,
            n=60,
            sparsity=6,
            lambda_=5e-2,
            profiles=("exp",),
            kappa_values=(1e2,),
            trials=1,
            rsk_iters=800,
            checkpoint_count=18,
            lsir_steps=3,
            certificate_tail_fraction=0.20,
        )
    if name == "quick":
        return ExperimentConfig(
            name="quick",
            seed=20260626,
            m=64,
            n=160,
            sparsity=10,
            lambda_=5e-2,
            profiles=("exp", "poly", "highrank", "harmonic"),
            kappa_values=(1e2, 1e4),
            trials=1,
            rsk_iters=40_000,
            checkpoint_count=48,
            lsir_steps=4,
            certificate_tail_fraction=0.20,
        )
    if name == "paper":
        return ExperimentConfig(
            name="paper",
            seed=20260626,
            m=120,
            n=300,
            sparsity=18,
            lambda_=5e-2,
            profiles=("exp", "poly", "highrank", "harmonic"),
            kappa_values=(1e2, 1e3, 1e4, 1e5),
            trials=8,
            rsk_iters=3_000_000,
            checkpoint_count=96,
            lsir_steps=5,
            certificate_tail_fraction=0.20,
        )
    raise ValueError(f"Unknown preset: {name}")
