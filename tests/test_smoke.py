from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from sparse_stability.algorithms import make_checkpoints
from sparse_stability.certificates import kkt_certificate
from sparse_stability.config import preset_config
from sparse_stability.experiments import run_suite
from sparse_stability.problems import generate_sparse_problem
from sparse_stability.tables import write_latex_table


class SmokeExperimentTest(unittest.TestCase):
    def test_smoke_suite_writes_outputs(self) -> None:
        cfg = preset_config("smoke")
        with tempfile.TemporaryDirectory() as tmp:
            rows = run_suite(cfg, output_dir=tmp, include_scalar=True)
            self.assertEqual(len(rows), 1)
            self.assertLess(rows[0]["cas_error"], 1e-3)
            self.assertIn("rsk_final_support_exact", rows[0])
            self.assertIn("rsk_plateau_window_start", rows[0])
            self.assertIn("rsk_plateau_checkpoint_count", rows[0])
            self.assertTrue((Path(tmp) / "raw" / "summary.csv").exists())
            self.assertTrue((Path(tmp) / "figures" / "scalar_rsk_counterexample.png").exists())
            self.assertTrue((Path(tmp) / "figures" / "scalar_rsk_counterexample.pdf").exists())
            self.assertTrue((Path(tmp) / "figures" / "rsk_plateau_scaling.pdf").exists())
            self.assertTrue((Path(tmp) / "tables" / "summary_table.tex").exists())

    def test_checkpoint_count_is_exact_after_integer_deduplication(self) -> None:
        for num_iters, count in [(800, 18), (40_000, 48), (3_000_000, 96)]:
            checkpoints = make_checkpoints(num_iters, count)
            self.assertEqual(len(checkpoints), count)
            self.assertEqual(len(set(checkpoints)), count)
            self.assertEqual(checkpoints[0], 0)
            self.assertEqual(checkpoints[-1], num_iters)

    def test_summary_table_rejects_unknown_certificate_source(self) -> None:
        row = {
            "target_kappa": 1e2,
            "rsk_final_error": 1.0,
            "cas_error": 1e-6,
            "direct_error": 1e-7,
            "cas_accept_iter": 10,
            "certificate_source": "oracle-fallback-test",
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_latex_table([row], Path(tmp) / "table.tex")

    def test_certificate_accepts_ill_conditioned_true_support(self) -> None:
        cfg = preset_config("paper")
        rng = np.random.default_rng(cfg.seed)
        problem = None
        for kappa in cfg.kappa_values:
            for profile in cfg.profiles:
                problem = generate_sparse_problem(
                    m=cfg.m,
                    n=cfg.n,
                    sparsity=cfg.sparsity,
                    lambda_=cfg.lambda_,
                    profile=profile,
                    target_kappa=kappa,
                    rng=rng,
                )
                if profile == "poly" and kappa == 1e4:
                    cert = kkt_certificate(
                        problem.A,
                        problem.b,
                        problem.lambda_,
                        problem.support,
                        problem.signs,
                        tol=cfg.cert_tol,
                    )
                    self.assertTrue(cert.accepted, cert.reason)
                    self.assertEqual(cert.rank, cfg.sparsity)
                    return
        self.fail("Target paper instance was not generated.")


if __name__ == "__main__":
    unittest.main()
