# Forward Stability Experiments for Sparse Randomized Kaczmarz

This repository contains the numerical experiments accompanying the study of
finite-precision forward stability for sparse randomized Kaczmarz (RSK).

The experiments solve the constrained sparse optimization problem

```text
minimize    lambda * ||x||_1 + 0.5 * ||x||_2^2
subject to  A x = b,
```

where `A` is underdetermined. The test problems are generated from a known
sparse solution `x_star`, with `b = A @ x_star`, so that relative forward error
and support recovery can be measured directly.

The main comparison includes:

- **Plain RSK**: fixed-threshold sparse randomized Kaczmarz, used as the
  potentially unstable baseline.
- **CAS-RSK-LSIR**: RSK proposes a support, a KKT certificate validates it, and
  least-squares iterative refinement (LSIR) solves on the certified active
  matrix.
- **Supplied-support LSIR**: a controlled post-certification stress test used
  when the checkpointed RSK stream does not automatically produce a
  certifiable support. This is not counted as automatic support discovery.
- **Direct active LS**: a direct least-squares solve on the true active matrix,
  used as the forward-stable reference scale.

## Repository layout

```text
.
|-- run_experiments.py          # Main experiment entry point
|-- reprocess_results.py        # Rebuild tables and figures from saved JSON
|-- sparse_stability/
|   |-- algorithms.py           # RSK, CAS-RSK-LSIR, and direct active LS
|   |-- certificates.py         # KKT support certificate
|   |-- config.py               # smoke, quick, and paper presets
|   |-- experiments.py          # Experiment driver
|   |-- metrics.py              # Error and support metrics
|   |-- plotting.py             # Paper figures
|   |-- problems.py             # Synthetic sparse test problems
|   `-- tables.py               # CSV and LaTeX tables
|-- tests/test_smoke.py         # Regression and smoke tests
`-- results/                    # Checked-in paper-preset outputs
```

## Environment

The checked-in results were generated with Python 3.12.6 and the exact package
versions in `requirements.txt`:

```text
numpy==2.5.0
scipy==1.18.0
matplotlib==3.11.0
```

Create an isolated environment and install the locked dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The code uses NumPy and Matplotlib directly. SciPy is pinned as part of the
numerical environment lock so that the published environment can be recreated
without resolving a different scientific Python stack.

## Reproducing the paper experiments

Run all commands from the repository root. To reproduce the numerical data,
tables, and figures used in the manuscript, use:

```powershell
python run_experiments.py --preset paper
```

The `paper` preset has the following fixed configuration:

| Parameter | Value |
|---|---:|
| Arithmetic for iterative methods | `float32` |
| Random seed | `20260626` |
| Rows `m` | 120 |
| Columns `n` | 300 |
| True support size | 18 |
| Regularization parameter `lambda` | 0.05 |
| Singular-value profiles | `exp`, `poly`, `highrank`, `harmonic` |
| Target active Demmel condition numbers | `1e2`, `1e3`, `1e4`, `1e5` |
| Independent trials per profile/condition pair | 8 |
| Total sparse experiments | 128 |
| Plain-RSK iterations per experiment | 3,000,000 |
| Checkpoints | 96 |
| LSIR refinement steps | 5 |
| KKT certificate tolerance | `1e-8` |

The run is CPU-bound and executes the 128 cases serially. In the checked-in run,
the recorded RSK kernels took about 21 minutes in total. Allow approximately
30-60 minutes on a modern desktop CPU for the complete command, including
problem generation, certification, table construction, and plotting. Runtime
depends strongly on CPU speed, NumPy/BLAS build, power settings, and background
load; substantially slower machines may take longer.

The command replaces matching generated files under `results/`. To preserve the
checked-in results while running another copy, select a different output path:

```powershell
python run_experiments.py --preset paper --output-dir results_local
```

Use the manuscript-results tag to recover the exact code, configuration, and
checked-in outputs corresponding to the reported 128-experiment table:

```powershell
git checkout paper-results-v1.0
python run_experiments.py --preset paper
```

## Smaller validation runs

Run the smoke preset after environment setup or code changes:

```powershell
python run_experiments.py --preset smoke
```

It runs one small test instance and exercises raw-data, figure, and table
generation. A broader but still inexpensive draft run is available as:

```powershell
python run_experiments.py --preset quick
```

The quick preset runs 8 instances: four singular-value profiles at two target
condition numbers, with one trial per pair.

To omit the scalar counterexample figure, add `--no-scalar`. For example:

```powershell
python run_experiments.py --preset paper --no-scalar
```

## Outputs

The default output directory is `results/`:

- `results/raw/config.json` records the complete experiment configuration.
- `results/raw/results.json` stores checkpoint histories and per-instance
  metrics.
- `results/raw/summary.csv` stores one summary row per sparse test instance.
- `results/tables/summary_table.tex` is the manuscript-ready aggregate table.
- `results/figures/scalar_rsk_counterexample.*` shows the one-dimensional
  finite-precision counterexample.
- `results/figures/sparse_stability_suite_kappa_*.{pdf,png}` contains the four
  profile panels for each target condition number.
- `results/figures/rsk_plateau_scaling.*` distinguishes identified-support
  plateau estimates, non-flat tail values, and unresolved support recovery.

PDF figures are intended for manuscript typesetting; PNG copies are included
for convenient inspection.

## Reprocessing saved results

Tables and figures can be regenerated from `results/raw/results.json` without
rerunning the iterative methods:

```powershell
python reprocess_results.py --output-dir results
```

To rebuild only the sparse-suite and plateau figures, use:

```powershell
python reprocess_results.py --output-dir results --no-scalar
```

## Paper-result snapshot

The checked-in `paper` run contains 32 trials at each target condition number
(four profiles times eight trials). The aggregate relative-forward-error ranges
are:

| Target active Demmel condition | Plain RSK | Auto certificates | Auto CAS-RSK-LSIR | Supplied-support LSIR | Direct active LS |
|---:|---:|---:|---:|---:|---:|
| `1e2` | `3.30e-6`--`1.51e-4` | 32/32 | `8.42e-8`--`5.14e-7` | -- | `3.55e-8`--`3.05e-7` |
| `1e3` | `1.90e-3`--`6.49e-1` | 32/32 | `3.26e-7`--`4.39e-6` | -- | `4.30e-7`--`1.91e-6` |
| `1e4` | `7.33e-1`--`1.00e0` | 0/32 | no certificate | `5.44e-6`--`5.00e-5` | `2.09e-6`--`3.08e-5` |
| `1e5` | `7.16e-1`--`1.00e0` | 0/32 | no certificate | `3.30e-5`--`7.87e-4` | `1.89e-5`--`2.90e-4` |

These experiments support two deliberately separated conclusions. First,
fixed-threshold RSK may stagnate far above the direct-solve error scale in
finite precision. Second, once the active set has been certified, LSIR reduces
the error to the same scale as direct active least squares. The high-condition
number supplied-support rows isolate the second claim; they do not establish
automatic support recovery by RSK.

## Tests

Run the regression suite with:

```powershell
python -m unittest discover -s tests -v
```

Optional syntax/import checks:

```powershell
python -m py_compile run_experiments.py reprocess_results.py
python -m compileall sparse_stability tests
```

## License

This software is released under the MIT License. See `LICENSE`.
