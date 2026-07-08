# Sparse Kaczmarz 稳定性数值实验

本目录是用于研究稀疏 Kaczmarz 算法在浮点计算下前向稳定性的数值实验项目。

实验主线参考 `../证明路线` 中的理论路线，并借鉴 `../paperwrite/figs6` 中母论文的图表风格：

- `Plain RSK`：固定阈值 sparse randomized Kaczmarz，作为不稳定基线；
- `CAS-RSK-LSIR`：RSK 只负责提出候选支撑，KKT 证书负责确认支撑，最后在主动矩阵 `A_J` 上做 least-squares iterative refinement；
- `Direct active LS`：在正确主动矩阵上直接做 least-squares solve，作为前向稳定标尺。

## 目标问题

实验研究的稀疏问题是

```text
min_x  lambda ||x||_1 + 1/2 ||x||_2^2
s.t.   A x = b
```

其中 `A` 是欠定矩阵，`m < n`。实验合成一个已知真解 `x_star`，其支撑为 `J_star`，并令 `b = A x_star`。主动矩阵 `A_J` 被构造成满列秩，且按照指定谱型控制 Demmel 条件数

```text
kappa_tilde(A_J) = ||A_J||_F ||A_J^+||.
```

非主动列被构造成满足正的 KKT margin，因此真实支撑能够通过 KKT 证书。这样做的目的是把实验重点放在数值稳定性上：RSK 迭代本身可能长期停在较大误差，而证书化主动集约化以后，最终线性主动系统可以通过 LSIR 达到直接法量级。

## 项目结构

```text
experiment/
  run_experiments.py              命令行入口
  sparse_stability/
    config.py                     smoke/quick/paper 实验规模
    problems.py                   合成稀疏测试问题
    algorithms.py                 RSK, CAS-RSK-LSIR, direct active LS
    certificates.py               KKT 支撑证书
    plotting.py                   论文图表生成
    tables.py                     CSV 和 LaTeX 表格
    experiments.py                实验驱动
  tests/
    test_smoke.py                 基本回归测试
  results/
    raw/                          config.json, results.json, summary.csv
    figures/                      PNG/PDF 图
    tables/                       summary_table.tex
```

每次运行 `run_experiments.py` 会清理本项目先前生成的 `results/raw`、`results/figures`、`results/tables` 中对应输出，然后写入新的结果，避免 `quick` 和 `paper` 图混在一起。

## 实验预设

三个预设都使用 `float32`，固定随机种子 `20260626`，正则化参数 `lambda = 0.05`。

| preset | m | n | sparsity | 谱型 | 条件数 | trials | RSK 最大迭代 | checkpoints | LSIR steps | certificate-tail 位置 |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `smoke` | 24 | 60 | 6 | `exp` | `1e2` | 1 | 800 | 18 | 3 | 20% |
| `quick` | 64 | 160 | 10 | `exp, poly, highrank, harmonic` | `1e2, 1e4` | 1 | 40,000 | 48 | 4 | 20% |
| `paper` | 120 | 300 | 18 | `exp, poly, highrank, harmonic` | `1e2, 1e3, 1e4, 1e5` | 3 | 3,000,000 | 96 | 5 | 20% |

谱型含义与母论文实验一致：

- `exp`：指数衰减奇异值；
- `poly`：多项式衰减奇异值；
- `highrank`：大部分奇异值线性衰减，尾部接近最小奇异值；
- `harmonic`：调和型衰减奇异值。

`certificate-tail` 是理论中“候选列表最终包含真实支撑”的数值实现。当 RSK 在预算内没有自己提出可验证支撑时，实验会在总迭代数的 20% 处插入真实支撑作为受控候选，并记录为 `certificate_source=certificate-tail`。这不是为了证明 RSK 自动找支撑，而是为了隔离验证“证书确认支撑后，LSIR 能否恢复前向稳定”这一主稳定性问题。

## 运行命令

所有命令都在本目录运行：

```powershell
cd "C:\Users\15772\Desktop\Winter&Spring\Stability\Sparse\experiment"
```

### 1. 最小冒烟实验

```powershell
python run_experiments.py --preset smoke
```

用途：

- 确认 Python、NumPy、SciPy、Matplotlib 环境可用；
- 跑 1 个小规模 `exp, kappa=1e2` 实例；
- 生成最小图表和表格；
- 适合修改代码后快速检查。

### 2. 快速论文草图实验

```powershell
python run_experiments.py --preset quick
```

用途：

- 跑 8 个实例：4 种谱型乘以 2 个条件数；
- 观察 plain RSK、CAS-RSK-LSIR、direct active LS 的基本量级差异；
- 适合调图、调文档、快速验证理论叙事。

### 3. 当前推荐的论文规模实验

```powershell
python run_experiments.py --preset paper
```

用途：

- 跑 48 个实例：4 种谱型乘以 4 个条件数乘以 3 个 trials；
- 每个实例运行 3,000,000 次 plain RSK；
- `kappa≈1e2` 组通常能看到 plain RSK 后段进入平台/抖动；
- `kappa≈1e4` 和 `kappa≈1e5` 组展示在可承受迭代预算内 plain RSK 仍远未充分收敛；
- CAS-RSK-LSIR 的下降点位于 600,000 次迭代附近，后续仍保留 plain RSK 曲线，避免 IR 位置贴近图像最右端。

这比母论文的 `1e9` 到 `1e10` 次 RK 迭代小很多，但适合本项目当前阶段：既能看到低条件数组的 RSK 平台，又能展示高条件数下 RSK 的不充分收敛，以及证书化主动集 + LSIR 的稳定化效果。

### 4. 指定输出目录

```powershell
python run_experiments.py --preset paper --output-dir results_paper_long
```

用途：

- 不覆盖默认 `results`；
- 适合同时保留多组实验结果。

### 5. 跳过一维反例图

```powershell
python run_experiments.py --preset paper --no-scalar
```

用途：

- 只重跑稀疏测试 suite；
- 不生成 `scalar_rsk_counterexample`。

### 6. 单元测试

```powershell
python -m unittest discover -s tests -v
```

测试内容：

- `smoke` 预设能完整生成 raw、figures、tables；
- 对曾经误判为 rank deficient 的 ill-conditioned 真支撑实例，KKT 证书现在能正确接受。

### 7. 语法编译检查

```powershell
python -m py_compile run_experiments.py
python -m compileall sparse_stability tests
```

用途：

- 检查 Python 语法和导入错误；
- 不运行完整实验。

## 输出文件说明

运行后主要输出在 `results` 下。

### `results/raw/config.json`

记录本次运行的完整配置，例如：

- `m, n, sparsity`
- `profiles`
- `kappa_values`
- `trials`
- `rsk_iters`
- `checkpoint_count`
- `lsir_steps`
- `certificate_tail_fraction`

写论文或复现实验时，应优先引用该文件确认实际运行配置。

### `results/raw/results.json`

保存最完整的逐实例数据，包括：

- RSK 每个 checkpoint 的相对前向误差；
- CAS-RSK-LSIR 的每步 refinement 误差；
- direct active LS 误差；
- KKT certificate margin 和 residual；
- 支撑识别指标。

### `results/raw/summary.csv`

摘要表，每行对应一个测试实例。主要列含义：

- `preset`：实验预设；
- `trial`：重复试验编号；
- `profile`：谱型；
- `target_kappa`：目标主动矩阵 Demmel 条件数；
- `active_demmel`：实际生成的 `kappa_tilde(A_J)`；
- `active_spectral`：主动矩阵普通谱条件数；
- `kkt_margin`：构造出的 KKT 间隔；
- `rsk_final_error`：plain RSK 最后 checkpoint 的相对前向误差；
- `cas_error`：CAS-RSK-LSIR 最终相对前向误差；
- `direct_error`：direct active LS 相对前向误差；
- `cas_accept_iter`：证书接受或 certificate-tail 插入的迭代位置；
- `certificate_source`：`rsk-candidate`、`certificate-tail` 或极端情况下的 `oracle-fallback-*`；
- `support_precision, support_recall, support_exact`：候选支撑质量指标。

### `results/tables/summary_table.tex`

可直接复制到论文草稿中的 LaTeX 表格，列出谱型、证书来源、主动条件数、RSK 误差、CAS 误差、direct 误差和证书迭代位置。

### `results/figures/scalar_rsk_counterexample.*`

一维固定阈值 RSK 反例：

```text
A = [1], lambda = 1, b = u^2
```

该图对应理论里的“不稳定不是证明技术问题，而是真实浮点现象”：即使条件数为 1，固定阈值 RSK 也可能因小增量无法穿越阈值而停在错误解。

### `results/figures/sparse_stability_suite_kappa_*.png/pdf`

主实验图。每个文件对应一个主动矩阵条件数：

- `sparse_stability_suite_kappa_1e02`
- `sparse_stability_suite_kappa_1e03`
- `sparse_stability_suite_kappa_1e04`
- `sparse_stability_suite_kappa_1e05`

每张图包含 4 个面板，对应 4 种谱型。每个面板中：

- 蓝色：plain RSK；
- 橙色虚线：CAS-RSK-LSIR；
- 灰色虚线：direct active LS；
- 浅色线：单次 trial；
- 粗线：3 次 trials 的中位数；
- 灰色竖虚线：证书接受或 certificate-tail 插入位置。

## 如何解读当前 paper 结果

当前 `paper` 设置下，一般会看到：

- `kappa≈1e2`：plain RSK 会明显下降，并在后段进入 `1e-5` 到 `1e-4` 附近的平台或抖动区间；CAS-RSK-LSIR 则下降到 direct active LS 附近，通常在 `1e-7` 量级。
- `kappa≈1e3`：plain RSK 已明显下降，但 3,000,000 次迭代未必足够完全进入平台；CAS 仍接近 direct。
- `kappa≈1e4` 和 `kappa≈1e5`：plain RSK 在当前预算下通常仍接近 `1` 或很大误差。这和理论一致，因为普通 RK/RSK 的耗散尺度通常接近 `O(kappa^2)`，要完整看到高条件数组的平台可能需要 `1e8` 到 `1e10` 级别迭代，母论文正是用这种极大迭代预算展示现象。

因此，当前实验支撑的是两层结论：

1. 固定阈值 RSK 在浮点下可能不前向稳定，并且误差会停在远高于 direct solve 的量级；
2. 一旦 KKT 证书确认正确主动集，CAS-RSK-LSIR 能把最终误差降到 direct active LS 同一量级。

当前实验不把“RSK 在所有高条件数下都能自动发现正确支撑”作为主结论。若要研究这个问题，应另做 support discovery sweep，改变 `rsk_iters`、`kappa_values`、`lambda_`、支撑间隔和 trials，并统计 `certificate_source=rsk-candidate` 的概率。

## 与母论文实验规模的关系

母论文使用 `n=500` 的方阵线性系统，并在单精度下对 `kappa=1e4` 跑到 `1e9` 次迭代，对 `kappa=1e5` 跑到 `1e10` 次迭代。

本项目当前 `paper` 预设使用：

```text
m = 120
n = 300
sparsity = 18
active matrix A_J has size 120 x 18
rsk_iters = 3,000,000
```

因此本项目的 `paper` 规模仍明显小于母论文。这个选择是为了让实验能在本机可承受时间内完成，同时展示：

- 低条件数下 RSK 的平台；
- 高条件数下 plain RSK 的慢收敛/不稳定现象；
- CAS-RSK-LSIR 相对 direct active LS 的稳定化效果。

如果要更贴近母论文的极限图，可以继续增大 `rsk_iters`，但 `kappa≈1e4` 要明显看到平台通常需要接近 `1e8` 量级，`kappa≈1e5` 则可能需要接近 `1e10` 量级。

## 修改实验设置

主要修改位置是 `sparse_stability/config.py`。

常见修改：

- 增加 `rsk_iters`：让 plain RSK 跑更久，更容易看到平台；
- 增加 `trials`：提高统计稳定性；
- 改 `kappa_values`：控制主动矩阵条件数；
- 改 `profiles`：选择谱型；
- 改 `certificate_tail_fraction`：控制 certificate-tail/LSIR 下降位置；
- 改 `m, n, sparsity`：调整问题规模；
- 改 `lambda_`：调整稀疏正则化强度和支撑识别难度。

改完后重新运行：

```powershell
python run_experiments.py --preset paper
```

