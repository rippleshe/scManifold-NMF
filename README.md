# scResNMF

**Graph-free single-cell manifold factorization via screened Poisson resolvent alignment — one nonnegative projection matrix $W \ge 0$, program rank $K$ as the sole model hyperparameter, and a two-term objective without loss weights.**

[Figures](figures/README.md) · [Reproduction](benchmarks/jbhi/README.md) · [Results](results/study/model_means.csv) · *Manuscript submitted to IEEE J-BHI*

## Overview

`scResNMF` addresses the three-way trade-off in inductive single-cell nonnegative matrix factorization among sparse single-pass query speed, continuous manifold and rare-state preservation ($C$), and low-overlap, parts-based gene programs ($H$). It learns a single nonnegative projection $W \in \mathbb{R}_+^{g \times K}$ and maps each cell onto the positive unit sphere $C_i^\top = (x_i^\top W) / \|x_i^\top W\|_2$ in one sparse matrix product. Initialized at the Gram-normalized barycenter, parameter-free Lee–Seung Euclidean multiplicative nonnegative least-squares (NNLS / ISRA) updates solve $H^\star(C) = \arg\min_{H \ge 0}\frac{1}{2}\|X - CH\|_F^2$ without regularization penalties or neighbor graphs. Training sums two dimensionless batch terms via the envelope theorem: unexplained variance fraction and square-root Sammon stress against a bounded screened Poisson resolvent geodesic ($\alpha = \max(1 - \lambda_{K+1}(S), 10^{-4})$, uniform $1/b^2$ floor).

~~~python
from scresnmf import ScResNMF

model = ScResNMF(n_components=10, seed=42).fit(x_train)
activities = model.transform(x_test)      # single-pass CSR or dense -> S_+^{K-1}
programs = model.components_              # multiplicative NNLS dictionary H*
barycenters = model.barycenters_          # raw conditional barycenters H_bary
reconstruction = model.inverse_transform(activities)
~~~

Native Scanpy / AnnData integration (`fit_anndata`, `transform_anndata`, `get_program_markers`) is provided in [anndata_io.py](src/scresnmf/anndata_io.py) with copy-safe views, strict `var_names` alignment, and single-pass sparse CSR query projection.

## Headline Benchmark Results

Across 60 synthetic trajectory runs, 13 symmetric missing-stage holdouts, five developmental cohorts (five seeds each), eight held-out PBMC donors, and the Zheng 68k PBMC atlas:

| Benchmark | Key Metrics (`scResNMF`) |
|---|---|
| Four synthetic trajectories (60 runs, 6 baselines) | Overall DEMaP **0.979** (#1 by `+0.208` over `scPNMF`), Swiss Roll **0.983** clean / **0.981** across noise (vs baselines `0.340–0.378`), Off-Cos **0.225**, Trustworthiness **0.997** |
| Thirteen symmetric missing-stage holdouts | Real-6 query-to-training DEMaP **0.779** (#1), Synth-7 **0.665** (#1; Cycle mid **0.908**), All-13 **0.718** (#1 by `+0.117`) / all-pair **0.817** (#1) |
| Five developmental cohorts (5 seeds, 7 baselines) | HVG DEMaP **0.798** (#1), PCA-30 DEMaP **0.832** (#1), PHATE DEMaP **0.809**, Day $R^2$ **0.880** (tied #1 NMF), Rare recall **0.710** ($2.0\times$ `scPNMF`), Rare F1 **0.723**, Off-Cos **0.243**, Hoyer **0.736**, Marker share **0.817**, ORA **35.2** themes, $J_{50}$ **0.835** |
| Kang 2018 8-donor LODO (Controls, 6 baselines) | HVG DEMaP **0.852** (#1), PCA-30 DEMaP **0.854** (#1), Accuracy **0.915**, Macro F1 **0.793**, Rare F1 **0.547**, Off-Cos **0.151**; beats `scPNMF` in **8/8** donors on DEMaP and **7/8** on Rare F1 |
| Kang 2018 8-donor LODO (Ctrl + Stim, 6 baselines) | HVG DEMaP **0.863** (#1), PCA-30 DEMaP **0.878** (#1 in **8/8** donors vs all baselines), Rare F1 **0.540**, Off-Cos **0.124**; beats `scPNMF` in **8/8** donors on both DEMaP and Rare F1 |
| Zheng 68k PBMC atlas (5 seeds, 5 models) | Fit **2.77 s** (509.3 MB GPU memory), 50k unseen CSR CPU query **15.4 ms** ($18.2\times$ faster than `GNMF`, $15.4\times$ faster than `NMF-CD`; all 68,579 cells in **21.0 ms** five-seed mean / **21.36 ms** warmed-up median, 0.31 $\mu$s/cell), PCA-30 DEMaP **0.743** (#1 NMF), HVG DEMaP **0.687** (#1 NMF), Acc **0.691** (#1 overall), Off-Cos **0.157**, Hoyer **0.879**, $J_{50}$ **0.736** |

## Repository Map

| Path | Purpose |
|---|---|
| [src/scresnmf/manifold.py](src/scresnmf/manifold.py) | Core `ScResNMF` estimator: unit-sphere projection, Lee–Seung Euclidean multiplicative NNLS (ISRA), and bounded screened Poisson resolvent square-root Sammon stress. |
| [src/scresnmf/anndata_io.py](src/scresnmf/anndata_io.py) | Copy-safe AnnData/Scanpy wrapper with gene-order alignment and marker extraction. |
| [tests/test_invariants.py](tests/test_invariants.py) | Mathematical, bounded-resolvent, KKT optimality, query-isolation, CSR parity, and AnnData invariant suite. |
| [benchmarks/validate_first_principles.py](benchmarks/validate_first_principles.py) | Validation-split screening across zero-weight two-term formulations and batch-size sensitivity. |
| [benchmarks/run_jbhi.py](benchmarks/run_jbhi.py) | Five real cohorts (plus 4-tier component ablation), four synthetic manifolds, and thirteen symmetric missing-stage holdouts. |
| [benchmarks/programs.py](benchmarks/programs.py) | Paired synthetic readout comparison across 60 topology/noise/seed conditions. |
| [benchmarks/donors.py](benchmarks/donors.py) | Eight-donor leave-one-donor-out PBMC transfer across two stimulation regimes. |
| [benchmarks/run_polish_audits.py](benchmarks/run_polish_audits.py) | Zheng 68k PBMC five-model scaling, warmed-up CSR latency, and Pancreas rank-$K$ sensitivity benchmarks. |
| [figures/README.md](figures/README.md) | Publication-grade Matplotlib scripts, vector PDFs, and 300-dpi PNGs for all 10 active figures. |

## Installation and Verification

~~~bash
python -m pip install -e .
python tests/test_invariants.py
~~~
