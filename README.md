# scManifold-NMF

Inductive non-negative matrix factorization with spatial-dispersion basal separation and unrolled proximal-KKT encoding for single-cell transcriptomics.

scManifold-NMF addresses two intertwined structural couplings in unsupervised single-cell matrix factorization—**background–program coupling** and **encoder–decoder coupling**—using two interlocking mechanisms and three globally locked regularization weights ($\lambda_{\text{man}}=1.0$, $\beta=0.25$, $\lambda_b=1.0$):

1. **Mechanism I — Zero-PCA 2-pass cell graph and dispersion-weighted closed-form basal offset**: On a self-denoised symmetric kNN graph built directly in full-gene space (no PCA prior), per-gene relative spatial dispersion $r_g$ weights a one-step exact closed-form ridge baseline $b_g^{\star}(C, H) = [\bar{x}_g - (\bar{c}H)_g]_+ / (1 + \lambda_b r_g^2)$ (`basal_mode="closed_form"`, default). It solves the fixed-$(C, H)$ auxiliary subproblem globally, obeys the algebraic envelope $b_g^{\star} \le \bar{x}_g / (1 + \lambda_b r_g^2)$, and zeroes 85%–91% of dynamic foreground genes identically (legacy `basal_mode="mu"` retained for ablation parity and archived at Git tag `v1.0-mu-default`).
2. **Mechanism II — Manifold-guided 4-step proximal-KKT unrolled inductive encoder**: A non-negative encoder ($W \neq H^\top$) proposes $C^{(0)} = \max(XW, \epsilon)$ and executes $T=4$ differentiable multiplicative steps optimizing the $\gamma$-strongly convex proximal NNLS objective. For fixed $(W, H, b)$ and $\gamma > 0$, the inner map converges globally to the unique KKT minimizer $c_i^*$ with an explicit non-asymptotic $\epsilon$-clamping bound $\|c_{i,\epsilon}^* - c_i^*\|_2 \le (\sqrt{K} + \|Q\mathbf{1}_K\|_2 / \gamma)\epsilon = O(\epsilon)$, while supporting single-pass sparse projection on unseen cells and native AnnData/Scanpy workflows.

## Repository Layout

```text
scManifold-NMF/
├── src/scmanifold_nmf/          # Core package (NumPy, SciPy sparse, and AnnData APIs)
│   ├── __init__.py
│   ├── graph.py                 # Zero-PCA 2-pass symmetric kNN graph and spatial dispersion
│   ├── init.py                  # Deterministic NNDSVD initialization
│   ├── model.py                 # ProxKKTEncoder, alternating (H, b) updates (closed_form/mu), ScManifoldNMF API
│   └── anndata_io.py            # AnnData/Scanpy adapter with gene alignment and scale checks
├── benchmarks/                  # Reproducible benchmark, isolation, and external-cohort scripts
│   ├── rebuild_kang2018_donor_strict.py # Donor-first GEO GSE96583 HVG builder
│   ├── build_external_bio_datasets.py   # Official GEO raw-UMI builders (Szabo2019, Haber2017, Pancreas E12.5-E15.5)
│   ├── data.py / baselines.py / metrics.py # Core data loaders, 7 baselines, and evaluation metrics
│   ├── run_benchmarks.py        # Core 4 synthetic + 5 real benchmarks
│   ├── run_mechanism_audits.py  # E1-E5: 10-seed Prox-KKT vs NNLS, closed-form vs MU b, alpha/het/low-disp tests
│   ├── run_rawcount_ambient_audit.py # E6: Physical raw-UMI soup spike-in & real basal decomposition
│   ├── run_stats_and_donor_audit.py  # E7-E8: 5-seed extension, 8-donor CV, and 5-seed rank-K guide
│   ├── run_isolation_and_fairness_p0.py # P0: 4-way basal, NN-AE/MLP-AE/Ind. GNMF, 5-seed Pareto, subspace & HVG fairness
│   ├── run_external_bio_validation.py   # P1: Szabo2019, Haber2017, and Pancreas E12.5-E15.5 validations
│   ├── run_ablations_audits.py / run_reviewer_audits.py / run_deep_fairness_audits.py / run_skill_driven_audits.py
│   ├── run_case_studies.py / export_viz_cache.py # Biological case studies & UMAP/H visualization cache
│   └── summarize_results.py     # Renders results/SUMMARY_TABLES.md (Unified Tables 1-23)
├── tests/
│   └── test_invariants.py       # Unit tests for MM descent, KKT convergence, O(eps) bound, closed-form b*, CSR & AnnData
├── data/                        # Local dataset caches (only README.md tracked in Git)
│   ├── README.md                # Dataset provenance, splits, and pathway libraries
│   └── paul15 / pancreas / bonemarrow / kang2018_donor_strict / pbmc68k / szabo2019_tcell / haber2017_salmhelm / pancreas_e12_e15 / priors
├── results/                     # Benchmark CSV outputs and unified summary
│   ├── SUMMARY_TABLES.md        # All 23 unified summary tables (Tables 1-23)
│   ├── *.csv                    # 5-seed benchmarks, 10-seed ablations, E1-E8, P0 isolation, and P1 external cohorts
│   └── case_studies/            # Program marker tables, CollecTRI TFs, and UMAP/H viz cache (.npz)
├── figures/                     # Publication-grade 178 mm vector figures (.py / .pdf / .png)
│   ├── Fig1–Fig4_*              # Main figures (overview, OOS UMAPs, block-diagonal H & b*, bio waves)
│   ├── FigS1–FigS5_*            # Supplementary figures (sensitivity, fairness, UMAPs, E3-E6 bounds, Pareto & P0/P1)
│   └── README.md / tavotto_registry.json
├── manuscript/                  # Submission drafts, official Bioinformatics LaTeX, and manifests
│   ├── bioinformatics_zh/       # Oxford Bioinformatics template (main.tex/pdf <=9pp, supplement.tex/pdf, .bib, compile.ps1)
│   ├── ISMB2027_paper_core.md   # Synchronized Chinese Markdown manuscript core
│   ├── frontier_nmf.md          # Related-work comparison notes
│   └── source_manifest.json / consistency_manifest.json
├── docs/                        # Chinese technical notes (01 data/metrics, 02 math/proofs, 03 baselines/audits)
├── 核心叙事.md                   # Concise Chinese thesis outline and key result summary
└── pyproject.toml / LICENSE
```

## Quickstart

### NumPy and SciPy Sparse Interface

```python
from scmanifold_nmf import ScManifoldNMF

model = ScManifoldNMF(
    n_components=10,
    lambda_man=1.0,
    ortho_beta=0.25,
    lambda_b=1.0,
    basal_mode="closed_form",  # default exact 1-step ridge minimizer b*(C, H); or "mu" for damped MU
    kkt_steps=4,
    seed=42,
    device="cuda",
).fit(X_train)

C_test = model.transform(X_test)  # single forward pass (dense or sparse CSR)
H_programs = model.components_    # shape (K, G), row L1-normalized
b_basal = model.basal_offset_     # shape (G,), log-space constitutive baseline
```

### AnnData and Scanpy Workflow

```python
import scanpy as sc
from scmanifold_nmf import fit_anndata, transform_anndata, get_program_markers

# Expects library-normalized log1p(CP10K) expression in adata.X (or a named layer)
model, adata_train = fit_anndata(adata_train, n_components=10, device="cuda")

sc.pp.neighbors(adata_train, use_rep="X_scmanifold_nmf_unit", n_neighbors=15)
sc.tl.umap(adata_train)
sc.tl.leiden(adata_train, flavor="igraph")

# Single-pass sparse projection on query cells with automatic var_names alignment
adata_query = transform_anndata(model, adata_query)
markers = get_program_markers(adata_train, n_genes=15)
```

## Benchmark Summary (5 Seeds, 8-Donor CV & 3 External GEO Cohorts)

Full tables across all 23 unified table groups (Tables 1–23) are compiled in [SUMMARY\_TABLES.md](results/SUMMARY_TABLES.md). Below are 5-seed means (seeds 42–46) across the 3 developmental trajectories and all 5 core real datasets (including 5-seed zero-PCA full-2000-HVG geodesic correlation `hvg_geo`), alongside 3-seed stability (`cos_stab`) and GO-DAG collapsed independent biological themes (`ora_theme`, seed 42).

| Scope | Method (Protocol) | `hvg_geo` (Zero-PCA, 5s) ↑ | `knn_pres` ↑ | `geodesic_r` ↑ | `offdiag_cos` ↓ | `ora_theme` ↑ | `cos_stab` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3 Trajectories** | **scManifold-NMF** | 0.770 | 0.499 | 0.816 | 0.125 | 30.3 | **0.996** |
| *(paul15, pancreas,* | cNMF *(Physical / Native)* | 0.673 | 0.378 | 0.719 | 0.355 / 0.290 | 16.7 / 28.7 | 0.972 |
| *bonemarrow)* | scHPF *(Physical / Native)* | 0.683 | 0.364 | 0.728 | 0.327 / 0.218 | 21.3 / 19.7 | 0.841 |
| | scPNMF *(Euclidean core)* | 0.756 | 0.415 | 0.807 | **0.040** | 29.3 | 0.994 |
| | GNMF *(Matched $\beta=0.25$)* | 0.688 | 0.483 | 0.726 | 0.166 | **33.7** | 0.977 |
| | NMF-CD | 0.704 | **0.524** | 0.745 | 0.491 | 32.3 | 0.976 |
| | LDVAE *(Native / Spherical)* | 0.667 / **0.789** | 0.507 / **0.542** | 0.725 / **0.836** | 0.331 | 19.0 | 0.583 |
| *(Reference)* | PCA *(Native / Spherical)* | *0.758 / 0.850* | *0.639 / 0.705* | *0.820 / 0.882* | *0.316* | *—* | *0.999* |
| **All 5 Real** | **scManifold-NMF** | — | 0.426 | **0.790** | 0.097 | 39.4 | 0.960 |
| *(+ kang\_donor,* | cNMF *(Native h\_sc)* | — | 0.287 | 0.669 | 0.230 | 37.6 | **0.983** |
| *pbmc68k)* | GNMF / NMF-CD | — | 0.411 / **0.440** | 0.729 / 0.744 | 0.133 / 0.365 | 40.0 / **40.8** | 0.941 / 0.950 |
| | LDVAE *(Native)* | — | 0.399 | 0.637 | 0.350 | 21.8 | 0.617 |

Key mechanistic and external biological findings (Tables 18–23 in `results/SUMMARY_TABLES.md`):

- **8-donor cross-validation & 3 external raw-UMI cohorts**: On Kang2018 (8 held-out donors), scManifold-NMF achieves the lowest IFN lineage leakage $\eta^2 = 0.077 \pm 0.079$ (AUC `0.989`, zero-PCA HVG geodesic `0.743`; LDVAE leads macro-F1 `0.802` vs `0.744`). On **Pancreas E12.5–E15.5** real embryonic days (GSE132188, zero pseudotime circularity), scManifold-NMF leads all non-negative methods on every metric (`day R^2 = 0.914`, Spearman `0.948`, macro-F1 `0.877`, HVG geodesic `0.790`, crosstalk `0.110`; signed LDVAE reaches `0.940` at `0.352` crosstalk). On **Szabo2019** (GSE126030, 4 donors × 4 organs T-cell activation), scManifold-NMF attains `act_auc = 0.846`, 3-organ $\eta^2 = 0.057$ (4-organ `0.079`, 3.0× lower than LDVAE `0.241`), crosstalk `0.093`, and `62` CollecTRI TFs. On **Haber2017** (GSE92332, mouse-batch holdout intestinal infection), scManifold-NMF ranks #1 across all 7 methods on zero-PCA HVG geodesic (`0.798`) with `infect_auc = 0.884` (`salm_auc = 0.939`) and crosstalk `0.102`.
- **Mechanism isolation & Pareto frontier (Tables 18–21)**: Four-way basal isolation shows `w/o Basal` and `Uniform Ridge` suffer 80% collapse on HK-Sim (and `Uniform Ridge` worsens Kang8 $\eta^2$ on 8/8 donors, $p=0.0078$), while `Free Intercept` over-absorbs 8.5× more real expression and degrades Kang8 HVG geodesic on 8/8 donors ($p=0.0078$). Matched-capacity inductive controls show `NN-MLP-AE` collapses (`J50 = 0.203`, HK-Sim `100%` collapse, Kang8 $\eta^2 = 0.348$) and `Inductive GNMF` still trails by `0.070` geodesic with `100%` HK-Sim collapse. On synthetics, scManifold-NMF achieves both non-negative identifiability (`0.950`) and rotation-invariant subspace recovery (`R^2 = 0.971`, matching PCA `0.973` and ahead of cNMF `0.771`).
- **Scope boundaries (Remark 1 & E3–E6)**: Additive shift non-identifiability ($\widetilde{C} = C - \mathbf{1}_N a^\top$, $\widetilde{b} = b + H^\top a$) and stress tests show the global basal offset holds up to $\text{CV} \le 0.50$ (3× lineage skew) and tracks raw-UMI soup spike-in monotonically, while degrading under extreme cell-specific contamination ($\text{CV} \ge 0.75$) or uniformly constant biological activation (Kang2018 stim-only subset).

## Reproduction Commands

```powershell
# 0. (Optional) Rebuild strict GEO datasets (Kang2018 + 3 external raw-UMI cohorts)
python benchmarks/rebuild_kang2018_donor_strict.py
python benchmarks/build_external_bio_datasets.py

# 1. Run unit tests (MM descent, KKT convergence, O(eps) bound, closed-form b*, CSR & AnnData)
python tests/test_invariants.py

# 2. Run core benchmarks, first-principles audits (E1-E8), P0 isolation, and P1 external validations
python benchmarks/run_benchmarks.py
python benchmarks/run_mechanism_audits.py
python benchmarks/run_rawcount_ambient_audit.py
python benchmarks/run_stats_and_donor_audit.py
python benchmarks/run_isolation_and_fairness_p0.py
python benchmarks/run_external_bio_validation.py
python benchmarks/run_ablations_audits.py
python benchmarks/run_reviewer_audits.py
python benchmarks/run_deep_fairness_audits.py --only-kang-and-twopass
python benchmarks/run_skill_driven_audits.py
python benchmarks/run_case_studies.py

# 3. Render unified conflict-free summary tables (Tables 1-23)
python benchmarks/summarize_results.py
```
