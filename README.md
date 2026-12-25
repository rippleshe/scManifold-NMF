# scManifold-NMF

Inductive non-negative matrix factorization with unrolled proximal-KKT encoding and a spatial-dispersion ridge basal offset for single-cell transcriptomics.

scManifold-NMF jointly learns low-dimensional cell manifolds and low-crosstalk gene programs without PCA supervision, using three globally fixed regularization weights ($\lambda_{\text{man}}=1.0$, $\beta=0.25$, $\lambda_b=1.0$):

1. **Zero-PCA 2-pass cell graph and proximal-KKT encoder**: A self-denoised symmetric kNN graph regularizes a 4-step unrolled multiplicative encoder ($W \neq H^\top$), decoupling encoding geometry from dictionary reconstruction while enabling single-pass sparse projection on unseen cells. For fixed $(W, H, b)$ and $\gamma > 0$, the inner multiplicative map is monotonically non-increasing and provably converges from positive initialization to the unique KKT minimizer of the strongly convex proximal NNLS subproblem.
2. **Spatial-dispersion exact closed-form ridge basal offset**: Operating in $\log(1+\text{CP10K})$ representation space, a non-negative constitutive baseline offset $b \ge 0$ is solved in one exact closed-form step $b_g^{\star}(C, H) = [\bar{x}_g - (\bar{c}H)_g]_+ / (1 + \lambda_b r_g^2)$ (`basal_mode="closed_form"`, default), satisfying the exact algebraic envelope $b_g^{\star} \le \bar{x}_g / (1 + \lambda_b r_g^2)$ while setting 85%–91% of dynamic foreground genes identically to zero (damped multiplicative option `basal_mode="mu"` retained for ablation parity; legacy MU-default state archived at Git tag `v1.0-mu-default`).
3. **Soft-orthogonal dictionary updates and AnnData support**: Multiplicative updates suppress inter-program overlap while maintaining one-to-one marker specificity, packaged with a native AnnData/Scanpy interface.

## Repository Layout

```text
scManifold-NMF/
├── src/scmanifold_nmf/          # Core package (NumPy, SciPy sparse, and AnnData APIs)
│   ├── __init__.py
│   ├── graph.py                 # Zero-PCA 2-pass symmetric kNN graph and spatial dispersion
│   ├── init.py                  # Deterministic NNDSVD initialization
│   ├── model.py                 # ProxKKTEncoder, alternating (H, b) updates (mu/closed_form), ScManifoldNMF API
│   └── anndata_io.py            # AnnData/Scanpy adapter with gene alignment and scale checks
├── benchmarks/                  # Reproducible benchmark, mechanism, raw-count, and donor-CV scripts
│   ├── rebuild_kang2018_donor_strict.py # Donor-first GEO GSE96583 HVG builder
│   ├── data.py                  # 4 NB synthetic manifolds and 5 public real datasets
│   ├── baselines.py             # cNMF, scHPF, scPNMF, GNMF, NMF-CD, LDVAE, and PCA
│   ├── metrics.py               # Geometry, pathway themes, CollecTRI TF, and block-bootstrap stats
│   ├── run_benchmarks.py        # Core synthetic and real benchmarks
│   ├── run_mechanism_audits.py  # E1-E5: 10-seed Prox-KKT vs NNLS, closed-form vs MU b, alpha/het/low-disp tests
│   ├── run_rawcount_ambient_audit.py # E6: Physical raw-UMI soup spike-in & real basal decomposition
│   ├── run_stats_and_donor_audit.py  # E7-E8: 5-seed extension, zero-PCA HVG geo, 8-donor CV, 5-seed rank-K guide
│   ├── run_ablations_audits.py  # KKT depth T, coordinate checks, and legacy ablations
│   ├── run_reviewer_audits.py   # Hyperparameter sweeps and K+1 rank checks
│   ├── run_deep_fairness_audits.py # 2-pass graph check, Kang multi-scale check, scPNMF init
│   ├── run_skill_driven_audits.py  # Secondary constants, 2x2 ref matrix, 400-ep LDVAE, GNMF isolation
│   ├── run_case_studies.py      # Pancreas E15.5 and Kang2018 gene-program tables
│   ├── export_viz_cache.py      # Multi-method OOS UMAP, dictionary H, and basal offset cache
│   └── summarize_results.py     # Renders results/SUMMARY_TABLES.md (Unified Tables 1-17)
├── tests/
│   └── test_invariants.py       # Unit tests for MM descent bound, KKT convergence, closed-form b*, CSR & AnnData
├── data/                        # Local dataset caches (only README.md tracked in Git)
│   ├── README.md                # Dataset provenance, splits, and pathway libraries
│   └── paul15 / pancreas / bonemarrow / kang2018_donor_strict / pbmc68k / priors
├── results/                     # Benchmark CSV outputs and unified summary
│   ├── SUMMARY_TABLES.md        # All 17 unified summary tables (Tables 1-17)
│   ├── *.csv                    # 5-seed benchmarks, 10-seed ablations, E1-E8, and sensitivity sweeps
│   └── case_studies/            # Program marker tables, CollecTRI TFs, and UMAP/H viz cache (.npz)
├── figures/                     # Publication-grade 178 mm vector figures (.py / .pdf / .png)
│   ├── Fig1–Fig4_*              # Main figures (overview, OOS UMAPs, block-diagonal H & b*, bio waves)
│   ├── FigS1–FigS4_*            # Supplementary figures (sensitivity, fairness, full UMAPs, E3-E6 bounds)
│   └── README.md / tavotto_registry.json
├── manuscript/                  # Submission drafts, official Bioinformatics LaTeX, and manifests
│   ├── bioinformatics_zh/       # Oxford Bioinformatics template (main.tex/pdf, supplement.tex/pdf, .bib, compile.ps1)
│   ├── ISMB2027_paper_core.md   # Synchronized Chinese Markdown manuscript core
│   ├── frontier_nmf.md          # Related-work comparison notes
│   └── source_manifest.json / consistency_manifest.json
├── docs/                        # Chinese technical notes (01 data/metrics, 02 math/proofs, 03 baselines)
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
    basal_mode="closed_form", # default exact 1-step ridge minimizer b*(C, H); or "mu" for damped MU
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

## Benchmark Summary (5 Seeds & 8-Donor Stratified CV)

Full tables across all 17 unified table groups (Tables 1–17) are compiled in [SUMMARY\_TABLES.md](results/SUMMARY_TABLES.md). Below are 5-seed means (seeds 42–46) across the 3 developmental trajectories and all 5 real datasets, alongside 3-seed stability (`cos_stab`, seeds 42–44; 10-seed ablation stability in Table 6a), zero-PCA full-2000-HVG geodesic correlation (`hvg_geo`, seed 42), and GO-DAG collapsed independent biological themes (`ora_theme`, seed 42).

| Scope | Method (Protocol) | `hvg_geo` (Zero-PCA) ↑ | `knn_pres` ↑ | `geodesic_r` ↑ | `offdiag_cos` ↓ | `ora_theme` ↑ | `cos_stab` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3 Trajectories** | **scManifold-NMF** | 0.770 | 0.499 | 0.816 | 0.125 | 30.3 | **0.996** |
| *(paul15, pancreas,* | cNMF *(Physical / Native)* | 0.674 | 0.378 | 0.719 | 0.355 / 0.290 | 16.7 / 28.7 | 0.972 |
| *bonemarrow)* | scHPF *(Physical / Native)* | 0.681 | 0.364 | 0.728 | 0.327 / 0.218 | 21.3 / 19.7 | 0.841 |
| | scPNMF *(Euclidean core)* | 0.756 | 0.415 | 0.807 | **0.040** | 29.3 | 0.994 |
| | GNMF *(Matched $\beta=0.25$)* | 0.688 | 0.483 | 0.726 | 0.166 | **33.7** | 0.977 |
| | NMF-CD | 0.706 | **0.524** | 0.745 | 0.491 | 32.3 | 0.976 |
| | LDVAE *(Native / Spherical)* | 0.665 / **0.793** | 0.507 / **0.542** | 0.725 / **0.836** | 0.331 | 19.0 | 0.583 |
| *(Reference)* | PCA *(Native / Spherical)* | *0.758 / 0.850* | *0.639 / 0.705* | *0.820 / 0.882* | *0.316* | *—* | *0.999* |
| **All 5 Real** | **scManifold-NMF** | — | 0.426 | **0.790** | 0.097 | 39.4 | 0.960 |
| *(+ kang\_donor,* | cNMF *(Native h\_sc)* | — | 0.287 | 0.669 | 0.230 | 37.6 | **0.983** |
| *pbmc68k)* | GNMF / NMF-CD | — | 0.411 / **0.440** | 0.729 / 0.744 | 0.133 / 0.365 | 40.0 / **40.8** | 0.941 / 0.950 |
| | LDVAE *(Native)* | — | 0.399 | 0.637 | 0.350 | 21.8 | 0.617 |

Key mechanistic and biological findings (detailed in `results/SUMMARY_TABLES.md`):

- **8-donor cross-validation (E8)**: Across all 8 held-out donors in Kang2018 (4-fold leave-two-donors-out with strict train-donor HVG selection per fold), scManifold-NMF achieves the lowest IFN lineage leakage $\eta^2 = 0.077 \pm 0.079$ (donor block-bootstrap 95% CI `[0.039, 0.135]`, paired Wilcoxon $p = 0.0078$ vs LDVAE `0.331`, scHPF `0.416`, NMF-CD `0.628`; $p = 0.0156$ vs cNMF `0.118` & scPNMF `0.174`; GNMF `0.398`) with mean IFN AUC `0.989` and zero-PCA HVG geodesic `0.743`, while LDVAE leads on cell-type macro-F1 (`0.802` vs `0.744`).
- **Mechanism disentanglement & closed-form basal parity (E1–E2, 10 seeds)**: Fixed-decoder and end-to-end 10-seed controls separate global manifold geometry (driven by $W + \lambda_{\text{man}}$) from local geometry and reconstruction recovery (driven by 4-step proximal KKT unrolling over linear $T=0$ and ordinary NNLS). The default exact closed-form ridge update (`basal_mode="closed_form"`) matches multiplicative updates (`cos >= 0.998`) while zeroing 84.8%–90.9% of foreground genes directly.
- **Scope boundaries (E3–E6)**: The global basal offset protects foreground programs under uniform and moderately heterogeneous contamination ($\text{CV} \le 0.50$, up to 3x lineage skew) and tracks physical raw-UMI soup spike-in monotonically, while honestly breaking down under extreme cell-specific contamination variance ($\text{CV} \ge 0.75\text{–}1.00$) or when a real biological program is uniformly constant across 100% of sampled cells (demonstrated on Kang2018 stim-only cells).

## Reproduction Commands

```powershell
# 0. (Optional) Rebuild donor-first Kang2018 dataset from NCBI GEO GSE96583
python benchmarks/rebuild_kang2018_donor_strict.py

# 1. Run unit tests (MM descent bound, KKT convergence, closed-form b*, CSR parity, AnnData API)
python tests/test_invariants.py

# 2. Run core benchmarks and first-principles audits (E1-E8)
python benchmarks/run_benchmarks.py
python benchmarks/run_mechanism_audits.py
python benchmarks/run_rawcount_ambient_audit.py
python benchmarks/run_stats_and_donor_audit.py
python benchmarks/run_ablations_audits.py
python benchmarks/run_reviewer_audits.py
python benchmarks/run_deep_fairness_audits.py --only-kang-and-twopass
python benchmarks/run_skill_driven_audits.py
python benchmarks/run_case_studies.py

# 3. Render unified conflict-free summary tables (Tables 1-17)
python benchmarks/summarize_results.py
```
