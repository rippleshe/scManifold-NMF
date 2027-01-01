# scManifold-NMF

## IEEE J-BHI experiments

The [current comparison](manuscript/ieee_jbhi/README.md) uses seven frozen baseline families and evaluates scManifold-NMF on the same training and test cells. [Figures](figures/jbhi) and [paired ablations](results/jbhi/paired_ablation.csv) use this protocol. The [reproduction guide](benchmarks/jbhi/README.md) gives the data locations, control provenance and commands.

The projective candidate learns one nonnegative program matrix and a nonnegative expression background. Both projection and reconstruction use the same matrix. See [the method](manuscript/ieee_jbhi/projective.md) and [the paired comparison](figures/jbhi/FigS3_projective.pdf).

```python
from scmanifold_nmf import ProjectiveNMF

model = ProjectiveNMF(n_components=10, seed=42).fit(x_train)
activity = model.transform(x_test)
reconstruction = model.inverse_transform(activity)
```

## Original v2.0 model and earlier evaluation protocol

The following results use the original v2.0 datasets and metrics. Cite the experiment suite alongside each table.


Inductive non-negative matrix factorization with mini-batch spherical probability alignment and basal separation for single-cell transcriptomics.

Manifold-preserving single-cell NMF does not require pre-building a global cell kNN graph. By separating the unit-RMS expression matrix $X \in \mathbb{R}_{\ge 0}^{N \times G}$ into a constitutive basal offset and a spherical foreground program direction, `scManifold-NMF` v2.0 combines four core components under two globally fixed regularization weights ($\lambda = 0.15,\;\beta = 0.05$) alongside fixed design parameters ($T = 4,\;\gamma = 0.25,\;\tau = 20,\;B = 1024$, and unsupervised rank $K$), without pre-built kNN graphs, warmup schedules, or manual row renormalization:

$$\mathcal{L}(W, H, b) = \frac{1}{2NG}\lVert C(W; H, b) H + \mathbf{1}_N b^\top - X \rVert_F^2 + \lambda\, D_{\mathrm{KL}}\!\bigl(P_{\mathrm{vMF}}(\hat{X}) \,\|\, Q_{\mathrm{vMF}}(U)\bigr) + \frac{\beta}{4K}\lVert H H^\top - I_K \rVert_F^2 + \frac{1}{2G}\sum_{g=1}^{G} r_g^2 b_g^2$$

1. **Additive Foreground + Basal Decomposition**: $X \approx CH + \mathbf{1}_N b^\top$ ($C, H, b \ge 0$), separating constitutive baseline transcripts from dynamic cell-state programs in variance-stabilized log-expression space.
2. **Differentiable 4-Step Prox-KKT Inductive Encoder**: $C^{(0)} = \max(XW, \varepsilon)$ ($W \neq H^\top$) refined by $T = 4$ proximal multiplicative steps ($\gamma = 0.25$). For fixed $(W, H, b)$, the inner update converges globally to the unique KKT minimizer $c_i^*$ with an explicit non-asymptotic clamping bound $\lVert c_{i,\varepsilon}^* - c_i^* \rVert_2 \le (\sqrt{K} + \lVert Q\mathbf{1}_K\rVert_2 / \gamma)\varepsilon = O(\varepsilon)$, and projects unseen cells in a single forward pass without test-time kNN graphs.
3. **Mini-Batch Spherical vMF-KL (No Global kNN Graph)**: Computes dense pairwise cosine similarities within each mini-batch and aligns conditional von Mises–Fisher probabilities $P_{j|i} = \operatorname{softmax}_{j\neq i}(\tau\,\hat{x}_i^\top \hat{x}_j)$ and $Q_{j|i} = \operatorname{softmax}_{j\neq i}(\tau\,u_i^\top u_j)$ ($\tau = 20$) directly on unit spheres, avoiding pre-built global kNN graphs, kernel bandwidths, and PCA priors.
4. **Soft-Orthogonal Dictionary & Dispersion-Weighted Basal Update**: A quadratic soft-orthogonality penalty $\frac{\beta}{4K}\lVert HH^\top - I_K \rVert_F^2$ discourages program overlap while pulling row norms toward unit scale, paired with the auxiliary one-step closed-form ridge basal update $b_g^\star(C, H) = [\bar{x}_g - (\bar{c}H)_g]_+ / (1 + r_g^2)$ weighted by direct relative dispersion $r_g = \operatorname{CV}(X_{:,g}) / \operatorname{median}_j \operatorname{CV}(X_{:,j})$ (optimal for the fixed-$(C, H)$ auxiliary subproblem rather than an exact block minimizer of the composite end-to-end objective).

## Repository Layout

```text
scManifold-NMF/
├── src/scmanifold_nmf/          # Core v2.0 package (no global kNN graph module, NumPy/CSR/AnnData)
│   ├── __init__.py
│   ├── init.py                  # Deterministic Boutsidis NNDSVDa initialization
│   ├── model.py                 # ProxKKTEncoder, spherical_vmf_kl, soft-orthogonal H & auxiliary b*, ScManifoldNMF API
│   └── anndata_io.py            # AnnData/Scanpy adapter with var_names alignment and scale checks
├── benchmarks/                  # Reproducible benchmark, isolation, and external-cohort scripts
│   ├── rebuild_kang2018_donor_strict.py # Donor-first GEO GSE96583 HVG builder
│   ├── build_external_bio_datasets.py   # Official GEO raw-UMI builders (Szabo2019, Haber2017, Pancreas E12.5-E15.5)
│   ├── data.py / baselines.py / metrics.py # Data loaders, 7 external baselines, and evaluation metrics
│   ├── run_benchmarks.py        # Core 4 synthetic + 5 real benchmarks
│   ├── run_mechanism_audits.py  # E1-E5: 10-seed ablations, fixed-decoder E1a, closed-form vs MU, E3-E5 boundaries
│   ├── run_rawcount_ambient_audit.py # E6: Raw-UMI soup spike-in & real basal decomposition
│   ├── run_stats_and_donor_audit.py  # E7-E8: 5-seed extension, 8-donor CV, and 5-seed rank-K guide
│   ├── run_isolation_and_fairness_p0.py # P0: 4-way basal, NN-AE/MLP-AE/Ind. GNMF, 5-seed Pareto, subspace & HVG
│   ├── run_external_bio_validation.py   # P1: Szabo2019, Haber2017, and Pancreas E12.5-E15.5 validations
│   ├── run_v21_eval_audit.py            # v2.1 unified 5-seed HVG/Trust/pooled-ORA/J20-50-100/stratified-CI/marker-Tau audit
│   ├── run_ablations_audits.py / run_reviewer_audits.py / run_deep_fairness_audits.py / run_skill_driven_audits.py
│   ├── run_case_studies.py / export_viz_cache.py # Biological case studies & UMAP/H visualization cache
│   └── summarize_results.py     # Renders docs/05_全量实验结果汇总.md (Unified Tables 1-23)
├── tests/
│   └── test_invariants.py       # Unit tests for MM descent, KKT convergence, O(eps) bound, vMF-KL, soft-ortho H, b*, AnnData
├── data/                        # Local dataset caches (only README.md tracked in Git)
│   ├── README.md                # Dataset provenance, split protocols, and pathway libraries
│   └── paul15 / pancreas / bonemarrow / kang2018_donor_strict / pbmc68k / szabo2019_tcell / haber2017_salmhelm / pancreas_e12_e15 / priors
├── results/                     # Machine-readable benchmark CSV / JSON / NPZ outputs only
│   ├── v21_*.csv                # Unified 5-seed real/synth/bio/marker/e12 & 10-seed ablation pooled-ORA CSVs
│   ├── *.csv                    # E1-E8 mechanism/donor audits, P0 isolation, and P1 external cohorts
│   └── case_studies/            # Program marker tables, CollecTRI TFs, and UMAP/H viz cache (.npz)
├── figures/                     # Publication-grade 178 mm vector figures (.py / .pdf / .png)
│   ├── Fig1–Fig4_*              # Main figures (overview, OOS UMAPs, block-diagonal H & b*, bio waves)
│   ├── FigS1–FigS5_*            # Supplementary figures (sensitivity, fairness, UMAPs, E3-E6 bounds, Pareto & P0/P1)
│   └── README.md
├── manuscript/                  # Submission drafts, official Bioinformatics LaTeX, and manifests
│   ├── bioinformatics_zh/       # Oxford Bioinformatics template (main.tex/pdf <=9pp, supplement.tex/pdf, .bib, compile.ps1)
│   ├── ISMB2027_paper_core.md   # Synchronized Chinese Markdown manuscript core
│   ├── frontier_nmf.md          # Related-work comparison notes
│   └── source_manifest.json / consistency_manifest.json
├── docs/                        # Chinese technical docs (01 data/splits, 02 math, 03 baselines, 04 metrics/lit, 05 tables 1-23)
├── 核心叙事.md                   # Concise Chinese thesis outline and key result summary
└── pyproject.toml / LICENSE
```

## Quickstart

### NumPy and SciPy Sparse Interface

```python
from scmanifold_nmf import ScManifoldNMF

model = ScManifoldNMF(
    n_components=10,
    lambda_geo=0.15,
    ortho_beta=0.05,
    basal_mode="closed_form",  # auxiliary 1-step ridge update b*(C, H); or "mu" / "none"
    seed=42,
    device="cuda",
).fit(X_train)

C_test = model.transform(X_test)  # inductive forward pass without test kNN graph (dense or CSR)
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

# Inductive projection on query cells with automatic var_names alignment
adata_query = transform_anndata(model, adata_query)
markers = get_program_markers(adata_train, n_genes=15)
```

## Benchmark Summary (Uniform 5 Seeds, 4-Fold 8-Donor CV & 3 External GEO Cohorts)

Full tables across all 23 unified table groups (Tables 1–23) are compiled in [05\_全量实验结果汇总.md](docs/05_全量实验结果汇总.md), with formal metric definitions and primary literature traceability in [04\_双轴评估指标体系与文献溯源.md](docs/04_双轴评估指标体系与文献溯源.md). All columns below are uniform 5-seed means (seeds `42–46`; ORA themes use pooled fixed-denominator BH-FDR across GO-BP, Reactome, and Hallmark with `OR >= 2.0` and Enrichment Map overlap collapse `>= 0.50`). Because `scManifold-NMF` optimizes mini-batch spherical cosine similarity directly in the 2,000-HVG space, full-HVG and cosine-PCA geodesic correlations benefit from objective-metric alignment; independent biological tasks (real embryonic days, mouse-batch infection, cross-donor perturbation decoupling, and continuous marker/regulon specificity) provide stronger validation.

| Scope | Method (Protocol) | `hvg_geo` (Zero-PCA) ↑ | `hvg_trust` ↑ | `knn_pres` ↑ | `geodesic_r` ↑ | `offdiag_cos` ↓ | `ora_theme` (`cov`) ↑ | `5s J50 / cos` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3 Trajectories** | **scManifold-NMF** | 0.784 | 0.940 | 0.497 | 0.825 | 0.093 | 29.7 (90.2%) | 0.942 / 0.990 |
| *(paul15, pancreas,* | cNMF *(Physical / Native)* | 0.673 | 0.922 | 0.378 | 0.719 | 0.355 / 0.290 | 15.9 (91.7%) / 28.9 | 0.954 / 0.981 |
| *bonemarrow)* | scHPF *(Physical / Native)* | 0.683 | 0.921 | 0.361 | 0.728 | 0.323 / 0.211 | 20.4 (93.2%) / 19.1 | 0.655 / 0.866 |
| | scPNMF *(Euclidean core)* | 0.756 | 0.928 | 0.415 | 0.807 | **0.040** | 27.1 (85.6%) | 0.954 / **0.993** |
| | GNMF *(Matched graph)* | 0.688 | 0.937 | 0.483 | 0.726 | 0.166 | 31.1 (94.5%) | **0.956** / 0.986 |
| | NMF-CD | 0.704 | 0.942 | 0.524 | 0.745 | 0.491 | **34.1 (97.2%)** | 0.906 / 0.981 |
| | LDVAE *(Native / Spherical)* | 0.667 / **0.789** | 0.942 / **0.949** | 0.507 / **0.538** | 0.725 / **0.833** | 0.331 | 17.1 (69.9%) | 0.167 / 0.587 |
| *(Reference)* | PCA *(Native / Spherical)* | *0.758 / 0.850* | *0.949 / 0.959* | *0.639 / 0.706* | *0.820 / 0.882* | *0.316* | *—* | *0.972 / 0.998* |
| **All 5 Real** | **scManifold-NMF** | **0.761** | 0.939 | 0.422 | **0.798** | 0.073 | 39.2 (93.1%) | 0.871 / 0.947 |
| *(+ kang\_donor,* | cNMF *(Physical / Native)* | 0.645 | 0.902 | 0.287 | 0.669 | 0.387 / 0.230 | 36.9 (95.0%) / 38.4 | **0.964 / 0.986** |
| *pbmc68k)* | scPNMF *(Euclidean core)* | 0.734 | 0.930 | 0.367 | 0.779 | **0.030** | 35.6 (83.7%) | 0.871 / 0.945 |
| | GNMF / NMF-CD | 0.698 / 0.714 | 0.936 / 0.940 | 0.411 / **0.440** | 0.729 / 0.744 | 0.133 / 0.365 | 40.0 / **43.4 (98.3%)** | 0.887 / 0.885 |
| | LDVAE *(Native / Spherical)* | 0.609 / 0.711 | 0.933 / **0.941** | 0.399 / 0.425 | 0.637 / 0.754 | 0.350 | 20.8 (69.0%) | 0.181 / 0.616 |

Key empirical highlights (Tables 1–23 in `docs/05_全量实验结果汇总.md`):

- **External raw-UMI cohorts & 4-fold 8-donor CV**: On **Pancreas E12.5–E15.5** real embryonic days (GSE132188), scManifold-NMF leads all non-negative methods on both 15-NN (`day R^2 = 0.928`, stratified 95% CI `[0.920, 0.934]`, Spearman `0.953`, MAE `0.175`, macro-F1 `0.890`) and train-fitted linear RidgeCV probes (`ridge R^2 = 0.855`), with top HVG geodesic (`0.842`, Spearman `0.792`), top non-negative HVG Trustworthiness (`0.978`), and low crosstalk (`0.098`; signed LDVAE reaches `15-NN R^2 = 0.940` / `RidgeCV 0.891` at `0.352` crosstalk). On **Haber2017** (GSE92332, mouse-batch holdout), scManifold-NMF achieves the highest infection AUC (`0.908`, `salm_auc = 0.951`) and HVG geodesic (`0.794`, `offdiag = 0.088`). On **Szabo2019** (GSE126030, 4 donors × 4 organs T-cell activation), scManifold-NMF attains `act_auc = 0.834`, 3-organ $\eta^2 = 0.046$ (`4.0×` lower than LDVAE `0.184`), `offdiag = 0.080`, and the lowest CollecTRI TF redundancy (`39` TFs, redundancy `1.08`). On **Kang2018** 4-fold leave-two-donors-out CV (8 held-out donors; note within-fold model sharing and cross-fold training overlap make donor-level $p$/$q$ values descriptive fold-aggregated statistics), scManifold-NMF attains the lowest IFN lineage variance $\eta^2 = 0.089 \pm 0.075$ (`AUC = 0.988`) and highest non-negative macro-F1 (`0.769`; signed LDVAE `0.802`).
- **Continuous synthetic & marker specificity**: Across 4 NB synthetic manifolds (5 seeds, zero dead factors across all methods), scManifold-NMF achieves `Cos_mean = 0.948`, `Cos_min = 0.852`, zero-leakage `Subspace R^2 = 0.970`, and the highest strict-threshold recovery rate at $\tau \ge 0.90$ (`90%` vs NMF-CD `75%`, scHPF `55%`, cNMF `50%`). Across 5 seeds on Pancreas canonical markers, scManifold-NMF leads all methods in dominant program share (`0.870`) and Yanai $\tau$ (`0.973`, vs LDVAE `0.471 / 0.842`).
- **10-seed ablation necessity & matched controls**: Dropping any component degrades its target dimension—removing vMF-KL drops PCA geodesic by `0.077` (`HVG geo` by `0.080`), removing Prox-KKT (`T=0`) drops kNN by `0.049`, pooled ORA themes from `29.5` to `23.7`, high-HK `Cos_min` to `0.667`, and raises Kang8 $\eta^2$ `2.35×`; removing proximal anchoring ($\gamma=0$) drops geodesic by `0.038` and program coverage to `85.0%`; removing soft-orthogonality increases crosstalk by `77%`; and removing basal $b^\star$ drops high-HK `Cos_min` from `0.932` to `0.331` and raises Kang8 $\eta^2$ to `0.165`.
- **Scope boundaries (Remark 1 & E3–E6)**: The shared basal offset shows `0%` collapse across uniform background up to $\alpha = 50\%$ and heterogeneous contamination up to $\text{CV} \le 0.50$, while degrading under strong cell-specific contamination ($\text{CV} \ge 0.75$ or `10×` lineage skew) or uniformly constant biological activation (Kang2018 stim-only subset).

## Reproduction Commands

```powershell
# 0. (Optional) Rebuild strict GEO datasets (Kang2018 + 3 external raw-UMI cohorts)
python benchmarks/rebuild_kang2018_donor_strict.py
python benchmarks/build_external_bio_datasets.py

# 1. Run unit tests (MM descent, KKT convergence, O(eps) bound, vMF-KL, soft-ortho H, b*, AnnData)
python tests/test_invariants.py

# 2. Run core benchmarks, ablations (E1-E8), P0 isolation, P1 external validations, and v2.1 unified 5-seed audit
python benchmarks/run_benchmarks.py
python benchmarks/run_mechanism_audits.py
python benchmarks/run_rawcount_ambient_audit.py
python benchmarks/run_stats_and_donor_audit.py
python benchmarks/run_isolation_and_fairness_p0.py
python benchmarks/run_external_bio_validation.py
python benchmarks/run_v21_eval_audit.py --stage all

# 3. Render unified conflict-free summary tables (docs/05_全量实验结果汇总.md, Tables 1-23)
python benchmarks/summarize_results.py
```
