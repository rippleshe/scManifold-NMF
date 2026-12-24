# `scManifold-NMF`

**Inductive Unrolled Proximal-KKT Manifold NMF with Closed-Form Ridge Basal Offset for Single-Cell Transcriptomics.**

`scManifold-NMF` resolves the inductive-reconstruction-background trilemma in single-cell non-negative matrix factorization with **3 core regularization hyperparameters** ($\lambda_{\text{man}}=1.0,\ \beta=0.25,\ \lambda_b=1.0$, plus fixed architecture/optimizer defaults) and **zero PCA supervision**:

1. **Cell Manifold Geometry & Inductive Homotopy ($C$-axis)**: A zero-PCA 2-pass symmetric cell graph regularizes a $T=4$ unrolled proximal-KKT inductive encoder ($W \neq H^\top$) that smoothly interpolates linear projection ($T=0$) and damped NNLS ($T\to\infty$), preserving continuous developmental trajectories and projecting unseen cells or donors in a single forward pass.
2. **Orthogonal Gene Programs ($H$-axis)**: Soft-orthogonal multiplicative dictionary updates cut inter-program crosstalk by 2.3–4$\times$ relative to `cNMF`/`NMF-CD`/`scHPF` (even under native variance-scaled spectra) and achieve top trajectory pathway richness under strict fixed-denominator BH-FDR (`ora_fix = 163.4`).
3. **Zero-Slot Background Isolation ($b$-axis)**: A closed-form ridge-regularized basal offset $b \ge 0$ satisfies the exact algebraic selectivity envelope $b_g \le \bar{x}_g / (1 + \lambda_b r_g^2)$ at every update, unsupervisedly absorbing constitutive housekeeping and ambient RNA without consuming a biological factor slot.

## Repository Structure

```text
scManifold-NMF/
├── src/scmanifold_nmf/          # Core installable package (dense & scipy.sparse support)
│   ├── __init__.py
│   ├── graph.py                 # Zero-PCA 2-pass symmetric kNN graph & spatial dispersion
│   ├── init.py                  # Deterministic NNDSVD initialization
│   └── model.py                 # ProxKKTEncoder, closed-form ridge basal MU, ScManifoldNMF API
├── benchmarks/                  # Self-contained leak-free evaluation & reviewer-audit suite
│   ├── data.py                  # 4 NB synthetic manifolds + 5 core real scRNA-seq datasets
│   ├── baselines.py             # 5 NMF baselines (cNMF, scHPF, scPNMF, GNMF, NMF-CD) + PCA ref
│   ├── metrics.py               # Dual-axis C + H metrics, HK audit, traceable ORA, stability
│   ├── run_benchmarks.py        # Unified 3-seed synthetic & real benchmark runner
│   ├── run_ablations_audits.py  # 4-row ablation, T-depth, K-guide, dual-protocol & CSR timing
│   ├── run_reviewer_audits.py   # 3-hyperparam sensitivity, K+1 fairness & pancreas cell-cycle R^2
│   ├── run_deep_fairness_audits.py # H-axis native-score + fixed-denom BH-FDR, 2-pass & CollecTRI audits
│   ├── run_case_studies.py      # Pancreas E15.5 & Kang2018 quantitative program tables & embeddings
│   └── summarize_results.py     # Generate results/SUMMARY_TABLES.md (mean ± SD)
├── tests/
│   └── test_invariants.py       # Graph symmetry, monotone MU, ridge envelope, sparse & CSR tests
├── data/README.md               # Public dataset accessions, splits & leak-free protocol
├── results/                     # Unified benchmark CSVs, case study tables & SUMMARY_TABLES.md
├── figures/                     # 5 Oxford Bioinformatics 178 mm vector PDF/PNG figures + scripts
├── docs/                        # Math, data protocol & fairness documentation synced to code
├── 核心叙事.md                   # ISMB/ECCB 2027 positioning, 9-page blueprint & transparent bounds
└── pyproject.toml
```

## Quickstart

```python
from scmanifold_nmf import ScManifoldNMF

# Accepts dense numpy arrays or scipy.sparse matrices (e.g., AnnData.X)
model = ScManifoldNMF(
    n_components=10,
    lambda_man=1.0,
    ortho_beta=0.25,
    lambda_b=1.0,
    kkt_steps=4,
    seed=42,
    device="cuda",
).fit(X_train)

C_test = model.transform(X_test)  # single forward pass (dense GPU/CPU or sparse CSR CPU)
H_programs = model.components_    # shape (K, G), row L1-normalized
b_basal = model.basal_offset_     # shape (G,), non-negative constitutive background
```

## Unified Benchmark Highlights (3 Seeds, Strict Train-Only Fits)

All multi-seed benchmark tables (`mean ± SD`) and diagnostic audit tables (Tables `0a–0c` and `1–14`) live in [SUMMARY\_TABLES.md](results/SUMMARY_TABLES.md).

| Scope | Method | HW | `knn_pres` ↑ | `geodesic_r` ↑ | `offdiag_cos` ↓ | `hk_contam_ge4` ↓ | `ora_uniq` ↑ | `cos_stab` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3 Trajectories Mean** | **`scManifold-NMF`** | GPU | 0.4992 | **0.8175** | 0.1243 | 0.33 | **295.9** | **0.9973** |
| *(paul15, pancreas,* | `cNMF` | CPU | 0.3776 | 0.7183 | 0.3576 | 2.33 | 144.7 | 0.9721 |
| *bonemarrow)* | `scHPF` | GPU | 0.3648 | 0.7292 | 0.3208 | 2.44 | 150.1 | 0.8407 |
| | `scPNMF` | GPU | 0.4146 | 0.8069 | **0.0400** | **0.00** | 254.7 | 0.9940 |
| | `GNMF` | GPU | 0.4832 | 0.7261 | 0.1659 | 0.67 | 262.6 | 0.9767 |
| | `NMF-CD` | CPU | **0.5250** | 0.7455 | 0.4910 | 2.00 | 245.2 | 0.9757 |
| *(Unconstrained Ref)* | `PCA` | CPU | *0.6389* | *0.8197* | *0.3158* | *0.00* | *178.1* | *0.9985* |
| **5 Core Real Mean** | **`scManifold-NMF`** | GPU | 0.4265 | **0.7876** | 0.0983 | 0.47 | **295.2** | 0.9413 |
| *(+ kang\_donor, pbmc68k)* | `NMF-CD` / `GNMF` | CPU/GPU | 0.4407 / 0.4107 | 0.7432 / 0.7272 | 0.3641 / 0.1328 | 2.40 / 0.60 | 276.9 / 280.1 | 0.9653 / 0.9439 |

- **PCA-Free Biological & Mechanistic Validation**: On `pancreas` E15.5 OOS cell-cycle prediction, `scManifold-NMF` surpasses even unconstrained `PCA` on all four metrics (`S_score R² = 0.8819` vs `0.8786`, `G2M R² = 0.9335` vs `0.9263`, `S_rho = 0.7524` vs `0.7301`, `G2M_rho = 0.5975` vs `0.5942`). On `kang2018_donor`, it achieves top non-negative `oos_knn_acc = 0.9101`, `IFN AUC = 0.9986`, lineage leakage $\eta^2 = 0.0711$, and non-redundant CollecTRI master-TF recovery (`P1:STAT1`, `P4:RFXAP/RFX5/RFXANK/CIITA`; `tf_dup = 1.38`).
- **Zero-Strawman Dual-Axis Fairness**: Stable across a 16$\times$ sweep (`0.25×–4×`) of all 3 regularization hyperparameters; holds its structural advantage under $K+1$ extra-rank fairness, $C$-axis dual-protocol (`Spherical_L2` vs `Native_Raw`) audits, and $H$-axis dual-protocol audits evaluating `cNMF` native variance-scaled spectra (`h_sc_bar`) and `scHPF` native `gene_score` under strict fixed-denominator $K\times|\text{DB}|$ BH-FDR (Table 12: top 3-trajectory `ora_fix_uniq = 163.4` vs `cNMF Native h_sc 130.9` and `scHPF gene_score 70.3`).
- **Practical Inductive Deployment**: `fit()` materializes dense `float32` training sets for representative atlases, while `transform()` projects unseen cells via native sparse CSR SpMM with no test-time refitting or graph construction (`pbmc68k`: 1M sparse cells in `1.53 s` on 1 CPU thread vs `6.94 s` for `NMF-CD` and `53.08 s` for fixed-$H$ NNLS).

## Reproduction Commands

```powershell
# 1. Verify mathematical & engineering invariants (symmetry, fixed-C monotone MU, sparse fit, CSR)
python tests/test_invariants.py

# 2. Run unified 3-seed synthetic & real benchmarks
python benchmarks/run_benchmarks.py

# 3. Run 4-row ablation, T-depth, K-guide, dual-protocol fairness & CPU CSR timing
python benchmarks/run_ablations_audits.py

# 4. Run 3-hyperparameter sensitivity, K+1 extra-rank fairness & pancreas cell-cycle R^2
python benchmarks/run_reviewer_audits.py

# 5. Run H-axis dual-protocol (native gene scores + fixed-denom BH-FDR), 2-pass graph & CollecTRI audits
python benchmarks/run_deep_fairness_audits.py

# 6. Extract Pancreas & Kang2018 quantitative case study tables & plotting embeddings
python benchmarks/run_case_studies.py

# 7. Render all benchmark & audit summary tables (Tables 0a-0c and 1-14)
python benchmarks/summarize_results.py

# 8. Regenerate all 5 Oxford Bioinformatics (178 mm) publication figures
python figures/Fig1_pareto_dual_axis.py
python figures/Fig2_synthetic_and_cellcycle.py
python figures/Fig3_basal_ablation_kkt.py
python figures/Fig4_sensitivity_and_fairness.py
python figures/Fig5_biological_case_studies.py
```

## Documentation Index

- [ISMB2027\_paper\_core.md](manuscript/ISMB2027_paper_core.md): ISMB/ECCB 2027 简洁中文论文核心稿（英文标题与章节、纯学术表述、对应 Fig. 1–5）
- [核心叙事.md](核心叙事.md): ISMB/ECCB 2027 论文定位、9 页写作结构与图表索引、全套实测与坦诚边界
- [figures/README.md](figures/README.md): 5 张 *Bioinformatics* 178 mm 双栏出版主图清单、脚本与预检状态
- [data/README.md](data/README.md): 5 套真实数据集与 3 套通路库的公开出处及零泄露预处理说明
- [01\_数据协议与评估指标.md](docs/01_数据协议与评估指标.md): 数据协议、双轴评估指标与跨物种 ORA 映射说明
- [02\_主模型数学原理与消融设计.md](docs/02_主模型数学原理与消融设计.md): 零 PCA 对称图、闭式岭本底、固定 $C$ 单调 MU 与近端 KKT 展开推导
- [03\_对比基线与公平性审计.md](docs/03_对比基线与公平性审计.md): 基线口径、3 超参敏感性、$K+1$ 与双口径坐标公平审计
