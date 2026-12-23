# `scManifold-NMF` (v5)

**Inductive Unrolled Proximal-KKT Manifold NMF with Closed-Form Ridge Basal Offset for Single-Cell Transcriptomics.**

`scManifold-NMF` decomposes single-cell expression profiles into **non-negative, orthogonal gene programs** while **preserving continuous developmental and perturbation manifold geometry** and **automatically isolating constitutive background / ambient RNA** without consuming a latent factor slot.

## What Changed in v5 (First-Principles & Occam's Razor)

Compared to earlier iterations (`v1`–`v4`), `v5` removes heuristics and redundant losses down to **3 global hyperparameters** (`lambda_man=1.0`, `ortho_beta=0.25`, `lambda_b=1.0`):

1. **Zero-PCA 2-Pass Manifold Graph (`graph.py`)**: Constructs a symmetric normalized cell kNN graph directly in expression space without `PCA-30` supervision.
2. **Closed-Form Ridge Basal Offset $b$ (`model.py`)**: Removes the heuristic `q10` quantile clip (`enforce_basal_cap=False`). Initializes $b_g^{(0)} = \bar{x}_g / (1 + \lambda_b r_g^2)$ where $r_g$ is the gene's normalized graph-Laplacian spatial dispersion. By non-negativity of $(\bar{c}H)_g \ge 0$, every MU update strictly satisfies the algebraic envelope:
   $$b_g^{(t+1)} = b_g^{(t)} \frac{\bar{x}_g}{(\bar{c}H)_g + (1 + \lambda_b r_g^2) b_g^{(t)}} \le \frac{\bar{x}_g}{1 + \lambda_b r_g^2}.$$
3. **No `loss_geo` Circularity (`use_geo_loss=False`)**: Removes geodesic-distance matching loss so geodesic correlation (`geodesic_r`) is strictly an independent out-of-sample evaluation metric, cutting training time in half while maintaining or improving `knn_pres` and `ora_uniq`.
4. **Unrolled Proximal-KKT Inductive Encoder (`model.py`)**: $T$-step damped proximal-KKT unrolling projects unseen test cells directly onto the non-negative cone in a single forward pass (supporting fast sparse CSR CPU inference).

## Repository Structure

```text
scManifold-NMF/
├── src/scmanifold_nmf/          # Clean installable Python package (v5)
│   ├── __init__.py
│   ├── graph.py                 # Zero-PCA 2-pass normalized kNN graph & dispersion
│   ├── init.py                  # SPA / NNDSVD initialization
│   └── model.py                 # Closed-form ridge basal MU + Prox-KKT encoder
├── tests/
│   └── test_invariants.py       # Mathematical & engineering invariant unit tests
├── experiments/
│   ├── verify_v5_probe.py       # GPU A/B probe (v4 vs v5, basal & loss_geo checks)
│   ├── run_case_studies.py      # Step 2: Pancreas & Kang2018 biological case studies (Fig 4)
│   ├── schpf_baseline.py        # GPU exact CAVI Gamma-Poisson scHPF baseline
│   ├── run_v5_benchmarks_and_schpf.py   # Step 3.1–3.2: 3-seed NB sim & real benchmarks
│   ├── run_v5_ablations_and_audits.py   # Step 3.3–3.4: 5-row ablation, T-sweep, K-guide, fairness
│   └── summarize_v5_results.py  # Auto-generate reviewer-ready Markdown tables from results_v5/
├── figures/                     # Publication figures (Fig4_v5_case_studies.png/.pdf)
├── results_v5_case_studies/     # Traceable gene program tables & top-20 basal genes
├── results_v5/                  # Step 3 benchmark, ablation, and audit CSVs
├── legacy/                      # Archived early probe scripts
└── docs/                        # Detailed methodology & benchmark documentation
```

## Quickstart

```python
from scmanifold_nmf import build_manifold_graph, fit_scmanifold_nmf, infer_oos

bundle = build_manifold_graph(X_train, k_nbr=15, two_pass=True, compute_geodesics=False, seed=42, device="cuda")
fit = fit_scmanifold_nmf(
    X_train,
    latent_dim=10,
    bundle=bundle,
    lambda_man=1.0,
    ortho_beta=0.25,
    lambda_b=1.0,
    seed=42,
    device="cuda",
)
oos = infer_oos(fit, X_test)  # out-of-sample cell usages: oos["c_bar"]
```

## Verified Key Results (RTX 4050)

### Biological Case Studies (Step 2, Strict OOS Test Splits)
- **Pancreas E15.5 (`K=10`)**: `scManifold-NMF (v5)` achieves `knn_pres=0.5405`, `geodesic_r=0.8752`, `hk4=0`, `ora_uniq=357` (vs `cNMF`: `0.4332 / 0.7275 / 4 / 188`; `scPNMF`: `0.3959 / 0.8733 / 0 / 313`). The basal vector $b$ **unsupervisedly absorbs both exocrine ambient RNA (`Ctrb1, Clps, Pnliprp1`) and ribosomal/constitutive background (`Rps12, Rpl12, Gnas, Ptma, Npm1, Ybx1`)**, allowing clean separation of G2/M (`P3`), S-phase (`P8`), *Neurog3+* (`P2`), Beta (`P4`), Alpha (`P5`), and Epsilon (`P7`).
- **Kang2018 Cross-Donor IFN-$\beta$ (`K=12`, unseen donors 101 & 107)**: `IFN AUC = 0.9986` (#1) and lineage leakage $\eta^2 = 0.0718$ (#1 — nearly 9× cleaner than `cNMF`/`NMF-CD` at `0.6340`, 3.1× cleaner than `scPNMF` at `0.2220`). Cleanly splits pan-lineage Type-I IFN (`P1: ISG15, IFI6, IFIT1/2/3, MX1, OAS1, RSAD2`) from monocyte-specific chemokine response (`P5: CXCL10, CCL8, CCL2, CXCL11, IDO1`).

### Reproducing All Checks & Experiments

```powershell
# 1. Verify mathematical & engineering invariants
python tests/test_invariants.py

# 2. Reproduce Step 2 biological case studies & Fig 4
python experiments/run_case_studies.py

# 3. Reproduce Step 3 benchmarks, scHPF, ablations, T-sweep, K-guide & dual-protocol fairness
python experiments/run_v5_benchmarks_and_schpf.py
python experiments/run_v5_ablations_and_audits.py

# 4. Summarize all results_v5/ CSVs into Markdown tables
python experiments/summarize_v5_results.py
```
