# ISMB/ECCB 2027 Publication Figures (*Bioinformatics*, 178 mm Double-Column)

All 5 publication figures are generated purely from unified v1.0.0 CSV and NPZ outputs in `../results/` using standalone Matplotlib scripts (`csv` + `numpy` + `matplotlib`, zero external plotting wrappers) and verified via Tavotto against the Oxford *Bioinformatics* profile (`178 mm` double-column width, embedded TrueType `Times New Roman`, 600 dpi PNG previews).

| Figure | Content | Preflight Status (`bioinformatics`, rev 19) |
| :--- | :--- | :--- |
| [Fig1\_pareto\_dual\_axis.pdf](Fig1_pareto_dual_axis.pdf) ([.py](Fig1_pareto_dual_axis.py)) | (a) 3-trajectory ($1-\overline{\lvert\cos\rvert}$ vs $r_{\mathrm{geo}}$) & (b) 5-real ($k$NN preservation vs unique pathways) Pareto frontier (`mean ± SD`, $n=3$ seeds) | Pass (`0 error, 0 warn`) |
| [Fig2\_synthetic\_and\_cellcycle.pdf](Fig2_synthetic_and_cellcycle.pdf) ([.py](Fig2_synthetic_and_cellcycle.py)) | (a–b) 4 NB synthetic manifolds ($r_{\mathrm{geo}}$, $\overline{\cos}$), (c) PCA-free pancreas cell-cycle OOS $R^2$, & (d) Kang2018 cross-donor IFN decoupling (`mean ± SD`, $n=3$ seeds) | Pass (`0 error, 0 warn`) |
| [Fig3\_basal\_ablation\_kkt.pdf](Fig3_basal_ablation_kkt.pdf) ([.py](Fig3_basal_ablation_kkt.py)) | (a) Pancreas basal offset top-12 genes (exocrine ambient vs constitutive/ribo), (b) 4-row structural ablation covering all 4 modules (kNN, Geo, HK-Sim $\overline{\cos}$, crosstalk), & (c) Prox-KKT depth $T$ test-MSE convergence | Pass (`0 error, 1 info warn`: single-fit basal bar) |
| [Fig4\_sensitivity\_and\_fairness.pdf](Fig4_sensitivity_and_fairness.pdf) ([.py](Fig4_sensitivity_and_fairness.py)) | (a) 3-hyperparameter sensitivity (`0.25×–4×`), (b) unsupervised rank $K$ stability guide ($J_{50}$), (c) $K+1$ fairness on `HK-Sim` (`mean ± SD`, $n=3$ seeds), & (d) dual-protocol coordinate audit (`BoneMarrow`) | Pass (`0 error, 1 info warn`: single-seed dual-protocol bar) |
| [Fig5\_biological\_case\_studies.pdf](Fig5_biological_case_studies.pdf) ([.py](Fig5_biological_case_studies.py)) | (a) Pancreas E15.5 OOS learned manifold (DPT pseudotime), (b) Pancreas stage-by-program specificity heatmap, (c) Kang2018 unseen-donor (101 & 107) OOS manifold (`P1` IFN usage), & (d) Kang2018 Ctrl vs IFN-$\beta$ lineage decoupling heatmap | Pass (`0 error, 0 warn`) |

Legacy exploratory plots (`v1`–`v5`) are archived outside version control in `../.archive/figures_legacy/` (and preserved in Git commit `a6a5c8e`).
