# ISMB/ECCB 2027 Publication Figures (*Bioinformatics*, 178 mm Double-Column)

All 4 main figures are generated purely from unified v1.0.0 CSV outputs in `../results/` using standalone Matplotlib scripts (`csv` + `numpy` + `matplotlib`, zero external plotting wrappers) and verified via Tavotto against the Oxford *Bioinformatics* profile (`178 mm` double-column width, embedded TrueType `Times New Roman`, 600 dpi PNG previews).

| Figure | Content | Preflight Status (`bioinformatics`, rev 19) |
| :--- | :--- | :--- |
| [Fig1\_pareto\_dual\_axis.pdf](Fig1_pareto_dual_axis.pdf) ([.py](Fig1_pareto_dual_axis.py)) | 3-trajectory ($1-\text{offdiag\_cos}$ vs `geodesic_r`) & 5-real (`knn_pres` vs `ora_uniq`) Pareto frontier (`mean ± SD`, $n=3$ seeds) | Pass (`0 error, 0 warn`) |
| [Fig2\_synthetic\_and\_cellcycle.pdf](Fig2_synthetic_and_cellcycle.pdf) ([.py](Fig2_synthetic_and_cellcycle.py)) | 4 NB synthetic manifolds (`geodesic_r`, `cos_mean`), PCA-free pancreas cell-cycle OOS $R^2$, & Kang2018 cross-donor IFN decoupling (`mean ± SD`, $n=3$ seeds) | Pass (`0 error, 0 warn`) |
| [Fig3\_basal\_ablation\_kkt.pdf](Fig3_basal_ablation_kkt.pdf) ([.py](Fig3_basal_ablation_kkt.py)) | Pancreas basal offset top-12 genes (exocrine ambient vs constitutive/ribo), 4-row structural ablation, & Prox-KKT depth $T$ test-MSE convergence | Pass (`0 error, 1 info warn`: single-fit basal bar) |
| [Fig4\_sensitivity\_and\_fairness.pdf](Fig4_sensitivity_and_fairness.pdf) ([.py](Fig4_sensitivity_and_fairness.py)) | 3-hyperparameter sensitivity (`0.25×–4×`), unsupervised rank $K$ `j50` guide, $K+1$ fairness (`HK-Sim`), & dual-protocol coordinate audit (`BoneMarrow`) | Pass (`0 error, 1 info warn`: summary bars) |

Legacy exploratory plots (`v1`–`v5`) are archived outside version control in `../.archive/figures_legacy/` (and preserved in Git commit `a6a5c8e`).
