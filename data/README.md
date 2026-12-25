# Public Dataset Provenance & Leak-Free Preprocessing Protocol

All 5 core real single-cell benchmarks, 3 independent external raw-UMI GEO cohorts, and 4 prior annotation libraries used in `benchmarks/` originate from public peer-reviewed studies and repositories:

1. **Strict Train-Only Feature Selection Across All 5 Datasets (Zero HVG Leakage)**: For every real dataset (`paul15`, `pancreas`, `bonemarrow`, `kang2018_donor`, `pbmc68k`), cells are split into `train / validation / test` prior to gene filtering (`min_cells=3`) and highly variable gene selection (`seurat_v3`, top `G = 2,000` HVGs fitted strictly on `train` cells). In particular, `kang2018_donor` is rebuilt directly from official NCBI GEO `GSE96583` `batch2` raw count matrices (`GSM2560248` control + `GSM2560249` IFN-$\beta$ stimulated, `35,635` genes, `24,673` singlets) via `benchmarks/rebuild_kang2018_donor_strict.py` into `data/kang2018_donor_strict/` (with SHA-256 provenance recorded in `manifest.json`), executing donor-first splitting (`train` donors `1015, 1016, 1244, 1256, 1488`; `val` donor `1039`; `test` donors `101, 107`) before gene filtering and HVG selection strictly on the 5 training donors (`1,586/2,000` overlap with the legacy random-split HVG list). All 8 compared methods share identical `2,000` features with zero parameters or feature statistics learned from held-out cells.
2. **Matched Input Scales**: Raw UMI counts are preserved in `adata.layers["counts"]` for count-native baselines (`cNMF`, `scHPF`, and `LDVAE` / `LinearSCVI` with negative binomial likelihood), while library-normalized `log1p(CP10K)` expression is stored in `adata.X` for log-scale models (`scManifold-NMF`, `scPNMF`, `GNMF`, `NMF-CD`, `PCA`).

## 1. Real Single-Cell Datasets

| Directory | Public Source & Accession | Organism / Tissue | Cells (`train / val / test`) | Rank $K$ | Split & Biological Ground Truth |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `paul15/` | Paul et al., *Cell* 2015 (`scanpy.datasets.paul15`) | Mouse myeloid/erythroid hematopoiesis | `1,910 / 272 / 548` | `12` | Stratified 70/10/20; Scanpy DPT pseudotime |
| `pancreas/` | Bastidas-Ponce et al., *Development* 2019 (`scVelo` `endocrinogenesis_day15.h5ad`) | Mouse E15.5 pancreas endocrinogenesis | `2,586 / 369 / 741` | `10` | Stratified 70/10/20; DPT pseudotime + author `S_score` / `G2M_score` |
| `bonemarrow/` | Setty et al., *Nature Biotech* 2019 (Palantir CD34+ rep1) | Human CD34+ bone marrow hematopoiesis | `4,047 / 577 / 1,156` | `12` | Stratified 70/10/20; author `palantir_pseudotime` & `palantir_diff_potential` |
| `kang2018_donor_strict/` | Kang et al., *Nature Biotech* 2018 (NCBI GEO `GSE96583`, `GSM2560248`/`GSM2560249`, batch2 singlets) | Human PBMC Ctrl vs IFN-$\beta$ stimulation | `20,505 / 1,102 / 3,066` (plus 4-fold 8-donor CV) | `12` | Donor-first zero-leakage holdout (`val` 1039; `test` 101, 107) and 4-fold leave-two-donors-out CV across all 8 donors |
| `pbmc68k/` | Zheng et al., *Nature Comm* 2017 (10x Genomics Fresh 68k PBMC, Donor A) | Human peripheral blood mononuclear cells | `15,000 / 3,579 / 50,000` | `16` | Fixed 15k train / 50k test; immune cell types and CollecTRI TFs |
| `szabo2019_tcell/` | Szabo et al., *Nature Comm* 2019 (NCBI GEO `GSE126030`) | Human T cells across 4 donors × 4 organs (Lung, BM, LN, Blood) × resting/anti-CD3/CD28 | `28,790` (2-fold cross-donor CV) | `12` | Donor-first 2-fold CV (train-only Seurat v3 HVGs per fold); activation, organ identity, and CollecTRI TFs |
| `haber2017_salmhelm/` | Haber et al., *Nature* 2017 (NCBI GEO `GSE92332_SalmHelm`) | Mouse small intestinal epithelium (Control, *Salmonella*, *H. polygyrus* D3/D10) | `5,907 train / 3,935 test` | `12` | Strict mouse-batch holdout (`test` batches B4/B6/B8/B9); infection status & 8 author epithelial lineages |
| `pancreas_e12_e15/` | Bastidas-Ponce et al., *Development* 2019 (NCBI GEO `GSE132188`) | Mouse embryonic pancreas across 4 physical gestation days (`E12.5–E15.5`) | `9,800 / 1,400 / 2,800` (`14,000` total) | `12` | Balanced stratified 70/10/20 split; real physical embryonic day (zero expression-derived pseudotime circularity) |

## 2. Pathway & Regulon Prior Libraries (`data/priors/`)

| File | Database | Filtering & Multiple-Testing Rule in `benchmarks/metrics.py` |
| :--- | :--- | :--- |
| `go_bp_2023_human.gmt` | Enrichr GO Biological Process 2023 | Intersected with 2,000 HVG background; set size `8–500`; fixed-denominator BH-FDR |
| `reactome_2022_human.gmt` | Enrichr Reactome 2022 | Intersected with 2,000 HVG background; set size `8–500`; fixed-denominator BH-FDR |
| `msigdb_hallmark_human.tsv` | MSigDB Hallmark (human) | Intersected with 2,000 HVG background; set size `>= 5`; fixed-denominator BH-FDR |
| `collectri_human.tsv` | CollecTRI human TF-target regulons (`source_genesymbol` → `target_genesymbol`) | Intersected with 2,000 HVG background; regulon size `8–500`; fixed-denominator BH-FDR |

> **Cross-species mapping**: For mouse datasets (`paul15`, `pancreas`), gene symbols are uppercased to match human ortholog symbols in the shared pathway libraries. All 8 compared methods use the exact same symbol mapping and HVG background.
