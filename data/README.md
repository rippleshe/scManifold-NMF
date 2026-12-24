# Public Dataset Provenance & Leak-Free Preprocessing Protocol

All 5 core real single-cell benchmarks and 3 pathway prior libraries used in `benchmarks/` originate from public peer-reviewed studies and repositories. Raw files are preprocessed strictly under **zero train/validation/test leakage**:

1. For the 4 standard datasets (`paul15`, `pancreas`, `bonemarrow`, `pbmc68k`), cells are split into `train / validation / test` **before** gene filtering (`min_cells=3`) and highly variable gene selection (`seurat_v3`, top `G = 2,000` HVGs computed strictly on `train` cells). For `kang2018_donor`, the zero-overlap donor holdout (`val` donor `1039`; `test` donors `101`, `107`) reuses the 2,000-HVG feature set selected on the original `kang2018` random train split (`n = 17,264`); all 7 compared methods share the identical 2,000 features with zero parameter fitting on held-out donors.
2. Raw UMI counts are preserved in `adata.layers["counts"]` for count-native baselines (`cNMF`, `scHPF`), while library-normalized `log1p(CP10K)` expression is stored in `adata.X` for log-scale models (`scManifold-NMF`, `scPNMF`, `GNMF`, `NMF-CD`, `PCA`).

## 1. Real Single-Cell Datasets

| Directory | Public Source & Accession | Organism / Tissue | Cells (`train / val / test`) | Rank $K$ | Split & Biological Ground Truth |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `paul15/` | Paul et al., *Cell* 2015 (`scanpy.datasets.paul15`) | Mouse myeloid/erythroid hematopoiesis | `1,910 / 272 / 548` | `12` | Stratified 70/10/20; Scanpy DPT pseudotime |
| `pancreas/` | Bastidas-Ponce et al., *Development* 2019 (`scVelo` `endocrinogenesis_day15.h5ad`) | Mouse E15.5 pancreas endocrinogenesis | `2,586 / 369 / 741` | `10` | Stratified 70/10/20; DPT pseudotime + author `S_score` / `G2M_score` |
| `bonemarrow/` | Setty et al., *Nature Biotech* 2019 (Palantir CD34+ rep1) | Human CD34+ bone marrow hematopoiesis | `4,047 / 577 / 1,156` | `12` | Stratified 70/10/20; author `palantir_pseudotime` |
| `kang2018/` (`kang2018_donor`) | Kang et al., *Nature Biotech* 2018 (GEO `GSE96583`, batch2 singlets) | Human PBMC Ctrl vs IFN-$\beta$ stimulation | `20,505 / 1,102 / 3,066` | `12` | **Zero-overlap donor holdout** (val donor `1039`; test donors `101`, `107`) |
| `pbmc68k/` | Zheng et al., *Nature Comm* 2017 (10x Genomics Fresh 68k PBMC, Donor A) | Human peripheral blood mononuclear cells | `15,000 / 3,579 / 50,000` | `16` | Fixed 15k train / 50k test + 20$\times$ tiled 1M CSR CPU benchmark |

## 2. Pathway Prior Libraries (`data/priors/`)

| File | Database | Filtering Rule in `benchmarks/metrics.py` |
| :--- | :--- | :--- |
| `go_bp_2023_human.gmt` | Enrichr GO Biological Process 2023 | Intersected with 2,000 HVG background; gene-set size `8–500` |
| `reactome_2022_human.gmt` | Enrichr Reactome 2022 | Intersected with 2,000 HVG background; gene-set size `8–500` |
| `msigdb_hallmark_human.tsv` | MSigDB Hallmark (human) | Intersected with 2,000 HVG background; gene-set size `>= 5` |
| `collectri_human.tsv` | CollecTRI human TF-target regulons (`source_genesymbol` → `target_genesymbol`) | Intersected with 2,000 HVG background; regulon size `8–500`; strict fixed-denominator BH-FDR |

> **Cross-species note**: For mouse datasets (`paul15`, `pancreas`), gene symbols are uppercased to match human ortholog symbols in the shared pathway libraries. All compared methods use the exact same symbol mapping and HVG background.
