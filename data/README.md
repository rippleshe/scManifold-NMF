# Single-Cell Expression Datasets

Real-cohort experiments use locally prepared expression matrices, labels, and fixed split manifests under `data/jbhi` and `data/pbmc68k`. Only this guide is version-controlled under `data/`. File fingerprints for the developmental benchmark inputs are recorded in [benchmarks/jbhi/source_sha256.json](../benchmarks/jbhi/source_sha256.json).

| Directory | Cohort | Cells (Train / Val / Test) | Rank $K$ |
|---|---|---|---:|
| `data/jbhi/pancreas` | Pancreas E15.5 endocrinogenesis | 2,586 / 369 / 741 | 10 |
| `data/jbhi/pancreas_e12_e15` | GSE132188 four-day embryonic pancreas | 9,800 / 1,400 / 2,800 | 12 |
| `data/jbhi/bonemarrow` | Human CD34+ bone marrow | 4,047 / 577 / 1,156 | 12 |
| `data/jbhi/paul15` | Mouse myeloid progenitors (Paul15) | 1,910 / 272 / 548 | 12 |
| `data/jbhi/embryoid_body` | Human embryoid body time course | 10,500 / 1,499 / 3,001 | 14 |
| `data/pbmc68k` | Zheng 2017 fresh 68k PBMC atlas | 15,000 / 3,579 / 50,000 | 12 |

Each directory provides `model_input.h5ad` (library-normalized $\log(1+\mathrm{CP10K})$ over 2,000 highly variable genes selected on training cells), `split_manifest.csv`, and `labels_for_evaluation.csv`. Leave-one-donor-out experiments read full-transcriptome GSE96583 batch 2 counts from `data/_cache/gse96583_batch2`. Synthetic manifolds are generated deterministically by [benchmarks/jbhi/data.py](../benchmarks/jbhi/data.py).
