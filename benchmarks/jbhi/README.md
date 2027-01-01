# Reproducing the IEEE J-BHI comparison

The v2.0 encoder and the tied projection use the same data loaders, ranks, splits, seeds, baseline rows and scoring functions. Run from the scManifold-NMF root in the local benchmark environment. The public package under src has no import dependency on scCavNMF.

~~~powershell
python tests/test_invariants.py
python benchmarks/run_jbhi.py real
python benchmarks/run_jbhi.py synth
python benchmarks/run_jbhi.py holdout
python benchmarks/run_jbhi.py screen
python benchmarks/run_jbhi.py projection
python benchmarks/jbhi/verify.py
Get-ChildItem figures/jbhi/Fig*.py | ForEach-Object { python $_.FullName }
~~~

Use one GPU process at a time. Figure scripts consume the finished CSV and NPZ files on CPU. Calling the runner without arguments reproduces the original v2.0 real, synthetic and holdout suites. The screen and projection suites evaluate the tied dictionary separately.

## What was reused

The results/jbhi/frozen directory stores the original scCavNMF per-seed controls and visualization arrays. Only the models listed in CONTROLS enter the comparison. The test harness skips the reference project's primary method, matched-encoder variants, training curves and significance tables. Synthetic data have six controls and the five real cohorts have seven. Missing-stage tasks use five common controls plus the count model on real cohorts. Rerunning the suite fits scManifold-NMF and its variants. Training functions for the seven controls live in baselines.py, with the source project license alongside. Some controls require optional packages such as scvi-tools to refit.

Shared preprocessing, synthetic generators, measurement routines and plotting layouts derive from scCavNMF. The original MIT notice is in LICENSE. The preprocessing entry point accepts a raw file per cohort. The seven real controls use the same ranks as the main method. GNMF uses graph weight 0.20, orthogonality weight 0.25 and 300 projection iterations. cNMF uses 50 restarts and 500 projection iterations. LDVAE trains for 250 epochs. The source_sha256.json manifest records upstream file hashes before local adaptation. The controls belong to the earlier benchmark campaign and require attribution and disclosure when reused in a manuscript. Paired seeds describe fitting variation within each split. They do not increase the number of independent cohorts.

## Data locations

The local data/jbhi directory holds the reference cohort matrices, label tables, split manifests and pathway libraries. This directory is ignored by Git. The gap experiments read the pancreas raw file under data/_cache, the full expression matrix under data/pancreas_e12_e15, and the embryoid body source under data/jbhi/_raw. The prepared files and the two local raw sources are recorded in the hash manifest. Loaders are in data.py and protocol.py. Preserve label order and the separate validation fold. Real runs fit only train cells and score only test cells. Missing-stage tasks select variable genes after hiding the target cells.

## Results and symbols

The main figures and SCM label refer to the original v2.0 fit. Figure S3 compares the tied-dictionary model, using a learned or fixed background with and without alignment. Files under results/jbhi/projective contain its synthetic and holdout runs. The complete four-way real evaluation is projective_learned_runs.csv. The earlier projective_runs.csv used a fixed training mean in both variants.

Training uses latent ranks 10, 12, 12, 12 and 14 for pancreas, the four-stage embryo, bone marrow, Paul15 and embryoid body. The paired real seeds are 42–46. Synthetic experiments use 100–104. Cell coordinates for manifold scores are row-normalized raw encoder outputs. Program weights for marker scores are row-L1 normalized. Reconstruction includes the basal term. Day probes apply to the two time-annotated datasets. Fig. 3 uses four developmental cohorts and Fig. 4 uses the original four-cohort frontier. The pooled method and ablation tables cover all five cohorts.

Fig. 1 and Fig. 2 display a single fixed seed with five-seed mean badges. Fig. 3g uses within-split neighbor preservation. Missing-stage generalization is in Fig. 2 and Fig. S2. Fig. S5 reports the full model minus each ablation. Lower reconstruction MSE and smaller off-diagonal cosine are preferable. Smaller cosine alone cannot establish biological specificity.
