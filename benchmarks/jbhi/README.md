# IEEE J-BHI experiments

## Rebuild the results

Run from the root of this repository in the benchmark environment. Install the package with its benchmark extras and Matplotlib. The real and withheld-stage suites use the local data described in [data/README.md](../../data/README.md). Run GPU commands sequentially.

~~~powershell
python -m pip install -e ".[benchmarks]"
python tests/test_invariants.py
python benchmarks/run_jbhi.py all
python benchmarks/programs.py
python benchmarks/donors.py
python benchmarks/jbhi/verify.py --data
Get-ChildItem figures/jbhi/Fig*.py | ForEach-Object { python $_.FullName }
& manuscript/ieee_jbhi/compile.ps1
~~~

The runner accepts real, synth and holdout separately. Frozen scores, program heatmaps and embedding caches accompany the repository. A reader without local expression data can run verify.py without --data and regenerate the plots and PDFs. The real experiment computes a second fit without the alignment term for each of the 25 paired real observations. The 16 additional donor fits use a single seed and two regimes. The program experiment compares the original tied projection with the conditional means of the same codes, an identically repeated mean, simulated oracle activities and the current method.

## Pairing and provenance

The simulation, split and metric implementations were adapted from scCavNMF. Its MIT license is included in this directory. Frozen controls come from the original benchmark in results/frozen. The real-cohort comparison includes scCavNMF, GNMF, scPNMF, cNMF, scHPF, NMF-CD, LDVAE and PCA. The synthetic and missing-stage tables use the available shared subset. These experiments reuse control scores and visualization arrays. The runner fits only SCM and its ablations. The original model-specific ablations do not enter these tables.

The source_sha256.json file lists hashes for upstream implementation files before adaptation, baseline inputs, simulation and plot caches, and local resources. Verify.py checks hash identity, uniqueness, matched keys, available controls and donor-fold sizes. The input loaders use fixed gene order. Query cells never enter the fitted projection and dictionary. Training-only variable genes are reselected for real stage removals. Real program dimensions are 10 for pancreas, 12 for four-day pancreas, bone marrow and Paul15, and 14 for embryoid bodies.

The scripts use training seeds 42–46 and simulation seeds 100–104. Paired seeds share an evaluation split. The supplementary program readout comparison holds codes fixed within a run. Rank order scores use unit-length representations. Dictionary reconstruction uses raw conditional profiles. Full profile heatmaps use the same processing for all models. The gene cascade panels show positive excess above the program-average gene loading. The public model decoder remains on the input scale.

## Figure and manuscript sources

The layout follows the upstream project. Color, scale, cohort and method keys in the plots link to the source tables. Blue identifies SCM and dark red identifies scCavNMF in head-to-head panels. Topology plots show a single fixed visualization seed and five-seed mean badges. The article in manuscript/ieee_jbhi records the shared benchmark, comparisons, selection protocol and limitations. Include the upstream contribution and results provenance when distributing derived material.
