# IEEE J-BHI Benchmark Reproduction

## Rebuild the results

Run from the repository root inside the project Python environment with PyTorch, Scanpy/AnnData, scikit-learn, and Matplotlib installed. Execute GPU jobs sequentially when running on a single GPU.

~~~powershell
python -m pip install -e ".[benchmarks]"
python tests/test_invariants.py
python benchmarks/validate_first_principles.py   # optional: validation-split formulation selection
python benchmarks/run_jbhi.py all
python benchmarks/programs.py
python benchmarks/donors.py
python benchmarks/check_operator.py
python benchmarks/run_polish_audits.py
python benchmarks/jbhi/verify.py --data
Get-ChildItem figures/jbhi/Fig*.py | ForEach-Object { python $_.FullName }
~~~

## Benchmark structure

`run_jbhi.py` accepts `real`, `synth`, `holdout`, or `all` and compares `scResNMF` (plus its four-tier component ablation: `Raw barycenter`, `Recon only`, `1-step Cosine`, `scResNMF`) against seven published single-cell factorization baselines (`GNMF`, `scPNMF`, `cNMF`, `scHPF`, `NMF-CD`, `LDVAE`, `PCA`) evaluated on identical splits, gene panels, and random seeds.

- **Real cohorts (seeds 42–46)**: Pancreas E15.5 ($K=10$), GSE132188 four-day pancreas ($K=12$), human CD34+ bone marrow ($K=12$), Paul15 mouse myeloid ($K=12$), and human embryoid bodies ($K=14$).
- **Synthetic manifolds (seeds 100–104)**: Trifurcation ($K=9$), hierarchical tree ($K=10$), cell cycle with exit arm ($K=11$), and Swiss roll ($K=10$) across clean, moderate NB (`BCV=0.25`), and high NB (`BCV=0.45`) regimes (60 conditions, 6 baselines).
- **Symmetric missing-stage holdouts**: Seven synthetic intervals and six real developmental stages (65 runs per model across all seven models, including `scHPF`), with variable genes reselected on retained cells and stratified Real-6 / Synth-7 summaries.
- **Held-out donors**: Eight-donor leave-one-donor-out evaluation on Kang 2018 PBMC controls (12,315 cells) and pooled control plus interferon-$\beta$ stimulated cells (24,673 cells, 6 baselines excluding `scHPF`).
- **Atlas scaling and sensitivity**: Five-seed matched-split Zheng 68k PBMC comparison (`scResNMF`, `scPNMF`, `PCA`, `GNMF`, `NMF-CD`; $15\text{k} \to 50\text{k}$ test, CPU/GPU query latency), warmed-up CSR latency across all six cohorts, and Pancreas validation rank sweep $K \in \{6, 8, 10, 12, 16, 20, 24\}$.

`verify.py` validates dataset SHA-256 fingerprints (`source_sha256.json`), baseline table parity, symmetric 65/65 holdout coverage, operator replay checks, and visualization cache consistency.
