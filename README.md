# scManifold-NMF

**A single nonnegative projection learns cell memberships. Each program is the weighted mean expression of its training cells.**

[Paper](manuscript/ieee_jbhi/main.pdf) · [Supplement](manuscript/ieee_jbhi/supplement.pdf) · [Figures](figures/README.md) · [Reproduction](benchmarks/jbhi/README.md) · [Results](results/study/model_means.csv)

## What does a program describe?

A projection direction tells you which genes can activate a program. A program expression profile tells you what the participating cells express. SCM learns the projection and computes each profile as a conditional mean. The same cell memberships drive training, reconstruction and out-of-sample projection.

~~~python
from scmanifold_nmf import ManifoldNMF

scm = ManifoldNMF(n_components=10, seed=42).fit(x_train)
activities = scm.transform(x_test)
profiles = scm.components_
reconstruction = scm.inverse_transform(activities)
~~~

Use a nonnegative, normalized expression matrix with cells in rows and the same genes in the same order at fit and query time. The projection is a genes-by-programs matrix. The decoder is a programs-by-genes matrix in the input expression units. Decoding estimates a cell's expression from its mixture of training profiles.

## Which information survives a change of decoder?

On 60 simulated datasets and noise combinations, changing only the readout of the tied model raised full-profile cosine from 0.391 to 0.977. The repeated training mean already scored 0.918. Removing the common profile provides a stricter comparison. The conditional model reached 0.786 centered cosine and 0.632 program-specific marker average precision.

![Foreground directions, shared background and marker recovery](figures/jbhi/FigS3_program_recovery.png)

## How does the model compare on unseen cells?

In four cell-type annotated cohorts, mean rare-type recall reached 0.781 for SCM and 0.694 for scCavNMF. In the five-cohort comparison, mean geodesic rank preservation was 0.774 and 0.808, respectively. Each real cohort uses five fitting seeds. The eight-donor experiment pairs the same test individual across methods.

![Donor-wise rare type F1 and trajectory preservation](figures/jbhi/Fig5_donor_transfer.png)

## Project map

| Path | Purpose |
|---|---|
| [Core model](src/scmanifold_nmf/manifold.py) | Learn W, derive profiles and project new cells. |
| [Experiments](benchmarks/run_jbhi.py) | Five cohorts, four topologies and thirteen missing stages. |
| [Decoder comparison](benchmarks/programs.py) | Hold foreground codes fixed and measure full, centered and marker-level agreement. |
| [Donor evaluation](benchmarks/donors.py) | Train on seven donors and test the eighth under two regimes. |
| [Frozen tables](results/frozen) | Original control results and matched plot arrays from scCavNMF. |
| [Article sources](manuscript/ieee_jbhi) | IEEE J-BHI paper and supplementary methods. |

## Installation

~~~bash
python -m pip install -e .
python tests/test_invariants.py
~~~

For the conditional dictionary use ManifoldNMF. Existing ScManifoldNMF and AnnData entry points retain their v2.0 behavior. The tied prototype used for the diagnostic is in the benchmark package. The pre-refactor repository is preserved at [7e12eab](https://github.com/rippleshe/scManifold-NMF/tree/7e12eab).

## Attribution

Preprocessing, matched controls, evaluation code and figure templates were adapted from scCavNMF. See [source license](benchmarks/jbhi/LICENSE), [hash manifest](benchmarks/jbhi/source_sha256.json) and [control reuse protocol](benchmarks/jbhi/README.md). The frozen scCavNMF results are a comparator. All SCM model rows in the study correspond to the conditional dictionary.
