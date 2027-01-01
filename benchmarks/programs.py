"""Separate full-expression matching from recovery of program-specific genes."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.run_jbhi import (
    OUT_DIR,
    SYNTHETIC_DATASETS,
    SIM_SEEDS,
    NOISE_SPECS,
    generate_complex_manifold,
    apply_nb_noise,
    ManifoldNMF,
    PRIMARY,
)
from benchmarks.jbhi.tied import ProjectiveNMF


def match(h, truth):
    sim = normalize(truth) @ normalize(h).T
    i, j = linear_sum_assignment(-sim)
    return float(sim[i, j].mean()), j


def main():
    rows = []
    for dataset in SYNTHETIC_DATASETS:
        for sd in SIM_SEEDS:
            print(dataset, sd, flush=True)
            ds = generate_complex_manifold(
                dataset, seed=sd, n_cells=3000, n_genes=800, noise_level="L0_Clean"
            )
            k = ds["k_true"]
            for noise, (bcv, log_lib, lib_sd) in NOISE_SPECS.items():
                _, x = apply_nb_noise(
                    ds["cnt_det"],
                    bcv=bcv,
                    log_lib=log_lib,
                    lib_sd=lib_sd,
                    seed=sd + 1900,
                )
                x = x[ds["tr_mask"]]
                keep = x.sum(0) > 0
                x = x[:, keep]
                oracle = ds["h_star"][:, keep]
                target = ds["h_de"][:, keep]
                mean = x.mean(0)
                old = ProjectiveNMF(k, seed=sd).fit(x)
                c = normalize(old.transform(x), norm="l1")
                new = ManifoldNMF(k, seed=sd).fit(x)
                clean = np.log1p(ds["cnt_det"][ds["tr_mask"]][:, keep])
                true_c = ds["c_star_tr"]
                positive = normalize(true_c.T, norm="l1") @ clean
                for model, h in (
                    ("Oracle training", positive),
                    ("Tied foreground", old.components_),
                    ("Same codes, means", normalize(c.T, norm="l1") @ x),
                    ("Repeated mean", np.tile(mean, (k, 1))),
                    (PRIMARY, new.components_),
                ):
                    score, order = match(h, oracle)
                    off = normalize(h) @ normalize(h).T
                    overlap = off[~np.eye(k, dtype=bool)].mean()
                    contrast, _ = match(
                        h - h.mean(axis=0), oracle - oracle.mean(axis=0)
                    )
                    if model == "Repeated mean":
                        contrast = 0.0
                    ap = [
                        average_precision_score(t, r)
                        for t, r in zip(target, h[order])
                        if t.any()
                    ]
                    specificity = h / h.sum(axis=0, keepdims=True).clip(min=1e-12)
                    marker_ap = [
                        average_precision_score(t, r)
                        for t, r in zip(target, specificity[order])
                        if t.any()
                    ]
                    rows.append(
                        dict(
                            dataset=dataset,
                            seed=sd,
                            noise=noise,
                            model=model,
                            cos_mean=score,
                            offdiag_cos=overlap,
                            contrast_cos=contrast,
                            expression_ap=np.mean(ap),
                            marker_ap=np.mean(marker_ap),
                        )
                    )
            pd.DataFrame(rows).to_csv(OUT_DIR / "program_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
