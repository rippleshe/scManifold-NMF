"""Separate full-expression matching from recovery of program-specific genes across 60 synthetic runs."""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.jbhi.baselines import fit_scpnmf_baseline
from benchmarks.run_jbhi import (
    DEV,
    NOISE_SPECS,
    OUT_DIR,
    PRIMARY,
    SIM_SEEDS,
    SYNTHETIC_DATASETS,
    ScResNMF,
    apply_nb_noise,
    generate_complex_manifold,
)


def match(h: np.ndarray, truth: np.ndarray) -> tuple[float, np.ndarray]:
    sim = normalize(truth) @ normalize(h).T
    i, j = linear_sum_assignment(-sim)
    return float(sim[i, j].mean()), j


def main() -> None:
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

                sp_fit = fit_scpnmf_baseline(x, latent_dim=k, seed=sd, device=DEV)
                recon_only = ScResNMF(k, align=False, seed=sd, device=DEV).fit(x)
                full = ScResNMF(k, align=True, seed=sd, device=DEV).fit(x)

                clean = np.log1p(ds["cnt_det"][ds["tr_mask"]][:, keep])
                true_c = ds["c_star_tr"]
                positive = normalize(true_c.T, norm="l1") @ clean

                for model, h in (
                    ("Oracle training", positive),
                    ("scPNMF", sp_fit["h_bar"]),
                    ("Raw barycenter", full.barycenters_),
                    ("Recon only", recon_only.components_),
                    ("Repeated mean", np.tile(mean, (k, 1))),
                    (PRIMARY, full.components_),
                ):
                    h_safe = np.maximum(np.asarray(h, dtype=np.float32), 0.0)
                    score, order = match(h_safe, oracle)
                    off = normalize(h_safe) @ normalize(h_safe).T
                    overlap = float(off[~np.eye(k, dtype=bool)].mean())
                    centered = h_safe - h_safe.mean(axis=0)
                    reference = oracle - oracle.mean(axis=0)
                    contrast, _ = match(centered, reference)
                    if model == "Repeated mean":
                        contrast = 0.0
                    ap = [
                        average_precision_score(t, r)
                        for t, r in zip(target, h_safe[order])
                        if t.any()
                    ]
                    specificity = h_safe / h_safe.sum(axis=0, keepdims=True).clip(min=1e-12)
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
                            expression_ap=float(np.mean(ap)),
                            marker_ap=float(np.mean(marker_ap)),
                        )
                    )
                del sp_fit, recon_only, full
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(OUT_DIR / "program_diagnostics.csv", index=False)

    df = pd.DataFrame(rows)
    df.groupby("model").mean(numeric_only=True).drop(columns="seed").to_csv(
        OUT_DIR / "program_diagnostics_means.csv", float_format="%.6f"
    )
    print(df.groupby("model")[["offdiag_cos", "cos_mean", "contrast_cos", "expression_ap", "marker_ap"]].mean().round(4))


if __name__ == "__main__":
    main()
