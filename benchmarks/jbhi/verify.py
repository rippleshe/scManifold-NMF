"""Check matched runs, frozen controls and local data hashes."""

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "jbhi"
FROZEN = RES / "frozen"
SCM = "scManifold-NMF"


def main():
    hashes = json.loads(Path(__file__).with_name("source_sha256.json").read_text())
    for key, value in hashes.items():
        rel = Path(key)
        if key.startswith("data/"):
            local = ROOT / "data" / "jbhi" / rel.relative_to("data")
        elif key.startswith("local/"):
            local = ROOT / rel.relative_to("local")
        elif key.startswith("results/"):
            local = FROZEN / rel.relative_to("results")
        else:
            continue
        if sha256(local.read_bytes()).hexdigest() != value:
            raise ValueError(f"Source mismatch: {local}")

    sources = [
        ("real5_full_5s", ["dataset", "seed"], 25),
        ("real5_stability_5s", ["dataset"], 5),
        ("sim4_clean_and_noise_5s", ["dataset", "noise", "seed"], 60),
        ("holdout_3regimes_5s", ["dataset", "regime", "seed"], 65),
        ("dictionary_gap_fidelity_5s", ["scenario", "seed"], 10),
    ]
    for folder, model, tables in (
        (RES, SCM, sources),
        (RES / "projective", "Projective", sources[2:]),
    ):
        for name, keys, count in tables:
            df = pd.read_csv(folder / f"{name}.csv")
            src = pd.read_csv(FROZEN / f"{name}.csv")
            if df.duplicated(keys + ["model"]).any():
                raise ValueError(f"{name}: duplicate observations")
            own = df[df.model == model]
            if len(own) != count:
                raise ValueError(f"{name}: expected {count} main model observations")
            for method, group in df.groupby("model"):
                if method == model or method.startswith(("No ", "Uniform ")):
                    pd.testing.assert_index_equal(
                        group.set_index(keys).sort_index().index,
                        own.set_index(keys).sort_index().index,
                    )
                    continue
                frozen = src[src.model == method]
                pd.testing.assert_frame_equal(
                    group.set_index(keys).sort_index(),
                    frozen.set_index(keys).sort_index(),
                    check_dtype=False,
                    check_like=True,
                    rtol=1e-13,
                    atol=1e-13,
                )
            print(folder.name, name, len(df), flush=True)

    real = pd.read_csv(RES / "real5_full_5s.csv")
    candidates = pd.read_csv(RES / "projective_learned_runs.csv")
    assert len(candidates) == 100 and candidates.model.nunique() == 4
    expected_pairs = real[real.model == SCM].set_index(["dataset", "seed"]).sort_index().index
    for _, group in candidates.groupby("model"):
        pd.testing.assert_index_equal(group.set_index(["dataset", "seed"]).sort_index().index, expected_pairs)
    assert real.model.nunique() == 13
    assert len(real) == 325
    assert len(pd.read_csv(RES / "sim4_clean_and_noise_5s.csv")) == 420
    assert len(pd.read_csv(RES / "holdout_3regimes_5s.csv")) == 420
    for path in (RES / "viz_cache").glob("*.npz"):
        with np.load(path, allow_pickle=True) as cached:
            assert any(SCM in key for key in cached.files), path
            assert not any("scCavNMF" in key for key in cached.files), path
    scm = pd.read_csv(RES / "scm_runs.csv")
    assert len(scm) == 150
    assert (
        np.isfinite(scm[["hvg_demap", "knn_15", "test_mse", "offdiag_cos"]]).all().all()
    )
    controls = real[
        real.model.isin(
            ["GNMF", "scPNMF", "cNMF", "scHPF", "NMF-CD", "LDVAE", "PCA", SCM]
        )
    ]
    combined = pd.concat(
        [controls, candidates[candidates.model == "Projective"]], ignore_index=True
    )
    combined.to_csv(RES / "projective" / "real5_full_5s.csv", index=False)
    stab = pd.read_csv(RES / "real5_stability_5s.csv")
    tied = pd.read_csv(RES / "projective_learned_stability.csv")
    pd.concat(
        [stab[stab.model.isin(controls.model)], tied[tied.model == "Projective"]],
        ignore_index=True,
    ).to_csv(RES / "projective" / "real5_stability_5s.csv", index=False)
    real = pd.concat([real, candidates], ignore_index=True)
    stats = real.groupby(["dataset", "model"])[
        [
            "hvg_demap",
            "knn_15",
            "phate_demap",
            "day_r2",
            "ridge_r2",
            "test_mse",
            "offdiag_cos",
        ]
    ].mean()
    stats.to_csv(RES / "cohort_means.csv", float_format="%.6f")
    stats.groupby("model").mean().to_csv(RES / "model_means.csv", float_format="%.6f")


if __name__ == "__main__":
    main()
