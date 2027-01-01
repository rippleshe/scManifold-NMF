"""Check matched runs, frozen controls and local data hashes."""

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "study"
FROZEN = ROOT / "results" / "frozen"
SCM = "scManifold-NMF"


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", action="store_true", help="Also hash the local expression matrices."
    )
    args = parser.parse_args()
    hashes = json.loads(Path(__file__).with_name("source_sha256.json").read_text())
    for key, value in hashes.items():
        rel = Path(key)
        if not args.data and key.startswith(("data/", "local/")):
            continue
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
    for name, keys, count in sources:
        df = pd.read_csv(RES / f"{name}.csv")
        src = pd.read_csv(FROZEN / f"{name}.csv")
        if df.duplicated(keys + ["model"]).any():
            raise ValueError(f"Duplicate observations in {name}")
        primary = df[df.model == SCM].set_index(keys).sort_index()
        assert len(primary) == count, name
        for model, group in df.groupby("model"):
            got = group.set_index(keys).sort_index()
            if model in [SCM, "No alignment"]:
                pd.testing.assert_index_equal(got.index, primary.index)
            else:
                orig = src[src.model == model].set_index(keys).sort_index()
                pd.testing.assert_frame_equal(
                    got,
                    orig,
                    check_dtype=False,
                    check_like=True,
                    rtol=1e-13,
                    atol=1e-13,
                )
        print(name, len(df), flush=True)
    file = next(FROZEN.glob("audit_kang8donor*csv"))
    donor = pd.read_csv(RES / file.name)
    base = pd.read_csv(file)
    groups = ["regime", "heldout_donor"]
    assert len(donor[donor.model == SCM]) == 16
    assert donor.groupby(groups).model.nunique().eq(8).all()
    assert donor.groupby(groups)[["n_tr", "n_te", "k_dim"]].nunique().eq(1).all().all()
    for method, group in donor[donor.model != SCM].groupby("model"):
        pd.testing.assert_frame_equal(
            group.set_index(groups).sort_index(),
            base[base.model == method].set_index(groups).sort_index(),
            check_dtype=False,
            check_like=True,
            rtol=1e-13,
            atol=1e-13,
        )
    print("held-out donors", len(donor), flush=True)

    real = pd.read_csv(RES / "real5_full_5s.csv")
    assert len(real) == 250 and real.model.nunique() == 10
    for path in (RES / "viz_cache").glob("*.npz"):
        with np.load(path, allow_pickle=True) as cache:
            assert any(SCM in key for key in cache.files), path
            assert any("scCavNMF" in key for key in cache.files), path
    synthetic = pd.read_csv(RES / "sim4_clean_and_noise_5s.csv")
    check = pd.read_csv(RES / "program_diagnostics.csv")
    assert len(check) == 300
    matching = (
        check[check.model == SCM]
        .set_index(["dataset", "noise", "seed"])
        .cos_mean.sort_index()
    )
    recorded = (
        synthetic[synthetic.model == SCM]
        .set_index(["dataset", "noise", "seed"])
        .cos_mean.sort_index()
    )
    pd.testing.assert_index_equal(matching.index, recorded.index)
    np.testing.assert_allclose(matching, recorded, atol=0.00006)
    for name, keys in (
        ("program_diagnostics", ["model"]),
        ("sim4_clean_and_noise_5s", ["dataset", "noise", "model"]),
        ("holdout_3regimes_5s", ["dataset", "regime", "model"]),
    ):
        frame = pd.read_csv(RES / f"{name}.csv")
        frame.groupby(keys).mean(numeric_only=True).drop(columns="seed").to_csv(
            RES / f"{name}_means.csv", float_format="%.6f"
        )
    stats = real.groupby(["dataset", "model"])[
        [
            "hvg_demap",
            "knn_15",
            "phate_demap",
            "day_r2",
            "ridge_r2",
            "test_mse",
            "offdiag_cos",
            "rare_recall",
            "rare_f1",
            "marker_share",
        ]
    ].mean()
    stats.to_csv(RES / "cohort_means.csv", float_format="%.6f")
    stats.groupby("model").mean().to_csv(RES / "model_means.csv", float_format="%.6f")


if __name__ == "__main__":
    main()
