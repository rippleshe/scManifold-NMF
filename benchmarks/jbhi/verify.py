"""Check matched runs, published baseline parity, zero unpublished controls, and local data hashes."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "study"
FROZEN = ROOT / "results" / "frozen"
PRIMARY = "scResNMF"
PUBLISHED_CONTROLS = {"GNMF", "scPNMF", "cNMF", "scHPF", "NMF-CD", "LDVAE", "PCA"}


def main() -> None:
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
    assert not (ROOT / "benchmarks" / "jbhi" / "tied.py").exists(), "Legacy tied.py must be deleted."
    for name, keys, count in sources:
        df = pd.read_csv(RES / f"{name}.csv")
        src = pd.read_csv(FROZEN / f"{name}.csv")
        assert "scCavNMF" not in set(df["model"].astype(str)), f"Unpublished scCavNMF found in {name}"
        if df.duplicated(keys + ["model"]).any():
            raise ValueError(f"Duplicate observations in {name}")
        primary = df[df.model == PRIMARY].set_index(keys).sort_index()
        assert len(primary) == count, name
        for model, group in df.groupby("model"):
            got = group.set_index(keys).sort_index()
            if model in (PRIMARY, "No alignment"):
                pd.testing.assert_index_equal(got.index, primary.index)
            elif name == "holdout_3regimes_5s" and model == "scHPF":
                # scHPF now has symmetric 65/65 coverage (30 frozen real rows + 35 completed synth rows)
                pd.testing.assert_index_equal(got.index, primary.index)
                orig = src[src.model == model].set_index(keys).sort_index()
                pd.testing.assert_frame_equal(
                    got.loc[orig.index],
                    orig,
                    check_dtype=False,
                    check_like=True,
                    rtol=1e-13,
                    atol=1e-13,
                )
            else:
                assert model in PUBLISHED_CONTROLS, f"Unexpected control {model} in {name}"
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
    assert "scCavNMF" not in set(donor["model"].astype(str)), "Unpublished scCavNMF found in donor CSV"
    assert len(donor[donor.model == PRIMARY]) == 16
    assert donor.heldout_donor.nunique() == 8
    assert not donor.duplicated(groups + ["model"]).any()
    assert donor.groupby(groups).ngroups == 16
    assert donor.groupby(groups).model.nunique().eq(7).all()
    assert donor.groupby(groups)[["n_tr", "n_te", "k_dim"]].nunique().eq(1).all().all()
    for method, group in donor[donor.model != PRIMARY].groupby("model"):
        assert method in PUBLISHED_CONTROLS, f"Unexpected donor control {method}"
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
    assert len(real) == 225 and real.model.nunique() == 9
    replay = pd.read_csv(RES / "membership_audit.csv")
    paired = replay.merge(
        real[real.model == PRIMARY],
        on=["dataset", "seed"],
        validate="one_to_one",
        suffixes=("_new", "_recorded"),
    )
    assert len(paired) == 25
    np.testing.assert_allclose(paired.test_mse_new, paired.test_mse_recorded, rtol=1e-5, atol=1e-8)
    mass_columns = ["xzero", "zerocode", "testzero", "dead"]
    assert not replay[mass_columns].to_numpy().any()
    assert replay["norm_err"].max() < 2e-5
    assert (replay["tr_mse_deconv"] < replay["tr_mse_bary"]).all()
    print("operator replay", len(replay), flush=True)

    for path in (RES / "viz_cache").glob("*.npz"):
        with np.load(path, allow_pickle=True) as cache:
            assert any(PRIMARY in key for key in cache.files), path
            assert not any("scCavNMF" in key for key in cache.files), f"scCavNMF leaked into {path}"

    synthetic = pd.read_csv(RES / "sim4_clean_and_noise_5s.csv")
    check = pd.read_csv(RES / "program_diagnostics.csv")
    assert len(check) == 360 and "Tied foreground" not in set(check["model"].astype(str))
    matching = (
        check[check.model == PRIMARY]
        .set_index(["dataset", "noise", "seed"])
        .cos_mean.sort_index()
    )
    recorded = (
        synthetic[synthetic.model == PRIMARY]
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
            "pca30_demap",
            "knn_15",
            "phate_demap",
            "day_r2",
            "ridge_r2",
            "test_mse",
            "offdiag_cos",
            "hoyer",
            "rare_recall",
            "rare_f1",
            "marker_share",
            "marker_tau",
            "ora_theme",
            "ora_cov",
        ]
    ].mean()
    stats.to_csv(RES / "cohort_means.csv", float_format="%.6f")
    stats.groupby("model").mean().to_csv(RES / "model_means.csv", float_format="%.6f")
    print("ALL VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
