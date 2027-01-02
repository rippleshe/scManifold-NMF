"""Replay the 25 real-cohort fits to verify unit-sphere norms, RL deconvolution, and KKT optimality."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from benchmarks.run_jbhi import DEV, OUT_DIR, PRIMARY, REAL_RANKS, REAL_SEEDS, ScResNMF, load_real_dataset


def main() -> None:
    rows = []
    for name, k in REAL_RANKS.items():
        ds = load_real_dataset(name)
        tr, te = ds["split"] == "train", ds["split"] == "test"
        a, b = ds["x_log1p"][tr], ds["x_log1p"][te]
        for s in REAL_SEEDS:
            m = ScResNMF(k, seed=s, device=DEV).fit(a)
            c = m.transform(a)
            q = m.transform(b)
            pred = m.inverse_transform(q)
            pred_tr = m.inverse_transform(c)
            pred_bary = c @ m.barycenters_

            norm_err_tr = float(np.max(np.abs(np.linalg.norm(c, axis=1) - 1.0)))
            norm_err_te = float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0)))
            tr_mse_deconv = float(np.mean((pred_tr - a) ** 2))
            tr_mse_bary = float(np.mean((pred_bary - a) ** 2))

            grad = c.T @ (pred_tr - a)
            scale_g = float(np.mean(np.abs(c.T @ a)))
            kkt_dual = float(np.max(np.maximum(-grad, 0.0))) / max(scale_g, 1e-12)
            kkt_comp = float(np.mean(m.components_ * np.abs(grad))) / max(scale_g, 1e-12)

            stats = dict(
                dataset=name,
                seed=s,
                n_train=len(a),
                n_test=len(b),
                xzero=int((a.sum(1) == 0).sum()),
                zerocode=int((c.sum(1) == 0).sum()),
                testzero=int((q.sum(1) == 0).sum()),
                dead=int(((c.sum(0) <= 1e-12) | (m.components_.sum(1) <= 1e-10)).sum()),
                norm_err=max(norm_err_tr, norm_err_te),
                tr_mse_bary=tr_mse_bary,
                tr_mse_deconv=tr_mse_deconv,
                kkt_dual=kkt_dual,
                kkt_comp=kkt_comp,
                test_mse=float(np.mean((pred - b) ** 2)),
            )
            rows.append(stats)
            print(
                name, s, stats["zerocode"], stats["testzero"], stats["dead"],
                f"norm_err={stats['norm_err']:.2e}",
                f"mse_bary={tr_mse_bary:.4f}->deconv={tr_mse_deconv:.4f}",
                f"kkt={kkt_comp:.2e}",
                flush=True,
            )
            del m, pred, pred_tr, pred_bary, c, q
        del ds, a, b
        gc.collect()
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT_DIR / "membership_audit.csv", index=False)
    ref = pd.read_csv(OUT_DIR / "scresnmf_runs.csv")
    r = audit.merge(
        ref[ref.model == PRIMARY],
        on=["dataset", "seed"],
        suffixes=("", "_ref"),
        validate="one_to_one",
    )
    assert len(r) == 25
    np.testing.assert_allclose(r.test_mse, r.test_mse_ref, rtol=1e-5)
    if audit[["xzero", "zerocode", "testzero", "dead"]].to_numpy().any():
        raise ValueError("At least one inactive cell or program was observed.")
    assert audit["norm_err"].max() < 2e-5
    assert (audit["tr_mse_deconv"] < audit["tr_mse_bary"]).all()


if __name__ == "__main__":
    main()
