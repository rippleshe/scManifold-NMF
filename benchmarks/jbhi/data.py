"""Self-contained dataset loaders and synthetic manifold generators for scResNMF benchmarks.

Includes:
  - 4 primary real continuous single-cell developmental cohorts:
      1. Moon2019 Human Embryoid Body (27-day, 5 physical sampling windows, 15,000 cells)
      2. GSE132188 Mouse Embryonic Pancreas (E12.5-E15.5, 4 physical embryonic days, 14,000 cells)
      3. Pancreas E15.5 Mouse Endocrine Differentiation (3,696 cells)
      4. Human Bone Marrow CD34+ Hematopoiesis (5,780 cells)
    (Paul15 remains loadable via load_real_dataset('paul15') for backward compatibility.)
  - 4 Splatter-grade continuous gene-wave synthetic manifolds with authentic single-cell physics
    (heavy-tailed log-normal gene dynamic range, 20% ubiquitous housekeeping genes, overlapping
    multi-scale continuous waves, and Gamma-Poisson NB noise gradients + 3-regime holdout masks):
      1. Trifurcation (1->3 tree)
      2. Hierarchical Tree (1->2->4 deep binary tree)
      3. Closed Cell Cycle + Exit Arm (periodic ring + short differentiation exit)
      4. 3D Coiled Swiss Roll (3D input -> 2D unrolled ribbon)
    (sim_curved_fork remains callable for backward compatibility.)
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .normalization import l1_normalize_ch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "jbhi"
PRIORS_DIR = DATA_DIR / "priors"

SYNTHETIC_DATASETS: tuple[str, ...] = (
    "sim_trifurcation",
    "sim_hier_tree",
    "sim_cycle_exit",
    "sim_swiss_roll",
)

REAL_CONTINUOUS_SPECS: tuple[tuple[str, int], ...] = (
    ("embryoid_body", 14),
    ("pancreas_e12_e15", 12),
    ("pancreas", 10),
    ("bonemarrow", 12),
)

NOISE_SPECS: dict[str, tuple[float, float, float]] = {
    "L0_Clean": (0.0, 0.0, 0.0),
    "L1_ModNB": (0.25, 8.0, 0.35),
    "L2_HighNB": (0.45, 7.1, 0.45),
}


def _to_dense_f32(mat) -> np.ndarray:
    if sparse.issparse(mat):
        return mat.toarray().astype(np.float32, copy=False)
    return np.asarray(mat, dtype=np.float32)


def _stratified_split(
    labels: np.ndarray,
    seed: int = 2026,
    tr_frac: float = 0.70,
    va_frac: float = 0.10,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    splits = np.empty(len(labels), dtype=object)
    for val in np.unique(labels):
        idx = np.where(labels == val)[0].copy()
        rng.shuffle(idx)
        n_tr = max(1, int(round(tr_frac * len(idx))))
        n_va = max(1, int(round(va_frac * len(idx)))) if len(idx) >= 5 else 0
        if n_tr + n_va >= len(idx):
            n_tr = max(1, len(idx) - max(1, n_va))
        splits[idx[:n_tr]] = "train"
        if n_va > 0:
            splits[idx[n_tr : n_tr + n_va]] = "validation"
        splits[idx[n_tr + n_va :]] = "test"
    return splits.astype(np.str_)


def apply_nb_noise(
    cnt_det: np.ndarray,
    bcv: float,
    log_lib: float,
    lib_sd: float,
    seed: int = 2027,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply authentic Gamma-Poisson (NB) count noise on top of deterministic expected expression."""
    if bcv <= 0.0:
        return cnt_det.astype(np.float32, copy=False), np.log1p(cnt_det).astype(np.float32)
    rng = np.random.default_rng(seed)
    p_mat = cnt_det / np.maximum(cnt_det.sum(axis=1, keepdims=True), 1e-12)
    lib = np.exp(rng.normal(log_lib, lib_sd, size=(cnt_det.shape[0], 1))).astype(np.float64)
    mu = np.maximum(lib * p_mat.astype(np.float64), 1e-10)
    shape = 1.0 / (bcv * bcv)
    lam = rng.gamma(shape=shape, scale=mu / shape)
    cnt = rng.poisson(lam).astype(np.float32)
    lib_obs = np.maximum(cnt.sum(axis=1, keepdims=True), 1.0)
    x_log = np.log1p(cnt * (1e4 / lib_obs)).astype(np.float32)
    return cnt, x_log


def _trifurc_dist_matrix(
    br_cells: np.ndarray,
    t_cells: np.ndarray,
    br_g: np.ndarray,
    t_g: np.ndarray,
    t_fork: float = 0.40,
) -> np.ndarray:
    bmap = {"Stem": 0, "Branch_A": 1, "Branch_B": 2, "Branch_C": 3}
    bc = np.asarray([bmap[b] for b in br_cells], dtype=np.int8)[:, None]
    bg = np.asarray([bmap[b] for b in br_g], dtype=np.int8)[None, :]
    tc = t_cells[:, None].astype(np.float32)
    tg = t_g[None, :].astype(np.float32)
    same = bc == bg
    either_stem = (bc == 0) | (bg == 0)
    return np.where(same | either_stem, np.abs(tc - tg), (tc - t_fork) + (tg - t_fork)).astype(np.float32)


def _hier_dist_matrix(
    edge_cells: np.ndarray,
    t_cells: np.ndarray,
    edge_g: np.ndarray,
    t_g: np.ndarray,
) -> np.ndarray:
    t_f0, t_f1 = 0.28, 0.60
    anc = {
        "Stem": ("Stem",),
        "Mid_1": ("Stem", "Mid_1"),
        "Mid_2": ("Stem", "Mid_2"),
        "Leaf_1A": ("Stem", "Mid_1", "Leaf_1A"),
        "Leaf_1B": ("Stem", "Mid_1", "Leaf_1B"),
        "Leaf_2A": ("Stem", "Mid_2", "Leaf_2A"),
        "Leaf_2B": ("Stem", "Mid_2", "Leaf_2B"),
    }
    lca_t = {"Stem": t_f0, "Mid_1": t_f1, "Mid_2": t_f1}
    emap = {e: i for i, e in enumerate(anc.keys())}
    join_tbl = np.full((7, 7), -1.0, dtype=np.float32)
    for ea, ia in emap.items():
        for eb, ib in emap.items():
            if ea == eb or (ea in anc[eb]) or (eb in anc[ea]):
                join_tbl[ia, ib] = -1.0
            else:
                common = [x for x in anc[ea] if x in anc[eb]][-1]
                join_tbl[ia, ib] = lca_t[common]

    ec = np.asarray([emap[e] for e in edge_cells], dtype=np.int8)
    eg = np.asarray([emap[e] for e in edge_g], dtype=np.int8)
    jmat = join_tbl[ec[:, None], eg[None, :]]
    tc = t_cells[:, None].astype(np.float32)
    tg = t_g[None, :].astype(np.float32)
    return np.where(jmat < 0.0, np.abs(tc - tg), (tc - jmat) + (tg - jmat)).astype(np.float32)


def _mix_with_housekeeping(
    rate_sig: np.ndarray,
    n_hk: int,
    rng: np.random.Generator,
    hk_mass_ratio: float = 0.55,
) -> np.ndarray:
    """Append 20% ubiquitous housekeeping genes (~35% of cellular mRNA mass) with mild drift."""
    n_cells = rate_sig.shape[0]
    gene_amp_hk = rng.lognormal(mean=0.25, sigma=0.85, size=n_hk).astype(np.float32)
    hk_drift = rng.lognormal(mean=0.0, sigma=0.20, size=(n_cells, n_hk)).astype(np.float32)
    rate_hk = gene_amp_hk[None, :] * hk_drift
    sig_sum = np.maximum(rate_sig.sum(axis=1, keepdims=True), 1e-8)
    hk_sum = np.maximum(rate_hk.sum(axis=1, keepdims=True), 1e-8)
    rate_hk = rate_hk * (float(hk_mass_ratio) * sig_sum / hk_sum)
    rate = np.concatenate([rate_sig, rate_hk], axis=1) + 1e-5
    m_sig = rate / np.maximum(rate.sum(axis=1, keepdims=True), 1e-12)
    return (1e4 * m_sig).astype(np.float32)


def generate_complex_manifold(
    name: str,
    seed: int = 100,
    n_cells: int = 3000,
    n_genes: int = 800,
    noise_level: str = "L0_Clean",
    hk_mass_ratio: float = 0.55,
) -> dict:
    """Generate 1 of 4 Splatter-grade single-cell manifolds with 3 holdout masks & optional NB noise.

    Transcriptional physics shared across all 4 manifolds:
      - 80% manifold-regulated developmental genes with heavy-tailed log-normal amplitudes (sigma=0.95)
        and smooth continuous activation waves along the intrinsic geodesic metric.
      - 20% ubiquitous housekeeping / basal genes accounting for ~35% of cellular expression mass.
      - Optional Gamma-Poisson (NB) count noise (L0_Clean, L1_ModNB, L2_HighNB).
    """
    rng = np.random.default_rng(seed)
    n_hk = int(round(0.20 * n_genes))
    n_sig = n_genes - n_hk
    gene_amp_sig = rng.lognormal(mean=0.0, sigma=0.95, size=n_sig).astype(np.float32)

    if name == "sim_trifurcation":
        k_tot = 9
        t_fork, t_max = 0.40, 1.00
        n_q = n_cells // 4
        branches = np.empty(n_cells, dtype=object)
        t_true = np.zeros(n_cells, dtype=np.float32)
        t_true[:n_q] = rng.uniform(0.0, t_fork, size=n_q); branches[:n_q] = "Stem"
        t_true[n_q : 2 * n_q] = rng.uniform(t_fork, t_max, size=n_q); branches[n_q : 2 * n_q] = "Branch_A"
        t_true[2 * n_q : 3 * n_q] = rng.uniform(t_fork, t_max, size=n_q); branches[2 * n_q : 3 * n_q] = "Branch_B"
        t_true[3 * n_q :] = rng.uniform(t_fork, t_max, size=n_cells - 3 * n_q); branches[3 * n_q :] = "Branch_C"

        domains = [
            ("Stem", 0.00, 0.22), ("Stem", 0.18, 0.40),
            ("Branch_A", 0.40, 0.72), ("Branch_A", 0.68, 1.00),
            ("Branch_B", 0.40, 0.72), ("Branch_B", 0.68, 1.00),
            ("Branch_C", 0.40, 0.72), ("Branch_C", 0.68, 1.00),
        ]
        h_de = np.zeros((k_tot, n_genes), dtype=np.int32)
        br_g = np.empty(n_sig, dtype=object)
        t_g = np.zeros(n_sig, dtype=np.float32)
        sig_g = np.empty(n_sig, dtype=np.float32)
        n_broad = int(0.35 * n_sig)
        per_m = (n_sig - n_broad) // len(domains)
        for k, (db, t0, t1) in enumerate(domains):
            gs = k * per_m
            ge = (n_sig - n_broad) if k == len(domains) - 1 else (k + 1) * per_m
            br_g[gs:ge] = db
            t_g[gs:ge] = rng.uniform(t0, t1, size=ge - gs).astype(np.float32)
            sig_g[gs:ge] = rng.uniform(0.08, 0.14, size=ge - gs).astype(np.float32)
            h_de[k, gs:ge] = 1
        b_choices = rng.choice(["Stem", "Branch_A", "Branch_B", "Branch_C"], size=n_broad)
        br_g[n_sig - n_broad :] = b_choices
        t_g[n_sig - n_broad :] = np.where(
            b_choices == "Stem", rng.uniform(0.0, 0.40, n_broad), rng.uniform(0.40, 1.00, n_broad)
        ).astype(np.float32)
        sig_g[n_sig - n_broad :] = rng.uniform(0.22, 0.38, size=n_broad).astype(np.float32)
        h_de[k_tot - 1, n_sig:] = 1  # Basal housekeeping module

        dist_mat = _trifurc_dist_matrix(branches, t_true, br_g, t_g, t_fork=t_fork)
        rate_sig = gene_amp_sig[None, :] * np.exp(-0.5 * (dist_mat / sig_g[None, :]) ** 2)
        cnt_det = _mix_with_housekeeping(rate_sig, n_hk=n_hk, rng=rng, hk_mass_ratio=hk_mass_ratio)

        dom_ctrs = [(db, 0.5 * (t0 + t1)) for db, t0, t1 in domains]
        d_m = _trifurc_dist_matrix(
            branches, t_true,
            np.asarray([c[0] for c in dom_ctrs], dtype=object),
            np.asarray([c[1] for c in dom_ctrs], dtype=np.float32),
            t_fork=t_fork,
        )
        phi_sig = np.exp(-0.5 * (d_m / 0.16) ** 2).astype(np.float32) + 0.002
        phi = np.column_stack([phi_sig, np.full((n_cells, 1), 0.35, dtype=np.float32)])
        phi /= phi.sum(axis=1, keepdims=True)

        gx = np.zeros(n_cells, dtype=np.float32); gy = np.zeros(n_cells, dtype=np.float32)
        ms = branches == "Stem"; gx[ms] = t_true[ms] - t_fork
        for bnm, deg in (("Branch_A", 55.0), ("Branch_B", 0.0), ("Branch_C", -55.0)):
            mb = branches == bnm; r = t_true[mb] - t_fork; rad = np.deg2rad(deg)
            gx[mb] = r * np.cos(rad); gy[mb] = r * np.sin(rad)
        geom = np.column_stack([gx, gy]).astype(np.float32)
        y_strat = np.asarray([f"{b}_{int(min(3, np.floor((tv / t_max) * 4)))}" for b, tv in zip(branches, t_true)], dtype=np.str_)
        gap_start = (branches == "Stem") & (t_true <= 0.18)
        gap_mid = (branches == "Branch_A") & (t_true >= 0.52) & (t_true <= 0.78)
        gap_end = (branches == "Branch_A") & (t_true >= 0.78)
        extra = {"branch": branches.astype(np.str_), "t_star": (t_true / t_max).astype(np.float32)}

    elif name == "sim_hier_tree":
        k_tot = 10
        n_cells = max(n_cells, 3200)
        edge_specs = [
            ("Stem", 0.00, 0.28, (-0.28, 0.00), (0.00, 0.00)),
            ("Mid_1", 0.28, 0.60, (0.00, 0.00), (0.28, 0.22)),
            ("Mid_2", 0.28, 0.60, (0.00, 0.00), (0.28, -0.22)),
            ("Leaf_1A", 0.60, 1.00, (0.28, 0.22), (0.68, 0.44)),
            ("Leaf_1B", 0.60, 1.00, (0.28, 0.22), (0.68, 0.06)),
            ("Leaf_2A", 0.60, 1.00, (0.28, -0.22), (0.68, -0.06)),
            ("Leaf_2B", 0.60, 1.00, (0.28, -0.22), (0.68, -0.44)),
        ]
        lengths = np.asarray([t1 - t0 for _, t0, t1, _, _ in edge_specs], dtype=np.float64)
        counts = np.round(n_cells * lengths / lengths.sum()).astype(int)
        counts[-1] = n_cells - counts[:-1].sum()

        branches = np.empty(n_cells, dtype=object)
        t_true = np.zeros(n_cells, dtype=np.float32)
        geom = np.zeros((n_cells, 2), dtype=np.float32)
        cursor = 0
        for (enm, t0, t1, p0, p1), cnt_e in zip(edge_specs, counts):
            u = rng.uniform(0.0, 1.0, size=cnt_e).astype(np.float32)
            branches[cursor : cursor + cnt_e] = enm
            t_true[cursor : cursor + cnt_e] = t0 + u * (t1 - t0)
            geom[cursor : cursor + cnt_e, 0] = p0[0] + u * (p1[0] - p0[0])
            geom[cursor : cursor + cnt_e, 1] = p0[1] + u * (p1[1] - p0[1])
            cursor += cnt_e

        domains = [
            ("Stem", 0.00, 0.28),
            ("Mid_1", 0.28, 0.60), ("Leaf_1A", 0.60, 0.80), ("Leaf_1A", 0.78, 1.00),
            ("Leaf_1B", 0.60, 0.80), ("Leaf_1B", 0.78, 1.00),
            ("Mid_2", 0.28, 0.60), ("Leaf_2A", 0.60, 0.80), ("Leaf_2A", 0.78, 1.00),
            ("Leaf_2B", 0.60, 0.80), ("Leaf_2B", 0.78, 1.00),
        ]
        h_de = np.zeros((k_tot, n_genes), dtype=np.int32)
        br_g = np.empty(n_sig, dtype=object)
        t_g = np.zeros(n_sig, dtype=np.float32)
        sig_g = np.empty(n_sig, dtype=np.float32)
        n_broad = int(0.35 * n_sig)
        per_m = (n_sig - n_broad) // len(domains)
        for k, (db, t0, t1) in enumerate(domains):
            gs = k * per_m
            ge = (n_sig - n_broad) if k == len(domains) - 1 else (k + 1) * per_m
            br_g[gs:ge] = db
            t_g[gs:ge] = rng.uniform(t0, t1, size=ge - gs).astype(np.float32)
            sig_g[gs:ge] = rng.uniform(0.07, 0.13, size=ge - gs).astype(np.float32)
            h_de[min(k, k_tot - 2), gs:ge] = 1
        b_pool = rng.choice(["Stem", "Mid_1", "Mid_2", "Leaf_1A", "Leaf_1B", "Leaf_2A", "Leaf_2B"], size=n_broad)
        br_g[n_sig - n_broad :] = b_pool
        t_g[n_sig - n_broad :] = np.where(
            b_pool == "Stem", rng.uniform(0.0, 0.28, n_broad),
            np.where(np.isin(b_pool, ["Mid_1", "Mid_2"]), rng.uniform(0.28, 0.60, n_broad), rng.uniform(0.60, 1.00, n_broad)),
        ).astype(np.float32)
        sig_g[n_sig - n_broad :] = rng.uniform(0.22, 0.40, size=n_broad).astype(np.float32)
        h_de[k_tot - 1, n_sig:] = 1

        dist_mat = _hier_dist_matrix(branches, t_true, br_g, t_g)
        rate_sig = gene_amp_sig[None, :] * np.exp(-0.5 * (dist_mat / sig_g[None, :]) ** 2)
        cnt_det = _mix_with_housekeeping(rate_sig, n_hk=n_hk, rng=rng, hk_mass_ratio=hk_mass_ratio)

        phi_ctrs = [
            ("Stem", 0.14), ("Mid_1", 0.44), ("Leaf_1A", 0.72), ("Leaf_1A", 0.90),
            ("Leaf_1B", 0.80), ("Mid_2", 0.44), ("Leaf_2A", 0.72), ("Leaf_2A", 0.90), ("Leaf_2B", 0.80),
        ]
        d_m = _hier_dist_matrix(
            branches, t_true,
            np.asarray([c[0] for c in phi_ctrs], dtype=object),
            np.asarray([c[1] for c in phi_ctrs], dtype=np.float32),
        )
        phi_sig = np.exp(-0.5 * (d_m / 0.15) ** 2).astype(np.float32) + 0.002
        phi = np.column_stack([phi_sig, np.full((n_cells, 1), 0.35, dtype=np.float32)])
        phi /= phi.sum(axis=1, keepdims=True)

        y_strat = np.asarray([f"{b}_{int(min(2, np.floor((tv / 1.00) * 3)))}" for b, tv in zip(branches, t_true)], dtype=np.str_)
        gap_start = (branches == "Stem") & (t_true <= 0.17)
        gap_mid = (branches == "Mid_1") & (t_true >= 0.34) & (t_true <= 0.54)
        gap_end = (branches == "Leaf_1A") & (t_true >= 0.78)
        extra = {"branch": branches.astype(np.str_), "t_star": t_true.astype(np.float32)}

    elif name == "sim_curved_fork":
        # Deep Multi-Wave Curved Bifurcation (S-Fork): high intrinsic rank along curved stem + 2 curved fates
        k_tot = 10
        n_s = int(round(0.46 * n_cells))
        n_a = (n_cells - n_s) // 2
        n_b = n_cells - n_s - n_a
        branches = np.empty(n_cells, dtype=object)
        t_true = np.zeros(n_cells, dtype=np.float32)
        branches[:n_s] = "Stem"; t_true[:n_s] = rng.uniform(0.0, 0.50, n_s)
        branches[n_s : n_s + n_a] = "Arm_A"; t_true[n_s : n_s + n_a] = rng.uniform(0.50, 1.00, n_a)
        branches[n_s + n_a :] = "Arm_B"; t_true[n_s + n_a :] = rng.uniform(0.50, 1.00, n_b)

        gx = np.zeros(n_cells, dtype=np.float32); gy = np.zeros(n_cells, dtype=np.float32)
        ms = branches == "Stem"
        gx[ms] = t_true[ms] - 0.50
        gy[ms] = 0.14 * np.sin(t_true[ms] * 2.4 * np.pi)
        ma, mb = branches == "Arm_A", branches == "Arm_B"
        da, db = t_true[ma] - 0.50, t_true[mb] - 0.50
        y_junc = float(0.14 * np.sin(1.2 * np.pi))
        gx[ma] = da * np.cos(0.75); gy[ma] = da * np.sin(0.75) + y_junc
        gx[mb] = db * np.cos(-0.75); gy[mb] = db * np.sin(-0.75) + y_junc
        geom = np.column_stack([gx, gy]).astype(np.float32)

        bmap = {"Stem": 0, "Arm_A": 1, "Arm_B": 2}
        br_g = rng.choice(["Stem", "Arm_A", "Arm_B"], size=n_sig, p=[0.46, 0.27, 0.27])
        s_g = np.where(br_g == "Stem", rng.uniform(0.0, 0.50, n_sig), rng.uniform(0.50, 1.00, n_sig)).astype(np.float32)
        sig_g = rng.uniform(0.032, 0.062, size=n_sig).astype(np.float32)
        bc = np.asarray([bmap[x] for x in branches], dtype=np.int8)[:, None]
        bg = np.asarray([bmap[x] for x in br_g], dtype=np.int8)[None, :]
        same = (bc == bg) | (bc == 0) | (bg == 0)
        dist_mat = np.where(same, np.abs(t_true[:, None] - s_g[None, :]), (t_true[:, None] - 0.50) + (s_g[None, :] - 0.50)).astype(np.float32)

        rate_sig = gene_amp_sig[None, :] * np.exp(-0.5 * (dist_mat / sig_g[None, :]) ** 2)
        cnt_det = _mix_with_housekeeping(rate_sig, n_hk=n_hk, rng=rng, hk_mass_ratio=hk_mass_ratio)

        phi_ctrs = [
            ("Stem", 0.08), ("Stem", 0.24), ("Stem", 0.40),
            ("Arm_A", 0.60), ("Arm_A", 0.76), ("Arm_A", 0.92),
            ("Arm_B", 0.60), ("Arm_B", 0.76), ("Arm_B", 0.92),
        ]
        bm_c = np.asarray([bmap[c[0]] for c in phi_ctrs], dtype=np.int8)[None, :]
        tm_c = np.asarray([c[1] for c in phi_ctrs], dtype=np.float32)[None, :]
        same_m = (bc == bm_c) | (bc == 0) | (bm_c == 0)
        d_m = np.where(same_m, np.abs(t_true[:, None] - tm_c), (t_true[:, None] - 0.50) + (tm_c - 0.50)).astype(np.float32)
        phi_sig = np.exp(-0.5 * (d_m / 0.11) ** 2).astype(np.float32) + 0.002
        phi = np.column_stack([phi_sig, np.full((n_cells, 1), 0.35, dtype=np.float32)])
        phi /= phi.sum(axis=1, keepdims=True)

        h_de = np.zeros((k_tot, n_genes), dtype=np.int32)
        for gi in range(n_sig):
            # Assign each developmental gene to nearest domain center
            d_gi = [abs(float(s_g[gi]) - ct) if (br_g[gi] == cb or br_g[gi] == "Stem" or cb == "Stem") else (float(s_g[gi]) - 0.5) + (ct - 0.5) for cb, ct in phi_ctrs]
            h_de[int(np.argmin(d_gi)), gi] = 1
        h_de[k_tot - 1, n_sig:] = 1

        y_strat = np.asarray([f"{b}_{min(3, int(v * 4))}" for b, v in zip(branches, t_true)], dtype=np.str_)
        gap_start = (branches == "Stem") & (t_true <= 0.14)
        gap_mid = (branches == "Stem") & (t_true >= 0.22) & (t_true <= 0.42)
        gap_end = (branches == "Arm_A") & (t_true >= 0.80)
        extra = {"branch": branches.astype(np.str_), "t_star": t_true.astype(np.float32)}

    elif name == "sim_cycle_exit":
        # Splatter-grade Closed Cell Cycle Ring + Short Differentiation Exit Arm (arm_len=1.8, k_true=11)
        k_tot = 11
        n_ring = int(0.72 * n_cells)
        n_arm = n_cells - n_ring
        th = rng.uniform(0.0, 2.0 * np.pi, size=n_ring).astype(np.float32)
        s_arm = rng.uniform(0.0, 1.8, size=n_arm).astype(np.float32)
        gx = np.concatenate([np.cos(th), 1.0 + s_arm]).astype(np.float32)
        gy = np.concatenate([np.sin(th), np.zeros(n_arm, dtype=np.float32)]).astype(np.float32)
        geom = np.column_stack([gx, gy]).astype(np.float32)
        is_arm = np.concatenate([np.zeros(n_ring, dtype=bool), np.ones(n_arm, dtype=bool)])
        t_true = np.concatenate([th / (2.0 * np.pi), 1.0 + s_arm / 1.8]).astype(np.float32)

        n_rg = int(0.72 * n_sig)
        n_ag = n_sig - n_rg
        th_g = rng.uniform(0.0, 2.0 * np.pi, size=n_rg).astype(np.float32)
        s_g = rng.uniform(0.0, 1.8, size=n_ag).astype(np.float32)

        d_rr = np.minimum(np.abs(th[:, None] - th_g[None, :]), 2.0 * np.pi - np.abs(th[:, None] - th_g[None, :]))
        d_r0 = np.minimum(th, 2.0 * np.pi - th)
        d_g0 = np.minimum(th_g, 2.0 * np.pi - th_g)
        d_ra = d_r0[:, None] + s_g[None, :]
        d_ar = s_arm[:, None] + d_g0[None, :]
        d_aa = np.abs(s_arm[:, None] - s_g[None, :])
        dist_mat = np.block([[d_rr, d_ra], [d_ar, d_aa]]).astype(np.float32)
        sig_g = np.concatenate([
            rng.uniform(0.24, 0.42, size=n_rg),
            rng.uniform(0.22, 0.36, size=n_ag),
        ]).astype(np.float32)
        rate_sig = gene_amp_sig[None, :] * np.exp(-0.5 * (dist_mat / sig_g[None, :]) ** 2)
        cnt_det = _mix_with_housekeeping(rate_sig, n_hk=n_hk, rng=rng, hk_mass_ratio=hk_mass_ratio)

        th_c = np.linspace(0.0, 2.0 * np.pi, 7, endpoint=False, dtype=np.float32)
        s_c = np.array([0.45, 1.05, 1.60], dtype=np.float32)
        d_c0 = np.minimum(th_c, 2.0 * np.pi - th_c)
        dm_rr = np.minimum(np.abs(th[:, None] - th_c[None, :]), 2.0 * np.pi - np.abs(th[:, None] - th_c[None, :]))
        dm_ra = d_r0[:, None] + s_c[None, :]
        dm_ar = s_arm[:, None] + d_c0[None, :]
        dm_aa = np.abs(s_arm[:, None] - s_c[None, :])
        d_m = np.block([[dm_rr, dm_ra], [dm_ar, dm_aa]]).astype(np.float32)
        phi_sig = np.exp(-0.5 * (d_m / 0.55) ** 2).astype(np.float32) + 0.002
        phi = np.column_stack([phi_sig, np.full((n_cells, 1), 0.35, dtype=np.float32)])
        phi /= phi.sum(axis=1, keepdims=True)

        h_de = np.zeros((k_tot, n_genes), dtype=np.int32)
        for gi in range(n_rg):
            dg_r = np.minimum(np.abs(th_g[gi] - th_c), 2.0 * np.pi - np.abs(th_g[gi] - th_c))
            h_de[int(np.argmin(dg_r)), gi] = 1
        for gi in range(n_ag):
            h_de[7 + int(np.argmin(np.abs(s_g[gi] - s_c))), n_rg + gi] = 1
        h_de[k_tot - 1, n_sig:] = 1

        y_strat = np.concatenate([
            np.asarray([f"Ring_{q}" for q in np.digitize(th / (2.0 * np.pi), [0.25, 0.5, 0.75])]),
            np.asarray([f"Arm_{q}" for q in np.digitize(s_arm / 1.8, [0.33, 0.67])]),
        ]).astype(np.str_)
        s_arm_full = np.concatenate([np.full(n_ring, -1.0, dtype=np.float32), s_arm])
        th_full = np.concatenate([th, np.full(n_arm, -1.0, dtype=np.float32)])
        d_r0_full = np.concatenate([d_r0, np.full(n_arm, 99.0, dtype=np.float32)])
        gap_start = (~is_arm) & (th_full >= 0.75 * np.pi) & (th_full <= 1.25 * np.pi)
        gap_mid = is_arm & (s_arm_full >= 0.45) & (s_arm_full <= 1.15)
        gap_end = is_arm & (s_arm_full >= 1.25)
        extra = {
            "branch": np.where(is_arm, "Arm", "Ring").astype(np.str_),
            "t_star": t_true,
            "is_arm": is_arm,
            "th_full": th_full,
            "s_arm_full": s_arm_full,
            "d_r0_full": d_r0_full,
        }

    elif name == "sim_swiss_roll":
        k_tot = 10
        u_arc = rng.uniform(0.0, 1.0, size=n_cells).astype(np.float32)
        t0_a, t1_a = 1.5 * np.pi, 4.5 * np.pi
        t_ang = np.sqrt(t0_a**2 + u_arc * (t1_a**2 - t0_a**2)).astype(np.float32)
        h_wid = rng.uniform(0.0, 1.0, size=n_cells).astype(np.float32)
        scale = 6.0
        p3d = np.column_stack([
            (t_ang * np.cos(t_ang)) / scale, (15.0 * h_wid) / scale, (t_ang * np.sin(t_ang)) / scale,
        ]).astype(np.float32)

        ug = rng.uniform(0.0, 1.0, size=n_sig).astype(np.float32)
        hg = rng.uniform(0.0, 1.0, size=n_sig).astype(np.float32)
        ang_g = np.sqrt(t0_a**2 + ug * (t1_a**2 - t0_a**2)).astype(np.float32)
        gene_pts = np.column_stack([
            (ang_g * np.cos(ang_g)) / scale, (15.0 * hg) / scale, (ang_g * np.sin(ang_g)) / scale,
        ]).astype(np.float32)
        gene_sig = rng.uniform(0.30, 0.42, size=n_sig).astype(np.float32)

        diff = p3d[:, None, :] - gene_pts[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        rate_sig = gene_amp_sig[None, :] * np.exp(-0.5 * dist2 / (gene_sig[None, :] ** 2))
        cnt_det = _mix_with_housekeeping(rate_sig, n_hk=n_hk, rng=rng, hk_mass_ratio=hk_mass_ratio)

        t_edges = np.linspace(0.0, 1.0, 10, dtype=np.float32)
        mod_ctrs = 0.5 * (t_edges[:-1] + t_edges[1:])
        phi_sig = np.exp(-0.5 * ((u_arc[:, None] - mod_ctrs[None, :]) / 0.12) ** 2).astype(np.float32) + 0.003
        phi = np.column_stack([phi_sig, np.full((n_cells, 1), 0.35, dtype=np.float32)])
        phi /= phi.sum(axis=1, keepdims=True)

        h_de = np.zeros((k_tot, n_genes), dtype=np.int32)
        for gi in range(n_sig):
            h_de[int(np.argmin(np.abs(ug[gi] - mod_ctrs))), gi] = 1
        h_de[k_tot - 1, n_sig:] = 1

        geom = np.column_stack([u_arc, 0.22 * h_wid]).astype(np.float32)
        y_strat = np.asarray([f"Roll_{min(9, int(tv * 10))}" for tv in u_arc], dtype=np.str_)
        t_true = u_arc
        gap_start = u_arc <= 0.15
        gap_mid = (u_arc >= 0.42) & (u_arc <= 0.58)
        gap_end = u_arc >= 0.85
        extra = {"t_star": u_arc, "h_wid": h_wid, "p3d": p3d}
    else:
        raise ValueError(f"Unknown synthetic manifold: {name}")

    bcv, log_lib, lib_sd = NOISE_SPECS[noise_level]
    cnt_obs, x_obs = apply_nb_noise(cnt_det, bcv=bcv, log_lib=log_lib, lib_sd=lib_sd, seed=seed + 1900)
    x_clean = np.log1p(cnt_det).astype(np.float32)

    h_oracle = np.zeros((k_tot, n_genes), dtype=np.float32)
    for k in range(k_tot):
        wk = phi[:, k]
        h_oracle[k] = (wk[:, None] * x_clean).sum(axis=0) / max(float(wk.sum()), 1e-8)
    h_oracle /= np.maximum(h_oracle.sum(axis=1, keepdims=True), 1e-12)
    c_star_bar, h_star_bar, _ = l1_normalize_ch(phi, h_oracle)

    splits = _stratified_split(y_strat, seed=seed + 500, tr_frac=0.70, va_frac=0.10)
    tr, va, te = splits == "train", splits == "validation", splits == "test"

    return {
        "name": name,
        "seed": seed,
        "noise_level": noise_level,
        "k_true": k_tot,
        "x_all": x_obs,
        "cnt_all": cnt_obs,
        "cnt_det": cnt_det,
        "x_tr": x_obs[tr],
        "x_va": x_obs[va],
        "x_te": x_obs[te],
        "cnt_tr": cnt_obs[tr],
        "cnt_va": cnt_obs[va],
        "cnt_te": cnt_obs[te],
        "c_star_all": c_star_bar,
        "c_star_tr": c_star_bar[tr],
        "c_star_va": c_star_bar[va],
        "c_star_te": c_star_bar[te],
        "h_star": h_star_bar,
        "h_de": h_de,
        "t_all": t_true,
        "t_tr": t_true[tr],
        "t_va": t_true[va],
        "t_te": t_true[te],
        "geom_all": geom,
        "geom_tr": geom[tr],
        "geom_va": geom[va],
        "geom_te": geom[te],
        "y_all": y_strat,
        "y_tr": y_strat[tr],
        "y_va": y_strat[va],
        "y_te": y_strat[te],
        "tr_mask": tr,
        "va_mask": va,
        "te_mask": te,
        "gap_start": gap_start,
        "gap_mid": gap_mid,
        "gap_end": gap_end,
        **extra,
    }


generate_manifold_sim = generate_complex_manifold


def load_real_dataset(name: str, load_counts: bool = False) -> dict:
    """Load preprocessed leak-free continuous single-cell dataset from data/."""
    ds_dir = DATA_DIR / name
    adata = ad.read_h5ad(ds_dir / "model_input.h5ad")
    labels_df = pd.read_csv(ds_dir / "labels_for_evaluation.csv")
    if len(labels_df) != adata.n_obs:
        raise RuntimeError(f"{name}: label rows {len(labels_df)} != n_obs {adata.n_obs}")

    x_log1p = _to_dense_f32(adata.X)
    gene_names = np.asarray(adata.var_names.astype(str).tolist(), dtype=np.str_)
    cell_ids = np.asarray(adata.obs_names.astype(str).tolist(), dtype=np.str_)
    y_col = "cell_type" if "cell_type" in labels_df.columns else "embryonic_day_str"
    y_all = np.asarray(labels_df[y_col].astype(str).tolist(), dtype=np.str_)

    if "split" in labels_df.columns:
        split = np.asarray(labels_df["split"].astype(str).tolist(), dtype=np.str_)
    else:
        sm = pd.read_csv(ds_dir / "split_manifest.csv")
        if sm["cell_id"].astype(str).tolist() != cell_ids.tolist():
            sm = sm.set_index("cell_id").loc[cell_ids].reset_index()
        split = np.asarray(sm["split"].astype(str).tolist(), dtype=np.str_)

    dpt = np.asarray(labels_df["dpt_pseudotime"].values, dtype=np.float32) if "dpt_pseudotime" in labels_df else None
    out = {
        "name": name,
        "x_log1p": x_log1p,
        "y_all": y_all,
        "gene_names": gene_names,
        "cell_ids": cell_ids,
        "split": split,
        "dpt_pseudotime": dpt,
        "labels_df": labels_df,
    }
    if load_counts and "counts" in adata.layers:
        out["counts"] = _to_dense_f32(adata.layers["counts"])
    return out
