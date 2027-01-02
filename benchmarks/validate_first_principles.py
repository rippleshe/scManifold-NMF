"""Strict validation-split screening of zero-patch, 2-term, same-batch scResNMF formulations.

Evaluates strictly on:
  1. 10% validation splits of the 5 real developmental/hematopoietic cohorts (zero test contact).
  2. Validation partitions of the 4 synthetic trajectories (including Swiss Roll).
  3. Disjoint-seed (seed=200) disconnected missing-stage validation bridges (HierTree, Cycle, SwissRoll)
     to verify bounded intrinsic kernels never collapse across zero-cell voids.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "results" / "validation"
VAL_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scresnmf.init import as_nonneg_dense_f32, nndsvd_init
from scresnmf.manifold import deconvolve_programs, memberships
from benchmarks.jbhi.data import (
    NOISE_SPECS,
    SYNTHETIC_DATASETS,
    apply_nb_noise,
    generate_complex_manifold,
    load_real_dataset,
)
from benchmarks.jbhi.metrics import (
    CachedDiffusionEvaluator,
    CachedManifoldEvaluator,
    gap_train_cross_demap,
    h_intrinsic_summary,
    hvg_cosine_ref,
    load_pathway_libraries,
    marker_specificity_continuous,
    rare_celltype_recall_summary,
    reference_pca_coords,
    row_l2,
    run_unified_ora,
    stability_multik,
    stratified_bootstrap_r2,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REAL_RANKS = {
    "pancreas": 10,
    "pancreas_e12_e15": 12,
    "bonemarrow": 12,
    "paul15": 12,
    "embryoid_body": 14,
}


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def _entropic_sym_affinity(u: torch.Tensor) -> torch.Tensor:
    """Graph-free row-min-shifted entropic affinity S = D^{-1/2} A D^{-1/2}."""
    b = int(u.shape[0])
    eye_b = torch.eye(b, device=u.device, dtype=torch.bool)
    d2 = (1.0 - (u @ u.T)).clamp_min(0.0)
    d_min = d2.masked_fill(eye_b, float("inf")).min(dim=1, keepdim=True).values
    d_shift = (d2 - d_min).masked_fill(eye_b, float("inf"))

    target_h = math.log(max(math.log(max(b, 3)), 2.0))
    lo = torch.full((b, 1), 1e-3, device=u.device, dtype=torch.float32)
    med = torch.median(d_shift.masked_fill(eye_b, 0.0), dim=1, keepdim=True).values.clamp_min(1e-5)
    hi = (60.0 / med).clamp_min(1e4)
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        logits = (-mid * d_shift).masked_fill(eye_b, -1e9)
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        ent = -(p * logp).sum(dim=1, keepdim=True)
        too_high = ent > target_h
        lo = torch.where(too_high, mid, lo)
        hi = torch.where(too_high, hi, mid)

    beta = 0.5 * (lo + hi)
    p_dir = F.softmax((-beta * d_shift).masked_fill(eye_b, -1e9), dim=1)
    a_mat = 0.5 * (p_dir + p_dir.T)
    inv_sqrt = a_mat.sum(dim=1, keepdim=True).clamp_min(1e-12).rsqrt()
    return a_mat * inv_sqrt * inv_sqrt.T


@torch.no_grad()
def _closed_form_sym_affinity(u: torch.Tensor) -> torch.Tensor:
    """Zero-bisection closed-form row-min-shifted softmax affinity S = D^{-1/2} A D^{-1/2}."""
    b = int(u.shape[0])
    eye_b = torch.eye(b, device=u.device, dtype=torch.bool)
    d2 = (1.0 - (u @ u.T)).clamp_min(0.0)
    d_min = d2.masked_fill(eye_b, float("inf")).min(dim=1, keepdim=True).values
    d_shift = (d2 - d_min).masked_fill(eye_b, float("inf"))
    off_std = d2[~eye_b].std(unbiased=False).clamp_min(1e-6)
    tau = math.sqrt(math.log(max(b - 1, 2))) / float(off_std.item())
    p_dir = F.softmax((-tau * d_shift).masked_fill(eye_b, -1e9), dim=1)
    a_mat = 0.5 * (p_dir + p_dir.T)
    inv_sqrt = a_mat.sum(dim=1, keepdim=True).clamp_min(1e-12).rsqrt()
    return a_mat * inv_sqrt * inv_sqrt.T


@torch.no_grad()
def _resolvent_green(s32: torch.Tensor, n_components: int) -> torch.Tensor:
    """Symmetric positive-definite M-matrix resolvent G = ((alpha + 1)I - S)^{-1} in FP32."""
    b = int(s32.shape[0])
    evals = torch.linalg.eigvalsh(s32)
    k_eff = min(max(int(n_components), 1), max(b - 2, 1))
    lam_k = float(evals[b - 1 - k_eff].clamp(min=-0.99, max=0.9999).item())
    alpha = max(1.0 - lam_k, 1e-4)
    eye = torch.eye(b, device=s32.device, dtype=torch.float32)
    m_mat = (alpha + 1.0) * eye - s32
    try:
        chol = torch.linalg.cholesky(m_mat)
        g_mat = torch.cholesky_inverse(chol)
    except RuntimeError:
        g_mat = torch.linalg.solve(m_mat, eye)
    g_mat = 0.5 * (g_mat + g_mat.T)
    return g_mat.clamp_min(0.0)


@torch.no_grad()
def _bounded_kernel(u: torch.Tensor, n_components: int, kernel_kind: str) -> torch.Tensor:
    """Build strictly bounded symmetric PSD positive-orthant kernel K in [0, 1]^{b x b} with diag=1."""
    b = int(u.shape[0])
    if kernel_kind == "cos":
        k_mat = (u @ u.T).clamp(-1.0, 1.0)
        k_mat.fill_diagonal_(1.0)
        return k_mat
    if kernel_kind in ("res_cos", "res_norm"):
        s32 = _entropic_sym_affinity(u)
        g_mat = _resolvent_green(s32, n_components)
        if kernel_kind == "res_cos":
            psi = F.normalize(g_mat, p=2, dim=1)
            k_mat = (psi @ psi.T).clamp(0.0, 1.0)
        else:
            d_inv = g_mat.diagonal().clamp_min(1e-12).rsqrt()
            k_mat = (g_mat * d_inv.unsqueeze(1) * d_inv.unsqueeze(0)).clamp(0.0, 1.0)
        k_mat.fill_diagonal_(1.0)
        return k_mat
    if kernel_kind in ("diff_cf8", "diff_ent8"):
        s32 = _closed_form_sym_affinity(u) if kernel_kind == "diff_cf8" else _entropic_sym_affinity(u)
        # 3 repeated squarings -> S^8, zero eigensolve, zero Cholesky
        m = s32 @ s32
        m = m @ m
        m = m @ m
        psi = F.normalize(m.clamp_min(0.0), p=2, dim=1)
        k_mat = (psi @ psi.T).clamp(0.0, 1.0)
        k_mat.fill_diagonal_(1.0)
        return k_mat
    if kernel_kind == "res_cf_cos":
        s32 = _closed_form_sym_affinity(u)
        g_mat = _resolvent_green(s32, n_components)
        psi = F.normalize(g_mat, p=2, dim=1)
        k_mat = (psi @ psi.T).clamp(0.0, 1.0)
        k_mat.fill_diagonal_(1.0)
        return k_mat
    if kernel_kind == "res_log_bounded":
        # Bounded Screened-Poisson geodesic distance in [0, ln(b+1)]:
        # D_tilde(i,j) = -ln(G_ij / sqrt(G_ii G_jj) + 1/b) + ln(1 + 1/b)
        s32 = _entropic_sym_affinity(u)
        g_mat = _resolvent_green(s32, n_components)
        d_inv = g_mat.diagonal().clamp_min(1e-12).rsqrt()
        g_norm = (g_mat * d_inv.unsqueeze(1) * d_inv.unsqueeze(0)).clamp(0.0, 1.0)
        floor = 1.0 / float(b)
        dist = (math.log(1.0 + floor) - torch.log(g_norm + floor)).clamp_min(0.0)
        dist.fill_diagonal_(0.0)
        return dist
    if kernel_kind == "res_log_b2":
        # Pairwise-uniform bounded Screened-Poisson geodesic distance in [0, ln(b^2 + 1)]:
        # D_tilde(i,j) = ln(1 + 1/b^2) - ln(G_ij / sqrt(G_ii G_jj) + 1/b^2)
        s32 = _entropic_sym_affinity(u)
        g_mat = _resolvent_green(s32, n_components)
        d_inv = g_mat.diagonal().clamp_min(1e-12).rsqrt()
        g_norm = (g_mat * d_inv.unsqueeze(1) * d_inv.unsqueeze(0)).clamp(0.0, 1.0)
        floor = 1.0 / float(b * b)
        dist = (math.log(1.0 + floor) - torch.log(g_norm + floor)).clamp_min(0.0)
        dist.fill_diagonal_(0.0)
        return dist
    if kernel_kind in ("diff_ent_pot", "diff_cf_pot"):
        # Zero-eigensolve, zero-Cholesky Markov diffusion potential distance (P^8 with 1/b floor)
        s32 = _entropic_sym_affinity(u) if kernel_kind == "diff_ent_pot" else _closed_form_sym_affinity(u)
        p_row = s32 / s32.sum(dim=1, keepdim=True).clamp_min(1e-12)
        p2 = p_row @ p_row
        p4 = p2 @ p2
        p8 = p4 @ p4
        floor = 1.0 / float(b)
        u_pot = -torch.log(p8.clamp_min(0.0) + floor)
        dist = torch.cdist(u_pot, u_pot, p=2.0).clamp_min(0.0)
        dist.fill_diagonal_(0.0)
        return dist
    if kernel_kind == "diff_ent_log":
        # Zero-eigensolve, zero-Cholesky bounded log-diffusion distance from S^8 with 1/b floor
        s32 = _entropic_sym_affinity(u)
        m = s32 @ s32
        m = m @ m
        m = m @ m
        m = 0.5 * (m + m.T)
        d_inv = m.diagonal().clamp_min(1e-12).rsqrt()
        g_norm = (m * d_inv.unsqueeze(1) * d_inv.unsqueeze(0)).clamp(0.0, 1.0)
        floor = 1.0 / float(b)
        dist = (math.log(1.0 + floor) - torch.log(g_norm + floor)).clamp_min(0.0)
        dist.fill_diagonal_(0.0)
        return dist
    raise ValueError(kernel_kind)


def fit_candidate(
    x_np: np.ndarray,
    k: int,
    seed: int,
    variant: str,
    batch_size: int = 1024,
    steps: int = 250,
) -> dict:
    """Fit a strictly 2-term, zero-weight, same-batch candidate model."""
    t0 = time.perf_counter()
    x = as_nonneg_dense_f32(x_np)
    rng = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.nn.Parameter(nndsvd_init(x, k, seed=seed, dev=DEV).T.contiguous())
    opt = torch.optim.Adam([w], lr=0.002)

    train = torch.as_tensor(x, device=DEV)
    n = int(len(x))
    centered = train - train.mean(0)
    direction = F.normalize(centered)
    scale = centered.square().mean().clamp_min(1e-12)
    size = min(int(batch_size), n)
    n_parts = 1 if size >= n else math.ceil(n / size)

    spec_map = {
        "C0_CosKL": ("cos", "kl"),
        "C1_ResCos_UV": ("res_cos", "uv"),
        "C2_ResNorm_UV": ("res_norm", "uv"),
        "C3_ResCos_KL": ("res_cos", "kl"),
        "C4_ResNorm_KL": ("res_norm", "kl"),
        "C5_ResCos_CKA": ("res_cos", "cka"),
        "C6_DiffCF8_UV": ("diff_cf8", "uv"),
        "C7_DiffEnt8_UV": ("diff_ent8", "uv"),
        "C8_ResCFCos_UV": ("res_cf_cos", "uv"),
        "C9_ResNorm_CKA": ("res_norm", "cka"),
        # Bounded log-potential / bounded resolvent single-loss 2-term candidates
        "P1_BRes_SqCorr": ("res_log_bounded", "dist_sqcorr"),
        "P2_BRes_LinCorr": ("res_log_bounded", "dist_lincorr"),
        "P3_BRes_UV": ("res_log_bounded", "dist_uv"),
        "P4_BRes_KL": ("res_log_bounded", "dist_kl"),
        "P5_DiffPot_SqCorr": ("diff_ent_pot", "dist_sqcorr"),
        "P6_DiffPot_LinCorr": ("diff_ent_pot", "dist_lincorr"),
        "P7_DiffPot_UV": ("diff_ent_pot", "dist_uv"),
        "P8_DiffLog_LinCorr": ("diff_ent_log", "dist_lincorr"),
        "P9_DiffCFPot_LinCorr": ("diff_cf_pot", "dist_lincorr"),
        # Stage 1C: Pairwise-uniform 1/b^2 bounded resolvent + single local+global geometric loss
        "Q1_ResB2_CauchyKL": ("res_log_b2", "cauchy_kl"),
        "Q2_ResB2_Sammon": ("res_log_b2", "sammon"),
        "Q3_ResB2_SqrtCorr": ("res_log_b2", "sqrt_corr"),
        "Q4_ResB2_LogCorr": ("res_log_b2", "log_corr"),
        "Q5_ResB2_LinCorr": ("res_log_b2", "dist_lincorr"),
        "Q6_ResB2_SqrtUV": ("res_log_b2", "sqrt_uv"),
        # Stage 1D: Exact dimensionless variance-normalized Sammon-UV, Kruskal Stress-UV, and quadratic-decaying corr
        "S1_SammonUV_b2": ("res_log_b2", "sammon_uv"),
        "S2_SammonUV_b": ("res_log_bounded", "sammon_uv"),
        "S3_SqSqrtCorr_b2": ("res_log_b2", "sq_sqrt_corr"),
        "S4_SqLogCorr_b2": ("res_log_b2", "sq_log_corr"),
        "S5_StressUV_b2": ("res_log_b2", "stress_uv"),
        "S6_StressUV_b": ("res_log_bounded", "stress_uv"),
        # Stage 1E: Homogeneous L2 / Root-Stress 2-term formulas (Kruskal Stress-1 & Root-Sammon)
        "R1_RootSammon_b2": ("res_log_b2", "root_sammon"),
        "R2_KruskalStress_b2": ("res_log_b2", "kruskal_stress"),
        "R3_RmsRecon_RootSammon": ("res_log_b2", "rms_root_sammon"),
        "R4_RmsRecon_Kruskal": ("res_log_b2", "rms_kruskal"),
    }
    kernel_kind, loss_kind = spec_map[variant]

    # Full-coverage disjoint partitions so reconstruction and alignment share the EXACT same batch
    diag = torch.eye(size, dtype=torch.bool, device=DEV)
    off = ~diag
    s_scale = math.sqrt(math.log(max(size - 1, 2)))

    part_idx: list[torch.Tensor] = []
    part_payload: list[dict] = []
    with torch.no_grad():
        perm = torch.randperm(n, generator=rng, device=DEV)
        for pi in range(n_parts):
            pos = torch.arange(pi * size, (pi + 1) * size, device=DEV) % n
            idx = perm[pos]
            part_idx.append(idx)
            k_mat = _bounded_kernel(direction[idx], k, kernel_kind)
            k_off = k_mat[off]
            if loss_kind == "uv":
                k_var = k_off.var(unbiased=False).clamp_min(1e-8)
                part_payload.append({"k_off": k_off, "k_var": k_var})
            elif loss_kind == "cka":
                kc = k_off - k_off.mean()
                part_payload.append({"k_unit": kc / kc.norm().clamp_min(1e-12)})
            elif loss_kind == "kl":
                sig = k_off.std(unbiased=False).clamp_min(1e-6)
                tau = s_scale / float(sig.item())
                lx = (tau * k_mat).masked_fill(diag, -1e9)
                p = F.softmax(lx, dim=1)
                log_p = F.log_softmax(lx, dim=1)
                ent = (-(p * log_p).sum(dim=1).mean()).clamp_min(1e-6)
                part_payload.append({"p": p, "log_p": log_p, "ent": ent, "tau": tau})
            elif loss_kind in ("dist_sqcorr", "dist_lincorr"):
                kc = k_off - k_off.mean()
                part_payload.append({"d_unit": kc / kc.norm().clamp_min(1e-12)})
            elif loss_kind == "dist_uv":
                # Scale-matched bounded distance in [0, 1] vs chord distance D_C / sqrt(2) in [0, 1]
                d_max = k_off.max().clamp_min(1e-6)
                d_norm = k_off / d_max
                d_var = d_norm.var(unbiased=False).clamp_min(1e-8)
                part_payload.append({"d_norm": d_norm, "d_var": d_var})
            elif loss_kind == "dist_kl":
                d_max = k_off.max().clamp_min(1e-6)
                d_mat01 = k_mat / d_max
                sig = d_mat01[off].std(unbiased=False).clamp_min(1e-6)
                tau = s_scale / float(sig.item())
                lx = (-tau * d_mat01).masked_fill(diag, -1e9)
                p = F.softmax(lx, dim=1)
                log_p = F.log_softmax(lx, dim=1)
                ent = (-(p * log_p).sum(dim=1).mean()).clamp_min(1e-6)
                part_payload.append({"p": p, "log_p": log_p, "ent": ent, "tau": tau})
            elif loss_kind == "cauchy_kl":
                d_rms = k_off.square().mean().sqrt().clamp_min(1e-6)
                d_hat = k_mat / d_rms
                # Scale by natural entropy factor so Cauchy kernel sharpens locally while keeping 1/d^2 global tails
                lx = (-torch.log1p((s_scale * d_hat).square())).masked_fill(diag, -1e9)
                p = F.softmax(lx, dim=1)
                log_p = F.log_softmax(lx, dim=1)
                ent = (-(p * log_p).sum(dim=1).mean()).clamp_min(1e-6)
                part_payload.append({"p": p, "log_p": log_p, "ent": ent})
            elif loss_kind == "sammon":
                d_mean = k_off.mean().clamp_min(1e-6)
                d_hat = (k_off / d_mean).clamp_min(1e-4)
                part_payload.append({"d_hat": d_hat, "d_sum": d_hat.sum().clamp_min(1e-6)})
            elif loss_kind == "sqrt_corr":
                ds = k_off.clamp_min(0.0).sqrt()
                dc_s = ds - ds.mean()
                part_payload.append({"d_unit": dc_s / dc_s.norm().clamp_min(1e-12)})
            elif loss_kind == "log_corr":
                d_mean = k_off.mean().clamp_min(1e-6)
                dl = torch.log1p(k_off / d_mean)
                dl_c = dl - dl.mean()
                part_payload.append({"d_unit": dl_c / dl_c.norm().clamp_min(1e-12)})
            elif loss_kind == "sqrt_uv":
                d_mean = k_off.mean().clamp_min(1e-6)
                ds = (k_off / d_mean).clamp_min(0.0).sqrt()
                d_var = ds.var(unbiased=False).clamp_min(1e-8)
                part_payload.append({"d_sqrt": ds, "d_var": d_var})
            elif loss_kind == "sammon_uv":
                # Exact dimensionless unexplained Sammon variance: equals 1 for constant D_C, 0 for exact isometry
                d_mean = k_off.mean().clamp_min(1e-6)
                d_hat = (k_off / d_mean).clamp_min(1e-4)
                w_inv = 1.0 / d_hat
                d_harm = float(d_hat.numel()) / w_inv.sum().clamp_min(1e-6)
                w_var = (w_inv * (d_hat - d_harm).square()).sum().clamp_min(1e-8)
                part_payload.append({"d_hat": d_hat, "w_inv": w_inv, "w_var": w_var})
            elif loss_kind == "stress_uv":
                # Exact dimensionless unexplained metric variance (squared Kruskal Stress-1)
                d_mean = k_off.mean().clamp_min(1e-6)
                d_hat = k_off / d_mean
                d_var = d_hat.var(unbiased=False).clamp_min(1e-8)
                part_payload.append({"d_hat": d_hat, "d_var": d_var})
            elif loss_kind == "sq_sqrt_corr":
                ds = k_off.clamp_min(0.0).sqrt()
                dc_s = ds - ds.mean()
                part_payload.append({"d_unit": dc_s / dc_s.norm().clamp_min(1e-12)})
            elif loss_kind == "sq_log_corr":
                d_mean = k_off.mean().clamp_min(1e-6)
                dl = torch.log1p(k_off / d_mean)
                dl_c = dl - dl.mean()
                part_payload.append({"d_unit": dl_c / dl_c.norm().clamp_min(1e-12)})
            elif loss_kind in ("root_sammon", "rms_root_sammon"):
                d_mean = k_off.mean().clamp_min(1e-6)
                d_hat = (k_off / d_mean).clamp_min(1e-4)
                part_payload.append({"d_hat": d_hat, "d_sum": d_hat.sum().clamp_min(1e-6)})
            elif loss_kind in ("kruskal_stress", "rms_kruskal"):
                d_mean = k_off.mean().clamp_min(1e-6)
                d_hat = k_off / d_mean
                part_payload.append({"d_hat": d_hat, "d_sq_sum": d_hat.square().sum().clamp_min(1e-6)})

    for st in range(steps):
        pi = st % n_parts
        idx = part_idx[pi]
        batch = train[idx]
        c = memberships(batch, w)
        h = deconvolve_programs(c.detach(), batch, steps=25)
        recon_loss = (c @ h - batch).square().mean() / scale

        cc = c @ c.T
        pl = part_payload[pi]
        if loss_kind == "uv":
            geo_loss = (cc[off] - pl["k_off"]).square().mean() / pl["k_var"]
        elif loss_kind == "cka":
            cc_off = cc[off]
            cc_c = cc_off - cc_off.mean()
            r_corr = (pl["k_unit"] * cc_c).sum() / cc_c.norm().clamp_min(1e-12)
            geo_loss = 1.0 - r_corr
        elif loss_kind == "kl":
            lq = (pl["tau"] * cc).masked_fill(diag, -1e9)
            log_q = F.log_softmax(lq, dim=1)
            geo_loss = (pl["p"] * (pl["log_p"] - log_q)).sum(dim=1).mean() / pl["ent"]
        elif loss_kind in ("dist_sqcorr", "dist_lincorr"):
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()
            dc_off = dc[off]
            dc_c = dc_off - dc_off.mean()
            r_corr = (pl["d_unit"] * dc_c).sum() / dc_c.norm().clamp_min(1e-12)
            geo_loss = (1.0 - r_corr).square() if loss_kind == "dist_sqcorr" else (1.0 - r_corr)
        elif loss_kind == "dist_uv":
            dc01 = ((1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()  # D_C / sqrt(2) in [0, 1]
            geo_loss = (dc01[off] - pl["d_norm"]).square().mean() / pl["d_var"]
        elif loss_kind == "dist_kl":
            dc01 = ((1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()
            lq = (-pl["tau"] * dc01).masked_fill(diag, -1e9)
            log_q = F.log_softmax(lq, dim=1)
            geo_loss = (pl["p"] * (pl["log_p"] - log_q)).sum(dim=1).mean() / pl["ent"]
        elif loss_kind == "cauchy_kl":
            dc2 = (2.0 * (1.0 - cc).clamp_min(0.0))
            dc_rms2 = dc2[off].mean().clamp_min(1e-8)
            lq = (-torch.log1p((s_scale * s_scale) * (dc2 / dc_rms2))).masked_fill(diag, -1e9)
            log_q = F.log_softmax(lq, dim=1)
            geo_loss = (pl["p"] * (pl["log_p"] - log_q)).sum(dim=1).mean() / pl["ent"]
        elif loss_kind == "sammon":
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dc_hat = dc / dc.mean().clamp_min(1e-6)
            geo_loss = ((dc_hat - pl["d_hat"]).square() / pl["d_hat"]).sum() / pl["d_sum"]
        elif loss_kind == "sqrt_corr":
            # sqrt(D_C) = (2*(1 - c^T c))^{1/4}
            ds_c = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).pow(0.25)[off]
            ds_cc = ds_c - ds_c.mean()
            r_corr = (pl["d_unit"] * ds_cc).sum() / ds_cc.norm().clamp_min(1e-12)
            geo_loss = 1.0 - r_corr
        elif loss_kind == "log_corr":
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dl_c = torch.log1p(dc / dc.mean().clamp_min(1e-6))
            dl_cc = dl_c - dl_c.mean()
            r_corr = (pl["d_unit"] * dl_cc).sum() / dl_cc.norm().clamp_min(1e-12)
            geo_loss = 1.0 - r_corr
        elif loss_kind == "sqrt_uv":
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            ds_c = (dc / dc.mean().clamp_min(1e-6)).sqrt()
            geo_loss = (ds_c - pl["d_sqrt"]).square().mean() / pl["d_var"]
        elif loss_kind == "sammon_uv":
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dc_hat = dc / dc.mean().clamp_min(1e-6)
            geo_loss = (pl["w_inv"] * (dc_hat - pl["d_hat"]).square()).sum() / pl["w_var"]
        elif loss_kind == "stress_uv":
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dc_hat = dc / dc.mean().clamp_min(1e-6)
            geo_loss = (dc_hat - pl["d_hat"]).square().mean() / pl["d_var"]
        elif loss_kind == "sq_sqrt_corr":
            ds_c = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).pow(0.25)[off]
            ds_cc = ds_c - ds_c.mean()
            r_corr = (pl["d_unit"] * ds_cc).sum() / ds_cc.norm().clamp_min(1e-12)
            geo_loss = (1.0 - r_corr).square()
        elif loss_kind == "sq_log_corr":
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dl_c = torch.log1p(dc / dc.mean().clamp_min(1e-6))
            dl_cc = dl_c - dl_c.mean()
            r_corr = (pl["d_unit"] * dl_cc).sum() / dl_cc.norm().clamp_min(1e-12)
            geo_loss = (1.0 - r_corr).square()
        elif loss_kind in ("root_sammon", "rms_root_sammon"):
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dc_hat = dc / dc.mean().clamp_min(1e-6)
            geo_loss = (((dc_hat - pl["d_hat"]).square() / pl["d_hat"]).sum() / pl["d_sum"] + 1e-12).sqrt()
            if loss_kind == "rms_root_sammon":
                recon_loss = (recon_loss + 1e-12).sqrt()
        elif loss_kind in ("kruskal_stress", "rms_kruskal"):
            dc = (2.0 * (1.0 - cc).clamp_min(0.0) + 1e-12).sqrt()[off]
            dc_hat = dc / dc.mean().clamp_min(1e-6)
            geo_loss = ((dc_hat - pl["d_hat"]).square().sum() / pl["d_sq_sum"] + 1e-12).sqrt()
            if loss_kind == "rms_kruskal":
                recon_loss = (recon_loss + 1e-12).sqrt()

        loss = recon_loss + geo_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            w.clamp_(min=0.0)

    if DEV.type == "cuda":
        torch.cuda.synchronize(DEV)
    fit_sec = time.perf_counter() - t0
    with torch.no_grad():
        proj = w.cpu().numpy()
        c_full = memberships(train, w)
        h_raw = deconvolve_programs(c_full, train, steps=300).cpu().numpy()
    h_bar = h_raw / np.maximum(h_raw.sum(axis=1, keepdims=True), 1e-12)
    return {"proj": proj, "h_raw": h_raw, "h_bar": h_bar, "fit_sec": fit_sec}


def transform_np(x_np: np.ndarray, proj: np.ndarray) -> np.ndarray:
    c = np.asarray(x_np, dtype=np.float32) @ proj
    norms = np.linalg.norm(c, axis=1, keepdims=True)
    out = np.zeros_like(c, dtype=np.float32)
    np.divide(c, np.maximum(norms, 1e-12), out=out, where=norms > 1e-12)
    return out


def run_screen(variants: list[str], real_seeds: tuple[int, ...], synth_seeds: tuple[int, ...], tag: str) -> None:
    print(f"=== STAGE 1 VALIDATION ({tag}): {variants} ===", flush=True)

    # 1. Synthetic validation + disjoint-seed disconnected gap validation
    syn_rows = []
    for ds_name in SYNTHETIC_DATASETS:
        for sd in synth_seeds:
            ds_base = generate_complex_manifold(ds_name, seed=sd, n_cells=3000, n_genes=800, noise_level="L0_Clean")
            k_dim = ds_base["k_true"]
            tr, va = ds_base["tr_mask"], ds_base["va_mask"]
            ev = CachedManifoldEvaluator(ds_base["geom_all"][va], seed=sd)
            for n_lbl in ("L0_Clean", "L1_ModNB"):
                bcv, log_lib, lib_sd = NOISE_SPECS[n_lbl]
                _, x_all = apply_nb_noise(ds_base["cnt_det"], bcv=bcv, log_lib=log_lib, lib_sd=lib_sd, seed=sd + 1900)
                x_tr, x_va = x_all[tr], x_all[va]
                nz = x_tr.sum(axis=0) > 0
                x_tr, x_va = x_tr[:, nz], x_va[:, nz]
                for var in variants:
                    res = fit_candidate(x_tr, k_dim, sd, var)
                    c_va = transform_np(x_va, res["proj"])
                    gs = ev.evaluate(c_va, compute_trust=False, compute_spearman=True, compute_multi_k=False)
                    hi = h_intrinsic_summary(res["h_bar"], np.asarray([f"G{i}" for i in range(x_tr.shape[1])]))
                    syn_rows.append(dict(
                        dataset=ds_name, noise=n_lbl, seed=sd, variant=var,
                        va_demap=gs["geodesic_spearman"], va_knn15=gs["knn_pres"],
                        offdiag_cos=hi["offdiag_cos"], fit_sec=round(res["fit_sec"], 3),
                    ))
                    _cleanup()
    df_syn = pd.DataFrame(syn_rows)
    df_syn.to_csv(VAL_DIR / f"fp_synth4_{tag}.csv", index=False)

    # 2. Disjoint-seed (seed=200) disconnected validation bridges
    gap_rows = []
    for ds_name, reg_key in (("sim_hier_tree", "gap_mid"), ("sim_cycle_exit", "gap_mid"), ("sim_swiss_roll", "gap_mid")):
        ds = generate_complex_manifold(ds_name, seed=200, n_cells=3000, n_genes=800, noise_level="L0_Clean")
        gm = ds[reg_key]
        tr_g = ~gm
        nz = ds["x_all"][tr_g].sum(axis=0) > 0
        x_tr, x_gp = ds["x_all"][tr_g][:, nz], ds["x_all"][gm][:, nz]
        k_dim = ds["k_true"]
        for var in variants:
            res = fit_candidate(x_tr, k_dim, 200, var)
            emb = np.zeros((len(gm), k_dim), dtype=np.float32)
            emb[tr_g] = transform_np(x_tr, res["proj"])
            emb[gm] = transform_np(x_gp, res["proj"])
            cd = gap_train_cross_demap(ds["geom_all"], emb, gm, k_nbr=15, max_tr=800, max_gap=400, seed=200)
            gap_rows.append(dict(task=f"{ds_name}__{reg_key}", variant=var, gap_train_demap=cd["gap_train_demap"]))
            _cleanup()
    df_gap = pd.DataFrame(gap_rows)
    df_gap.to_csv(VAL_DIR / f"fp_val_gaps_{tag}.csv", index=False)

    # 3. Real 5 cohorts (10% validation split strictly)
    real_rows = []
    stab_rows = []
    for dsn, k_dim in REAL_RANKS.items():
        print(f"  Real val: {dsn}", flush=True)
        ds = load_real_dataset(dsn)
        tr, va = ds["split"] == "train", ds["split"] == "validation"
        x_tr, x_va = ds["x_log1p"][tr], ds["x_log1p"][va]
        g_names = ds["gene_names"]
        y_tr, y_va = ds["y_all"][tr], ds["y_all"][va]
        has_time = dsn in ("embryoid_body", "pancreas_e12_e15")
        if has_time:
            t_tr = ds["labels_df"]["embryonic_day"].values[tr].astype(np.float64)
            t_va = ds["labels_df"]["embryonic_day"].values[va].astype(np.float64)
            tstr_va = ds["labels_df"]["embryonic_day_str"].astype(str).values[va]
        else:
            t_tr = t_va = tstr_va = None

        ev_hvg = CachedManifoldEvaluator(hvg_cosine_ref(x_tr, x_va), labels_ref=y_va, max_sub=1500, seed=42)
        ev_pca = CachedManifoldEvaluator(reference_pca_coords(x_tr, x_va, 30, 42)[1], labels_ref=y_va, max_sub=1500, seed=42)
        ev_ph = CachedDiffusionEvaluator(x_tr, x_va, n_pcs=30, k_decay=5, alpha=40.0, t_max=30, max_sub=1500, seed=42)
        libs = (
            load_pathway_libraries(g_names, species="human" if dsn in ("embryoid_body", "bonemarrow") else "mouse")
            if dsn in ("embryoid_body", "pancreas", "bonemarrow", "paul15")
            else None
        )

        for var in variants:
            h_runs = []
            for sd in real_seeds:
                res = fit_candidate(x_tr, k_dim, sd, var)
                c_tr = transform_np(x_tr, res["proj"])
                c_va = transform_np(x_va, res["proj"])
                h_bar = res["h_bar"]
                h_runs.append(h_bar)
                val_mse = float(np.mean((c_va @ res["h_raw"] - x_va) ** 2))
                gh = ev_hvg.evaluate(c_va, compute_trust=False, compute_spearman=True, compute_multi_k=False)
                gp = ev_pca.evaluate(c_va, compute_trust=False, compute_spearman=True, compute_multi_k=False)
                gph = ev_ph.evaluate(c_va)
                hi = h_intrinsic_summary(h_bar, g_names)
                ms = marker_specificity_continuous(h_bar, g_names, dsn) if dsn in ("pancreas", "embryoid_body", "paul15") else {}
                ora = run_unified_ora(h_bar, libs) if libs is not None else {"ora_theme_uniq": float("nan"), "ora_prog_cov": float("nan")}
                day_r2 = stratified_bootstrap_r2(c_tr, c_va, t_tr, t_va, tstr_va, n_boot=100, seed=sd)["r2"] if has_time else float("nan")
                rr = (
                    rare_celltype_recall_summary(c_tr, c_va, y_tr, y_va, y_full_for_freq=y_tr, rare_thresh=0.02, k_nbr=15)
                    if dsn != "pancreas_e12_e15"
                    else {"rare_recall": float("nan"), "rare_f1": float("nan")}
                )
                dead = int(np.sum((c_tr.sum(axis=0) <= 1e-12) | (res["h_raw"].sum(axis=1) <= 1e-10)))
                real_rows.append(dict(
                    dataset=dsn, seed=sd, variant=var,
                    hvg_demap=gh["geodesic_spearman"], pca30_demap=gp["geodesic_spearman"], phate_demap=gph["diff_demap"],
                    knn_15=gh["knn_pres"], day_r2=day_r2, rare_recall=rr["rare_recall"], rare_f1=rr["rare_f1"],
                    val_mse=val_mse, offdiag_cos=hi["offdiag_cos"], hoyer=hi["hoyer"],
                    marker_share=ms.get("mean_max_share", float("nan")), ora_theme=ora["ora_theme_uniq"],
                    dead=dead, fit_sec=round(res["fit_sec"], 3),
                ))
                _cleanup()
            stab_rows.append(dict(dataset=dsn, variant=var, **stability_multik(h_runs, ks=(20, 50, 100))))

    df_real = pd.DataFrame(real_rows)
    df_stab = pd.DataFrame(stab_rows)
    df_real.to_csv(VAL_DIR / f"fp_real5_{tag}.csv", index=False)
    df_stab.to_csv(VAL_DIR / f"fp_real5_stab_{tag}.csv", index=False)

    print("\n=== SYNTHETIC VALIDATION SUMMARY (va_demap) ===")
    sp = df_syn.pivot_table(index="variant", columns="dataset", values="va_demap")
    sp["MEAN"] = sp.mean(axis=1)
    sp["OffCos"] = df_syn.groupby("variant")["offdiag_cos"].mean()
    print(sp.round(4).to_string())

    print("\n=== DISCONNECTED VALIDATION BRIDGES (seed=200) ===")
    print(df_gap.pivot(index="variant", columns="task", values="gap_train_demap").round(4).to_string())

    print("\n=== REAL 5 COHORT VALIDATION SUMMARY ===")
    rm = df_real.groupby("variant")[
        ["hvg_demap", "pca30_demap", "phate_demap", "day_r2", "knn_15", "rare_f1", "val_mse", "offdiag_cos", "marker_share", "ora_theme", "dead", "fit_sec"]
    ].mean()
    rm["j50"] = df_stab.groupby("variant")["j50"].mean()
    print(rm.round(4).to_string())


def run_batch_ablation(variant: str) -> None:
    print(f"\n=== BATCH SIZE SENSITIVITY ({variant}, Pancreas val, 5 seeds) ===", flush=True)
    ds = load_real_dataset("pancreas")
    tr, va = ds["split"] == "train", ds["split"] == "validation"
    x_tr, x_va = ds["x_log1p"][tr], ds["x_log1p"][va]
    y_tr, y_va = ds["y_all"][tr], ds["y_all"][va]
    g_names = ds["gene_names"]
    ev_pca = CachedManifoldEvaluator(reference_pca_coords(x_tr, x_va, 30, 42)[1], labels_ref=y_va, max_sub=1500, seed=42)
    rows = []
    for bs in (256, 512, 1024, 2048):
        h_runs = []
        for sd in (42, 43, 44, 45, 46):
            res = fit_candidate(x_tr, 10, sd, variant, batch_size=bs)
            c_tr = transform_np(x_tr, res["proj"])
            c_va = transform_np(x_va, res["proj"])
            h_runs.append(res["h_bar"])
            gp = ev_pca.evaluate(c_va, compute_trust=False, compute_spearman=True, compute_multi_k=False)
            rr = rare_celltype_recall_summary(c_tr, c_va, y_tr, y_va, y_full_for_freq=y_tr)
            hi = h_intrinsic_summary(res["h_bar"], g_names)
            ms = marker_specificity_continuous(res["h_bar"], g_names, "pancreas")
            rows.append(dict(
                batch_size=bs, seed=sd, pca30_demap=gp["geodesic_spearman"],
                rare_f1=rr["rare_f1"], offdiag_cos=hi["offdiag_cos"],
                marker_share=ms["mean_max_share"], fit_sec=round(res["fit_sec"], 3),
            ))
            _cleanup()
        j50 = stability_multik(h_runs, ks=(50,))["j50"]
        for r in rows[-5:]:
            r["j50"] = j50
    df_b = pd.DataFrame(rows)
    df_b.to_csv(VAL_DIR / "fp_batch_ablation.csv", index=False)
    print(df_b.groupby("batch_size")[["pca30_demap", "rare_f1", "offdiag_cos", "marker_share", "j50", "fit_sec"]].mean().round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["screen", "screen_log", "screen_q", "screen_s", "screen_r", "finalists", "batch"], default="screen")
    parser.add_argument("--variants", nargs="+", default=None)
    args = parser.parse_args()
    if args.mode == "screen":
        vars_run = args.variants or [
            "C0_CosKL",
            "C1_ResCos_UV",
            "C2_ResNorm_UV",
            "C3_ResCos_KL",
            "C4_ResNorm_KL",
            "C5_ResCos_CKA",
            "C6_DiffCF8_UV",
            "C7_DiffEnt8_UV",
            "C8_ResCFCos_UV",
            "C9_ResNorm_CKA",
        ]
        run_screen(vars_run, real_seeds=(42, 43), synth_seeds=(100, 101), tag="screen2s")
    elif args.mode == "screen_log":
        vars_run = args.variants or [
            "P1_BRes_SqCorr",
            "P2_BRes_LinCorr",
            "P3_BRes_UV",
            "P4_BRes_KL",
            "P5_DiffPot_SqCorr",
            "P6_DiffPot_LinCorr",
            "P7_DiffPot_UV",
            "P8_DiffLog_LinCorr",
            "P9_DiffCFPot_LinCorr",
        ]
        run_screen(vars_run, real_seeds=(42, 43), synth_seeds=(100, 101), tag="screen_log2s")
    elif args.mode == "screen_q":
        vars_run = args.variants or [
            "Q1_ResB2_CauchyKL",
            "Q2_ResB2_Sammon",
            "Q3_ResB2_SqrtCorr",
            "Q4_ResB2_LogCorr",
            "Q5_ResB2_LinCorr",
            "Q6_ResB2_SqrtUV",
        ]
        run_screen(vars_run, real_seeds=(42, 43), synth_seeds=(100, 101), tag="screen_q2s")
    elif args.mode == "screen_s":
        vars_run = args.variants or [
            "S1_SammonUV_b2",
            "S2_SammonUV_b",
            "S3_SqSqrtCorr_b2",
            "S4_SqLogCorr_b2",
            "S5_StressUV_b2",
            "S6_StressUV_b",
        ]
        run_screen(vars_run, real_seeds=(42, 43), synth_seeds=(100, 101), tag="screen_s2s")
    elif args.mode == "screen_r":
        vars_run = args.variants or [
            "R1_RootSammon_b2",
            "R2_KruskalStress_b2",
            "R3_RmsRecon_RootSammon",
            "R4_RmsRecon_Kruskal",
        ]
        run_screen(vars_run, real_seeds=(42, 43), synth_seeds=(100, 101), tag="screen_r2s")
    elif args.mode == "finalists":
        vars_run = args.variants or ["C0_CosKL", "P5_DiffPot_SqCorr"]
        run_screen(vars_run, real_seeds=(42, 43, 44, 45, 46), synth_seeds=(100, 101, 102, 103, 104), tag="val5s")
    elif args.mode == "batch":
        run_batch_ablation(args.variants[0])


if __name__ == "__main__":
    main()
