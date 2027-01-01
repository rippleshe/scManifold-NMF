"""scManifold-NMF v2.0: Graph-Free Spherical vMF-KL Proximal-KKT NMF for Single-Cell Transcriptomics."""
from __future__ import annotations

from .projective import ProjectiveNMF
from .anndata_io import fit_anndata, get_program_markers, transform_anndata
from .init import EPS_H, EPS_PARAM, as_nonneg_dense_f32, nndsvd_a_init
from .model import (
    ProxKKTEncoder,
    ScManifoldNMF,
    compute_relative_cv,
    fit_scmanifold_nmf,
    infer_oos,
    infer_sparse_csr_cpu,
    l1_normalize_ch,
    spherical_vmf_kl,
)

__all__ = [
    "ProjectiveNMF",
    "EPS_H",
    "EPS_PARAM",
    "ProxKKTEncoder",
    "ScManifoldNMF",
    "as_nonneg_dense_f32",
    "compute_relative_cv",
    "fit_anndata",
    "fit_scmanifold_nmf",
    "get_program_markers",
    "infer_oos",
    "infer_sparse_csr_cpu",
    "l1_normalize_ch",
    "nndsvd_a_init",
    "spherical_vmf_kl",
    "transform_anndata",
]
__version__ = "2.0.0"
