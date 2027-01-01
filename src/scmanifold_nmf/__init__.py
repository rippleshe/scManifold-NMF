"""scManifold-NMF: conditional expression profiles from cell memberships."""
from __future__ import annotations

from .manifold import ManifoldNMF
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
    "ManifoldNMF",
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
__version__ = "3.0.0"
