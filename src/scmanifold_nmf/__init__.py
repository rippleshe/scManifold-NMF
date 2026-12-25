"""scManifold-NMF: Inductive Unrolled Proximal-KKT Manifold NMF for Single-Cell Transcriptomics."""
from __future__ import annotations

from .anndata_io import fit_anndata, get_program_markers, transform_anndata
from .graph import GraphBundle, build_manifold_graph
from .model import (
    EPS_H,
    EPS_PARAM,
    ProxKKTEncoder,
    ScManifoldNMF,
    fit_scmanifold_nmf,
    infer_oos,
    infer_sparse_csr_cpu,
    l1_normalize_ch,
)

__all__ = [
    "EPS_H",
    "EPS_PARAM",
    "GraphBundle",
    "ProxKKTEncoder",
    "ScManifoldNMF",
    "build_manifold_graph",
    "fit_anndata",
    "fit_scmanifold_nmf",
    "get_program_markers",
    "infer_oos",
    "infer_sparse_csr_cpu",
    "l1_normalize_ch",
    "transform_anndata",
]
__version__ = "1.0.0"
