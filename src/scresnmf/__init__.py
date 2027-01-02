"""scResNMF: graph-free single-cell manifold factorization via screened Poisson resolvent alignment."""
from __future__ import annotations

from .anndata_io import fit_anndata, get_program_markers, transform_anndata
from .init import as_nonneg_dense_f32, nndsvd_init
from .manifold import (
    ScResNMF,
    deconvolve_programs,
    memberships,
    program_means,
    resolvent_geodesic_matrix,
    sammon_geodesic_stress,
)

__all__ = [
    "ScResNMF",
    "as_nonneg_dense_f32",
    "deconvolve_programs",
    "fit_anndata",
    "get_program_markers",
    "memberships",
    "nndsvd_init",
    "program_means",
    "resolvent_geodesic_matrix",
    "sammon_geodesic_stress",
    "transform_anndata",
]
__version__ = "0.1.0"
