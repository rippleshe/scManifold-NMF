"""Row-L1 dictionary normalization shared across factorization methods."""
import numpy as np

EPS_FLOOR = 1e-10

def l1_normalize_ch(c_mat: np.ndarray, h_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Row-L1 normalize dictionary ``H`` onto the gene simplex and absorb scales into ``C``."""
    c = np.maximum(np.asarray(c_mat, dtype=np.float32), 0.0)
    h = np.maximum(np.asarray(h_mat, dtype=np.float32), 0.0)
    row_sums = h.sum(axis=1)
    dead = int((row_sums <= 1e-10).sum())
    safe_sums = np.maximum(row_sums, 1e-12)
    h_bar = (h / safe_sums[:, None]).astype(np.float32)
    c_bar = (c * safe_sums[None, :]).astype(np.float32)
    return c_bar, h_bar, dead
