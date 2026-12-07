"""Exact cosine top-k search over L2-normalised vectors (inner product == cosine)."""
from typing import Sequence

import numpy as np


class CosineIndex:
    def __init__(self, feats: np.ndarray, ids: Sequence):
        assert len(feats) == len(ids)
        feats = np.ascontiguousarray(feats, dtype=np.float32)
        norms = np.linalg.norm(feats, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3), "vectors must be L2-normalised"
        self.ids = list(ids)
        self.feats = feats

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, list[list]]:
        """Return (scores [n, k], ids [n][k]), best first."""
        k = min(k, len(self.ids))
        sims = np.ascontiguousarray(queries, dtype=np.float32) @ self.feats.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sims, axis=1, kind="stable")
        rows = np.take_along_axis(top, order, axis=1)
        return np.take_along_axis(top_sims, order, axis=1), [[self.ids[j] for j in r] for r in rows]
