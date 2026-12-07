"""Exact cosine top-k search over L2-normalised vectors (inner product == cosine)."""
from typing import Sequence

import numpy as np


QUERY_BLOCK = 1024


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
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        blocks = [self._top_k(queries[i:i + QUERY_BLOCK], k) for i in range(0, len(queries), QUERY_BLOCK)]
        scores = np.concatenate([b[0] for b in blocks]) if blocks else np.zeros((0, k), dtype=np.float32)
        rows = np.concatenate([b[1] for b in blocks]) if blocks else np.zeros((0, k), dtype=np.int64)
        return scores, [[self.ids[j] for j in r] for r in rows]

    def _top_k(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        sims = queries @ self.feats.T
        top = np.argpartition(sims, -k, axis=1)[:, -k:]
        top_sims = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sims, axis=1, kind="stable")
        return np.take_along_axis(top_sims, order, axis=1), np.take_along_axis(top, order, axis=1)
