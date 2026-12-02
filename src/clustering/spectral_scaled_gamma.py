# -*- coding: utf-8 -*-
"""Spectral Clustering with an RBF gamma relative to the data scale."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering


def scaled_spectral_gamma(X, gamma) -> float:
    """Absolute RBF gamma: ``gamma / (n_features * X.var())``.

    ``gamma`` is a multiplier of sklearn's gamma='scale', so the kernel width
    follows the data and raw coordinates in the thousands do not collapse the
    affinity graph.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    variance = float(X_arr.var())
    rel = 1.0 if gamma is None else float(gamma)
    if not np.isfinite(variance) or variance <= 0:
        return rel
    return rel / (X_arr.shape[1] * variance)


class ScaledGammaSpectralClustering(SpectralClustering):
    """SpectralClustering whose ``gamma`` is relative (see ``scaled_spectral_gamma``).

    The absolute value used for the fit is stored in ``gamma_``.
    """

    def fit(self, X, y=None):
        rel = self.gamma
        if self.affinity == 'rbf':
            self.gamma_ = scaled_spectral_gamma(X, rel)
            self.gamma = self.gamma_
        try:
            return super().fit(X, y)
        finally:
            self.gamma = rel
