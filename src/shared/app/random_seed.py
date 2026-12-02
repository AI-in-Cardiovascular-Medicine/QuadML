# -*- coding: utf-8 -*-
"""Shared QuadML random seed for stochastic estimators and splits.

Classification, regression, feature selection, imputation RNG paths, and
related helpers import ``SEED`` so repeated runs with the same settings draw
the same stochastic sequences. Clustering and survival keep their own named
constants; both remain ``42`` so they stay aligned with this value.
"""
from __future__ import annotations

SEED: int = 42
