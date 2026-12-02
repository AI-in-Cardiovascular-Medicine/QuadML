# -*- coding: utf-8 -*-
"""Pipeline Memory caching for survival search (impute/scale/FS reuse)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (
    _CODE_DIR,
    os.path.join(_CODE_DIR, 'shared'),
    os.path.join(_CODE_DIR, 'survival_analysis'),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_make_pipeline_memory_and_clear():
    from shared.pipeline.pipeline_cache import (
        PIPELINE_CACHE_DIRNAME,
        clear_pipeline_cache,
        make_pipeline_memory,
        pipeline_cache_dir,
    )

    assert pipeline_cache_dir(None) is None
    assert make_pipeline_memory(None) is None
    assert make_pipeline_memory('x', enabled=False) is None

    with tempfile.TemporaryDirectory() as tmp:
        root = pipeline_cache_dir(tmp)
        assert root.endswith(PIPELINE_CACHE_DIRNAME)
        mem = make_pipeline_memory(root)
        assert mem is not None
        assert os.path.isdir(root)
        # Nested combo-style subdir (as used during search)
        nested = os.path.join(root, 'abcd1234')
        os.makedirs(nested, exist_ok=True)
        clear_pipeline_cache(root)
        assert not os.path.isdir(root)


def test_clear_output_pipeline_cache_removes_run_folder_cache():
    from shared.pipeline.pipeline_cache import (
        PIPELINE_CACHE_DIRNAME,
        clear_output_pipeline_cache,
        pipeline_cache_dir,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = pipeline_cache_dir(tmp)
        nested = os.path.join(root, 'combo-uuid', 'joblib')
        os.makedirs(nested)
        marker = os.path.join(nested, 'blob.bin')
        with open(marker, 'wb') as fh:
            fh.write(b'x' * 1024)
        assert os.path.isdir(root)
        clear_output_pipeline_cache(tmp)
        assert not os.path.isdir(root)
        assert not os.path.exists(os.path.join(tmp, PIPELINE_CACHE_DIRNAME))
        clear_output_pipeline_cache(tmp)
        clear_output_pipeline_cache(None)


def test_survival_pipeline_get_pipeline_accepts_memory():
    from survival_estimator import SurvivalMainPipeline, build_survival_estimator
    from shared.pipeline.pipeline_cache import make_pipeline_memory

    with tempfile.TemporaryDirectory() as tmp:
        mem = make_pipeline_memory(os.path.join(tmp, 'cache'))
        est = build_survival_estimator('Cox Proportional Hazards')
        pipe = SurvivalMainPipeline.get_pipeline(
            'mean', 'Simple Imputation', {},
            'Standard Scaler', {},
            'Select K Best', {},
            est, n_features=2,
            memory=mem,
        )
        assert pipe.memory is mem


def test_pipeline_memory_reduces_fs_fits_across_model_hps():
    """With memory, FS should not re-fit for every model HP on the same fold data."""
    pytest.importorskip('sksurv')
    pytest.importorskip('lifelines')

    from survival_estimator import (
        SurvivalMainPipeline,
        build_survival_estimator,
        build_survival_y_frame,
        concordance_index_score,
    )
    from survival_pipeline_transforms import SurvivalFeatureSelectionStep
    from shared.pipeline.pipeline_cache import make_pipeline_memory

    rng = np.random.RandomState(0)
    n, p = 40, 6
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f'f{i}' for i in range(p)])
    duration = np.abs(rng.normal(200, 50, size=n)) + 10
    event = (rng.rand(n) < 0.55).astype(int)
    event[:8] = 1
    y = build_survival_y_frame(pd.Series(duration), pd.Series(event))

    fit_counts = {'n': 0}
    _orig_fit = SurvivalFeatureSelectionStep.fit

    def _counting_fit(self, X, y=None):
        if self.method != 'None':  # skip the identity DR step
            fit_counts['n'] += 1
        return _orig_fit(self, X, y)

    SurvivalFeatureSelectionStep.fit = _counting_fit
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mem = make_pipeline_memory(os.path.join(tmp, 'cache'))
            est = build_survival_estimator('Cox Proportional Hazards')
            pipe = SurvivalMainPipeline.get_pipeline(
                'mean', 'Simple Imputation', {},
                'Standard Scaler', {},
                'Select K Best', {},
                est, n_features=2,
                memory=mem,
            )
            # Two alphas x 2-fold CV: without cache FS would fit about 4 times (+refit);
            # with cache, roughly one FS fit per fold (+ final refit).
            search = GridSearchCV(
                pipe,
                param_grid={'survival_model__penalizer': [0.01, 0.1]},
                cv=2,
                n_jobs=1,
                scoring=concordance_index_score,
                refit=True,
                error_score='raise',
            )
            search.fit(X, y)
            cached_fits = fit_counts['n']

            fit_counts['n'] = 0
            pipe_nocache = SurvivalMainPipeline.get_pipeline(
                'mean', 'Simple Imputation', {},
                'Standard Scaler', {},
                'Select K Best', {},
                build_survival_estimator('Cox Proportional Hazards'),
                n_features=2,
                memory=None,
            )
            search2 = GridSearchCV(
                pipe_nocache,
                param_grid={'survival_model__penalizer': [0.01, 0.1]},
                cv=2,
                n_jobs=1,
                scoring=concordance_index_score,
                refit=True,
                error_score='raise',
            )
            search2.fit(X, y)
            uncached_fits = fit_counts['n']
    finally:
        SurvivalFeatureSelectionStep.fit = _orig_fit

    assert cached_fits < uncached_fits, (
        f'Expected fewer FS fits with pipeline memory '
        f'(cached={cached_fits}, uncached={uncached_fits})'
    )
    # 2 folds + 1 refit is the ideal floor; allow a small slack for sklearn internals.
    assert cached_fits <= 4, f'Unexpectedly many cached FS fits: {cached_fits}'
