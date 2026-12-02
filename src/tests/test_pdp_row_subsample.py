# -*- coding: utf-8 -*-
"""2D PDP: large feature matrices are averaged over a fixed random row subset."""
import numpy as np
import pandas as pd

from shared.gui.interpretability_gui import PDP_TWO_MAX_ROWS, pdp_row_subsample


def test_small_matrix_is_returned_unchanged():
    X = pd.DataFrame({'a': range(10), 'b': range(10)})
    assert pdp_row_subsample(X) is X


def test_large_dataframe_is_subsampled_reproducibly():
    X = pd.DataFrame({'a': np.arange(5000), 'b': np.arange(5000) * 2.0})
    sub = pdp_row_subsample(X)
    assert len(sub) == PDP_TWO_MAX_ROWS
    assert list(sub.columns) == ['a', 'b']
    assert sub.index.is_monotonic_increasing and sub.index.is_unique
    pd.testing.assert_frame_equal(sub, pdp_row_subsample(X))


def test_large_array_is_subsampled():
    X = np.arange(6000).reshape(3000, 2)
    sub = pdp_row_subsample(X, max_rows=500)
    assert sub.shape == (500, 2)
    assert np.isin(sub[:, 0], X[:, 0]).all()


class _CountingRegressor:
    """Minimal fitted regressor that counts predict calls."""
    _estimator_type = 'regressor'

    def __init__(self):
        self.calls = 0
        self.fitted_ = True

    def fit(self, X, y):
        return self

    def predict(self, X):
        self.calls += 1
        return np.asarray(X, dtype=float).sum(axis=1)


def _draw(interpret, est, X, features, plot_id, **kwargs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from shared.gui.interpretability_gui import InterpretabilityGUI

    fig, ax = plt.subplots()
    InterpretabilityGUI._cached_pdp_display(
        InterpretabilityGUI, interpret, plot_id, est, X, features, ax=ax, method='brute', **kwargs,
    )
    n_lines = len(fig.axes[-1].get_lines()) + len(fig.axes[-1].collections)
    plt.close(fig)
    return n_lines


def test_style_redraw_reuses_computed_pdp():
    from types import SimpleNamespace

    interpret = SimpleNamespace(model=object(), pipeline_model=None)
    est = _CountingRegressor()
    X = pd.DataFrame({'a': np.linspace(0, 1, 50), 'b': np.linspace(1, 2, 50)})
    first = _draw(interpret, est, X, [('a', 'b')], 'pdp_two', grid_resolution=5)
    calls = est.calls
    assert calls > 0
    second = _draw(interpret, est, X, [('a', 'b')], 'pdp_two', grid_resolution=5)
    assert est.calls == calls          # redraw: no new predictions
    assert second == first
    _draw(interpret, est, X, ['a'], 'pdp_single', grid_resolution=5)
    assert est.calls > calls           # different plot: computed
