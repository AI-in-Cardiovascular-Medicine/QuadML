# -*- coding: utf-8 -*-
"""Force-plot layout: horizontal labels, separated base value, fit-inside scale."""
import numpy as np
import pytest


def test_aggregate_force_plot_features_merges_remainder():
    from shared.interpretability.interpretability_plot_style import aggregate_force_plot_features

    shap_row = np.array([0.4, 0.2, 0.05, 0.03, 0.02, 0.01])
    feat_row = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    names = [f'f{i}' for i in range(6)]
    shap_out, feat_out, names_out = aggregate_force_plot_features(
        shap_row, feat_row, names, max_display=4,
    )
    assert len(shap_out) == 4
    assert names_out[-1] == '3 other features'
    assert shap_out[-1] == pytest.approx(0.06)


def test_parse_force_text_rotation_accepts_labels_and_numbers():
    from shared.interpretability.interpretability_plot_style import (
        INTERPRET_DEFAULT_FORCE_TEXT_ROTATION,
        parse_force_text_rotation,
        force_text_rotation_label,
    )

    assert parse_force_text_rotation('0°') == 0
    assert parse_force_text_rotation('15°') == 15
    assert parse_force_text_rotation('30') == 30
    assert parse_force_text_rotation('45°') == 45
    assert parse_force_text_rotation('60') == 60
    assert parse_force_text_rotation('75°') == 75
    assert parse_force_text_rotation('90') == 90
    assert parse_force_text_rotation(None) == INTERPRET_DEFAULT_FORCE_TEXT_ROTATION
    assert parse_force_text_rotation(40) == 45
    assert parse_force_text_rotation(20) == 15
    assert force_text_rotation_label(90) == '90°'


def test_force_plot_figsize_is_compact_for_horizontal_labels():
    from shared.interpretability.interpretability_plot_style import force_plot_figsize

    width, height = force_plot_figsize(8, text_rotation=0)
    assert width >= 18.0
    assert height <= 7.5
    _, tall = force_plot_figsize(8, text_rotation=90)
    assert tall > height


def test_force_plot_canvas_scale_fits_inside_viewport():
    from shared.interpretability.interpretability_plot_style import force_plot_canvas_scale

    scale = force_plot_canvas_scale(2000, 800, 1000, 600)
    # Must not use max(scale_w, scale_h), which would overflow the shorter side.
    assert scale <= min(1000 / 2000, 600 / 800) * 1.2


def _make_styled_force_figure(text_rotation=0):
    import matplotlib.pyplot as plt
    import shap
    from shared.interpretability.interpretability_plot_style import (
        _style_shap_force_figure,
        force_plot_figsize,
        interpret_font_sizes,
    )

    rng = np.random.RandomState(0)
    shap_vals = rng.randn(8)
    shap_vals = shap_vals / max(np.abs(shap_vals).sum(), 1e-9) * 0.35
    features = rng.randn(8)
    names = [
        'mean concave points', 'concavity error', 'mean compactness',
        'area error', 'worst texture', 'mean radius', 'smoothness', 'symmetry',
    ]
    figsize = force_plot_figsize(len(names), text_rotation=text_rotation)
    shap.force_plot(
        0.66,
        shap_vals,
        features,
        feature_names=names,
        matplotlib=True,
        show=False,
        figsize=figsize,
        text_rotation=text_rotation,
        contribution_threshold=0.08,
    )
    fig = plt.gcf()
    _style_shap_force_figure(
        fig, fonts=interpret_font_sizes(8), text_rotation=text_rotation,
    )
    return fig


def test_force_plot_style_separates_base_value_from_its_number():
    import matplotlib.pyplot as plt

    fig = _make_styled_force_figure()
    try:
        ax = fig.axes[0]
        base = [t for t in ax.texts if (t.get_text() or '').strip() == 'base value']
        assert base, 'expected a "base value" label'
        base_x, base_y = base[0].get_position()
        nearby_nums = []
        for text in ax.texts:
            raw = (text.get_text() or '').strip()
            try:
                float(raw)
            except ValueError:
                continue
            x, y = text.get_position()
            if abs(x - base_x) < 0.04:
                nearby_nums.append((text, y))
        assert nearby_nums, 'expected a numeric next to base value'
        for _text, y in nearby_nums:
            assert abs(y - base_y) > 0.08
        # Restyle must not add a second base numeric.
        from shared.interpretability.interpretability_plot_style import (
            _style_shap_force_figure,
            interpret_font_sizes,
        )
        n_before = len(ax.texts)
        _style_shap_force_figure(fig, fonts=interpret_font_sizes(8), text_rotation=0)
        assert len(ax.texts) == n_before
    finally:
        plt.close(fig)


def _feature_label_texts(ax):
    labels = []
    for text in ax.texts:
        raw = (text.get_text() or '').strip()
        if not raw or raw in ('f(x)', 'base value', 'higher', 'lower'):
            continue
        try:
            float(raw)
            continue
        except ValueError:
            pass
        if raw.startswith('$'):
            continue
        if text.get_position()[1] <= 0.08:
            labels.append(text)
    return labels


def test_force_plot_feature_labels_stay_horizontal():
    import matplotlib.pyplot as plt

    fig = _make_styled_force_figure(text_rotation=0)
    try:
        feature_labels = _feature_label_texts(fig.axes[0])
        assert feature_labels, 'expected feature labels under the bar'
        rotated = [abs(t.get_rotation()) >= 45 for t in feature_labels]
        assert not all(rotated)
    finally:
        plt.close(fig)


def test_force_plot_feature_labels_rotate_at_90():
    import matplotlib.pyplot as plt

    fig = _make_styled_force_figure(text_rotation=90)
    try:
        feature_labels = _feature_label_texts(fig.axes[0])
        assert feature_labels, 'expected feature labels under the bar'
        assert any(abs(t.get_rotation()) >= 80 for t in feature_labels)
    finally:
        plt.close(fig)


def test_force_plot_feature_names_follow_font_size():
    import matplotlib.pyplot as plt
    from shared.interpretability.interpretability_plot_style import (
        _style_shap_force_figure,
        interpret_font_sizes,
    )

    fig = _make_styled_force_figure(text_rotation=45)
    try:
        _style_shap_force_figure(
            fig, fonts=interpret_font_sizes(8), text_rotation=45,
        )
        sizes_small = [t.get_fontsize() for t in _feature_label_texts(fig.axes[0])]
        assert sizes_small
        assert all(abs(size - 8) < 0.51 for size in sizes_small)

        _style_shap_force_figure(
            fig, fonts=interpret_font_sizes(14), text_rotation=45,
        )
        sizes_large = [t.get_fontsize() for t in _feature_label_texts(fig.axes[0])]
        assert all(abs(size - 14) < 0.51 for size in sizes_large)
    finally:
        plt.close(fig)


def test_interpret_style_kwargs_include_text_rotation():
    from shared.interpretability.interpretability_plot_style import (
        INTERPRET_FORCE_TEXT_ROTATION_OPTIONS,
        interpret_style_kwargs,
    )

    kwargs = interpret_style_kwargs({'text_rotation': '90°', 'font_size': 10})
    assert kwargs['text_rotation'] == 90
    assert kwargs['font_size'] == 10
    assert INTERPRET_FORCE_TEXT_ROTATION_OPTIONS == (
        '0°', '15°', '30°', '45°', '60°', '75°', '90°',
    )
