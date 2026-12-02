# -*- coding: utf-8 -*-
"""
Look-and-feel for Interpretability matplotlib plots (SHAP, LIME, PDP, ICE).

Holds the DPI, figure size, font and color constants, the color presets of
the plot popup, and helpers that restyle SHAP figures without changing their
layout (force plots get their own sizing and labels). Also adds mouse-over
tooltips to the plots, mapping points back to sample IDs when possible, and
handles export and closing of figures.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from shared.results.abbreviations import abbreviate

# Publication-quality resolution for Export Plot in Interpretability
INTERPRETABILITY_EXPORT_DPI = 300
# On-screen Qt canvas (matches Visualization ROC / PR dialogs)
DISPLAY_PLOT_DPI = 100

# Typography: readable feature labels for long radiomics names
FEATURE_NAME_FONT_SIZE = 8
AXIS_LABEL_FONT_SIZE = 11
TICK_LABEL_FONT_SIZE = 9
ANNOTATION_FONT_SIZE = 10
TITLE_FONT_SIZE = 12
SUBTITLE_FONT_SIZE = 9

INTERPRETABILITY_MIN_FIGURE_WIDTH = 14.0
INTERPRETABILITY_MIN_FIGURE_HEIGHT = 6.5
INTERPRETABILITY_MAX_FIGURE_WIDTH = 38.0

_SHAP_YLABEL_PLOT_KINDS = frozenset({
    'summary', 'violin', 'bar', 'decision', 'heatmap', 'waterfall',
})

# Plot kinds shap reorders by importance itself. Its tick labels already match
# each row; overwriting them with display_feature_names (original column order)
# would relabel any row whose sorted position differs from its natural index.
_SHAP_DYNAMIC_ROW_ORDER_PLOT_KINDS = frozenset({'summary', 'violin', 'bar'})

COLOR_LOW_FEATURE = '#1e88e5'
COLOR_HIGH_FEATURE = '#ff0052'
COLOR_ZERO_LINE = '#bbbbbb'
COLOR_SPINE = '#cccccc'
COLOR_TITLE = '#2d3436'
COLOR_SUBTITLE = '#636e72'
PLOT_BACKGROUND_WHITE = '#FFFFFF'


def _classification_interpretability_mode(*, gui_mode=None, interpret=None) -> bool:
    """True when styling Classification interpretability (not Survival/Regression)."""
    mode = gui_mode
    if mode is None and interpret is not None:
        mode = getattr(interpret, 'gui_mode', None)
    return (str(mode or '').strip().lower() == 'classification')


def _interpret_plot_theme(*, gui_mode=None, interpret=None):
    """Matplotlib theme tokens for Classification interpretability plots."""
    if not _classification_interpretability_mode(gui_mode=gui_mode, interpret=interpret):
        return None
    from shared.gui.gui_theme import matplotlib_theme_tokens
    return matplotlib_theme_tokens()


def _interpret_axis_colors(*, gui_mode=None, interpret=None):
    """Return surface, tick, label, title, spine colors for interpretability plots."""
    theme = _interpret_plot_theme(gui_mode=gui_mode, interpret=interpret)
    if theme:
        return (
            theme['figure'],
            theme['axes'],
            theme['tick'],
            theme['label'],
            theme['title'],
            theme['spine'],
            theme,
        )
    return (
        PLOT_BACKGROUND_WHITE,
        PLOT_BACKGROUND_WHITE,
        '#333333',
        '#333333',
        COLOR_TITLE,
        COLOR_SPINE,
        None,
    )


def finalize_interpretability_figure_background(fig, *, gui_mode=None, interpret=None) -> None:
    """Apply the GUI theme background; other modes go through enforce_white_figure_background."""
    if fig is None:
        return
    from shared.gui.gui_theme import apply_matplotlib_figure_theme
    if _classification_interpretability_mode(gui_mode=gui_mode, interpret=interpret):
        apply_matplotlib_figure_theme(fig)
        return
    enforce_white_figure_background(fig)

INTERPRET_FONT_SIZE_OPTIONS = (
    '6', '7', '8', '9', '10', '11', '12', '14', '16', '18',
)
INTERPRET_DEFAULT_FONT_SIZE = FEATURE_NAME_FONT_SIZE

# (positive / increase color, negative / decrease color)
INTERPRET_COLOR_PRESETS = {
    'SHAP default': ('#ff0052', '#1e88e5'),
    'Red / Blue': ('#E53935', '#1565C0'),
    'Pink / Teal': ('#ff0052', '#00897B'),
    'Orange / Navy': ('#FB8C00', '#3949AB'),
    'Purple / Green': ('#6A1B9A', '#7CB342'),
    'Coral / Steel': ('#FF6F61', '#607D8B'),
    'Magenta / Cyan': ('#D81B60', '#00ACC1'),
    'Brown / Sky': ('#6D4C41', '#42A5F5'),
    'Gold / Indigo': ('#FFC107', '#3F51B5'),
    'Lime / Maroon': ('#AFB42B', '#880E4F'),
    'Cherry / Ocean': ('#C62828', '#0277BD'),
    'Amber / Violet': ('#FF8F00', '#5E35B1'),
}
INTERPRET_DEFAULT_COLOR_PRESET = 'SHAP default'
INTERPRET_COLOR_PRESET_NAMES = tuple(INTERPRET_COLOR_PRESETS.keys())
# Older names, still imported elsewhere
INTERPRET_BAR_COLOR_PRESETS = INTERPRET_COLOR_PRESETS
INTERPRET_DEFAULT_BAR_COLOR_PRESET = INTERPRET_DEFAULT_COLOR_PRESET
INTERPRET_BAR_COLOR_PRESET_NAMES = INTERPRET_COLOR_PRESET_NAMES


def enforce_white_figure_background(fig) -> None:
    """Apply the current GUI theme background to figure and axes."""
    if fig is None:
        return
    from shared.gui.gui_theme import apply_matplotlib_figure_theme
    apply_matplotlib_figure_theme(fig)


def lime_explanation_table_colors(importance: float, *, dark: Optional[bool] = None) -> tuple[str, str]:
    """Return (facecolor, text_color) for one LIME explanation table row."""
    from shared.gui.gui_theme import is_dark_mode
    if dark is None:
        dark = is_dark_mode()
    if importance > 0:
        if dark:
            return '#1e4620', '#c8e6c9'
        return '#d4edda', '#155724'
    if dark:
        return '#5c1a1a', '#ef9a9a'
    return '#f8d7da', '#721c24'


def lime_explanation_table_header_colors(*, dark: Optional[bool] = None) -> tuple[str, str]:
    """Return (facecolor, text_color) for the LIME explanation table header row."""
    from shared.gui.gui_theme import is_dark_mode
    if dark is None:
        dark = is_dark_mode()
    if dark:
        return '#5f3dc4', '#FFFFFF'
    return '#6c5ce7', '#FFFFFF'


def style_lime_explanation_table(table, df_display, *, dark: Optional[bool] = None) -> None:
    """Color LIME table cells with contrast-safe text in light and dark themes."""
    header_bg, header_fg = lime_explanation_table_header_colors(dark=dark)
    for col in (0, 1):
        cell = table[(0, col)]
        cell.set_facecolor(header_bg)
        cell.set_text_props(weight='bold', color=header_fg)
    for i in range(len(df_display)):
        importance = float(df_display.iloc[i]['Importance'])
        bg, fg = lime_explanation_table_colors(importance, dark=dark)
        for col in (0, 1):
            cell = table[(i + 1, col)]
            cell.set_facecolor(bg)
            cell.set_text_props(color=fg)
        table[(i + 1, 1)].get_text().set_text(f'{importance:.4f}')

def shorten_feature_display_name(name: str, max_len: int = 42) -> str:
    """Return the feature name unchanged; ``max_len`` is ignored."""
    del max_len
    return str(name)


def format_feature_names_for_display(names: Sequence[str], max_len: int = 42) -> List[str]:
    """Return the feature names unchanged; ``max_len`` is ignored."""
    del max_len
    return [str(n) for n in names]


FORCE_PLOT_MAX_DISPLAY = 8
FORCE_PLOT_LABEL_FONT_SIZE = 10
FORCE_PLOT_TEXT_ROTATION = 45
FORCE_PLOT_CONTRIBUTION_THRESHOLD = 0.08
FORCE_PLOT_MIN_VIEWPORT_HEIGHT_RATIO = 0.92
FORCE_PLOT_MIN_VIEWPORT_WIDTH_RATIO = 0.96
FORCE_PLOT_DISPLAY_SCALE_BOOST = 1.06
FORCE_PLOT_TEXT_ROTATION_ALLOWED = (0, 15, 30, 45, 60, 75, 90)
INTERPRET_FORCE_TEXT_ROTATION_OPTIONS = tuple(
    f'{degrees}°' for degrees in FORCE_PLOT_TEXT_ROTATION_ALLOWED
)
INTERPRET_DEFAULT_FORCE_TEXT_ROTATION = FORCE_PLOT_TEXT_ROTATION


def parse_force_text_rotation(value) -> int:
    """Return a supported force-plot label angle in 15° steps from 0 to 90."""
    allowed = FORCE_PLOT_TEXT_ROTATION_ALLOWED
    if value is None:
        return INTERPRET_DEFAULT_FORCE_TEXT_ROTATION
    if isinstance(value, str):
        raw = value.replace('°', '').replace('deg', '').strip()
        try:
            value = float(raw)
        except ValueError:
            return INTERPRET_DEFAULT_FORCE_TEXT_ROTATION
    try:
        degrees = int(round(float(value)))
    except (TypeError, ValueError):
        return INTERPRET_DEFAULT_FORCE_TEXT_ROTATION
    return min(allowed, key=lambda item: abs(item - degrees))


def force_text_rotation_label(degrees) -> str:
    return f'{parse_force_text_rotation(degrees)}°'


def _format_force_feature_value(value) -> str:
    """Compact display value for SHAP force-plot feature labels.

    Integers are shown as is, floats with up to 4 decimals (trailing zeros
    stripped; 4 significant digits when abs >= 1000 or below 0.01), and None
    or NaN as an empty string.
    """
    import numpy as np

    if value is None:
        return ''
    if isinstance(value, str):
        return value
    try:
        if np.isnan(value):
            return ''
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        val = float(value)
        if abs(val) >= 1000 or (0 < abs(val) < 0.01):
            return f'{val:.4g}'
        text = f'{val:.4f}'.rstrip('0').rstrip('.')
        return text if text else '0'
    return str(value)


def aggregate_force_plot_features(
    shap_row,
    feature_row,
    feature_names: Sequence[str],
    *,
    max_display: int = FORCE_PLOT_MAX_DISPLAY,
):
    """
    Keep the most important features for a readable force plot.

    Remaining features are merged into a single ``N other features`` entry so
    the prediction total is preserved.
    """
    import numpy as np

    shap_arr = np.asarray(shap_row, dtype=float).ravel()
    if hasattr(feature_row, 'values'):
        feat_arr = np.asarray(feature_row.values, dtype=object).ravel()
    else:
        feat_arr = np.asarray(feature_row, dtype=object).ravel()
    names = [str(n) for n in feature_names]
    if len(shap_arr) == 0:
        return shap_arr, feat_arr, names

    order = np.argsort(np.abs(shap_arr))[::-1]
    max_display = max(3, int(max_display))

    if len(order) <= max_display:
        idx = order
        return (
            shap_arr[idx],
            [_format_force_feature_value(feat_arr[i]) for i in idx],
            [names[i] for i in idx],
        )

    top_idx = order[: max_display - 1]
    other_idx = order[max_display - 1 :]
    other_shap = float(shap_arr[other_idx].sum())
    out_shap = np.concatenate([shap_arr[top_idx], [other_shap]])
    out_feat = [_format_force_feature_value(feat_arr[i]) for i in top_idx] + ['']
    out_names = [names[i] for i in top_idx] + [f'{len(other_idx)} other features']
    return out_shap, out_feat, out_names


def force_plot_figsize(n_features: int, *, text_rotation: int = FORCE_PLOT_TEXT_ROTATION) -> tuple:
    """
    Wide figure for the additive force bar with room for labels underneath.

    Taller when labels are rotated so long feature names stay inside the axes.
    """
    n = max(1, int(n_features))
    rot = parse_force_text_rotation(text_rotation)
    width = max(18.0, min(28.0, 1.35 * n + 14.0))
    if rot >= 75:
        height = 8.8
    elif rot >= 45:
        height = 8.0
    elif rot >= 15:
        height = 7.4
    else:
        height = 6.8
    return (width, height)


def force_plot_canvas_scale(
    natural_width: int,
    natural_height: int,
    avail_width: int,
    avail_height: int,
) -> float:
    """Fit the force plot inside the viewport without inflating empty margins."""
    if natural_width <= 0 or natural_height <= 0:
        return 1.0

    target_w = max(120, int(avail_width * FORCE_PLOT_MIN_VIEWPORT_WIDTH_RATIO))
    target_h = max(120, int(avail_height * FORCE_PLOT_MIN_VIEWPORT_HEIGHT_RATIO))
    scale_w = target_w / natural_width
    scale_h = target_h / natural_height
    return min(scale_w, scale_h) * FORCE_PLOT_DISPLAY_SCALE_BOOST


def _format_force_output_value(value) -> str:
    """Readable prediction / base value label on the force-plot axis."""
    import numpy as np

    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(val):
        return str(value)
    if abs(val) >= 1000 or (0 < abs(val) < 0.01):
        return f'{val:.4g}'
    if abs(val) >= 10:
        return f'{val:.2f}'
    text = f'{val:.3f}'.rstrip('0').rstrip('.')
    return text if text else '0'


def _shap_patch_is_positive(patch) -> Optional[bool]:
    """Infer whether a SHAP segment increases or decreases the model output."""
    get_width = getattr(patch, 'get_width', None)
    if callable(get_width):
        try:
            width = get_width()
            if width > 0:
                return True
            if width < 0:
                return False
        except Exception:
            pass
    try:
        r, g, b = to_rgb(patch.get_facecolor())[:3]
    except Exception:
        return None
    return r > max(g, b)


def _force_patch_is_filled(patch) -> bool:
    getter = getattr(patch, 'get_fill', None)
    if callable(getter) and not getter():
        return False
    try:
        fc = patch.get_facecolor()
        rgba = np.asarray(fc, dtype=float).reshape(-1)
        if rgba.size >= 4 and float(rgba[3]) <= 0.02:
            return False
    except Exception:
        return False
    return True


def _is_force_bar_polygon(patch) -> bool:
    """True for additive force-plot bar segments (y near 0), not label shading."""
    if not _force_patch_is_filled(patch):
        return False
    try:
        verts = np.asarray(patch.get_path().vertices)
        if verts.shape[0] < 3:
            return False
        y_min = float(np.min(verts[:, 1]))
        y_max = float(np.max(verts[:, 1]))
    except Exception:
        return False
    return y_min >= -0.03 and 0.04 <= y_max <= 0.22


def _force_text_bbox(*, gui_mode=None, interpret=None):
    theme = _interpret_plot_theme(gui_mode=gui_mode, interpret=interpret)
    if theme:
        return dict(facecolor=theme['legend_face'], edgecolor='none', pad=1.8, alpha=0.92)
    return dict(facecolor='white', edgecolor='none', pad=1.8, alpha=0.92)


def _style_force_axis_label(text, *, x, y, fontsize, alpha=0.78, gui_mode=None, interpret=None) -> None:
    theme = _interpret_plot_theme(gui_mode=gui_mode, interpret=interpret)
    text.set_position((x, y))
    text.set_fontsize(fontsize)
    text.set_alpha(alpha)
    text.set_ha('center')
    text.set_va('center')
    text.set_bbox(_force_text_bbox(gui_mode=gui_mode, interpret=interpret))
    if theme:
        text.set_color(theme['text'])
    text.set_clip_on(False)
    text.set_zorder(11)


def _style_force_axis_value(text, *, x, y, value, fontsize, gui_mode=None, interpret=None) -> None:
    theme = _interpret_plot_theme(gui_mode=gui_mode, interpret=interpret)
    text.set_text(_format_force_output_value(value))
    text.set_position((x, y))
    text.set_fontsize(fontsize)
    text.set_fontweight('bold')
    text.set_ha('center')
    text.set_va('center')
    text.set_color(theme['text'] if theme else '#1a1a1a')
    text.set_bbox(_force_text_bbox(gui_mode=gui_mode, interpret=interpret))
    text.set_clip_on(False)
    text.set_zorder(12)


def _style_shap_force_figure(
    fig,
    *,
    fonts: Optional[dict] = None,
    positive_color: Optional[str] = None,
    negative_color: Optional[str] = None,
    text_rotation: Optional[int] = None,
    gui_mode=None,
    interpret=None,
) -> None:
    """Improve margins, fonts, and colors for matplotlib SHAP force plots."""
    if fig is None:
        return

    fonts = fonts or interpret_font_sizes()
    pos_color = positive_color or COLOR_HIGH_FEATURE
    neg_color = negative_color or COLOR_LOW_FEATURE
    feat_size = max(6, int(fonts['feature']))
    rot = parse_force_text_rotation(text_rotation)
    fig_color, ax_color, tick_color, label_color, title_color, spine_color, theme = (
        _interpret_axis_colors(gui_mode=gui_mode, interpret=interpret)
    )

    fig._interpret_plot_kind = 'force'
    fig.patch.set_facecolor(fig_color)

    if rot >= 75:
        ylim_low, bottom = -0.78, 0.36
    elif rot >= 45:
        ylim_low, bottom = -0.64, 0.26
    elif rot >= 15:
        ylim_low, bottom = -0.58, 0.20
    else:
        ylim_low, bottom = -0.52, 0.16

    for ax in fig.get_axes():
        ax.set_facecolor(ax_color)
        ax.set_ylim(ylim_low, 0.50)

        fx_label = None
        base_label = None
        numeric_items = []

        for text in list(ax.texts):
            raw = (text.get_text() or '').strip()
            if raw == 'f(x)':
                fx_label = text
            elif raw == 'base value':
                base_label = text
            else:
                try:
                    val = float(raw)
                except ValueError:
                    continue
                x_pos, y_pos = text.get_position()
                numeric_items.append((text, float(x_pos), float(y_pos), val))

        out_x = float(fx_label.get_position()[0]) if fx_label is not None else None
        base_x = float(base_label.get_position()[0]) if base_label is not None else None

        out_item = None
        if numeric_items:
            if out_x is not None:
                out_item = min(
                    numeric_items,
                    key=lambda item: abs(item[1] - out_x) + (0.0 if item[2] > 0.10 else 5.0),
                )
            else:
                out_item = max(numeric_items, key=lambda item: item[2])
                out_x = out_item[1]

        label_y = 0.42
        value_y = 0.26
        legend_y = 0.47
        x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
        legend_offset = max(x_span * 0.07, 0.04)

        if out_item is not None and out_x is not None:
            _style_force_axis_value(
                out_item[0],
                x=out_x,
                y=value_y,
                value=out_item[3],
                fontsize=fonts['annotation'],
                gui_mode=gui_mode,
                interpret=interpret,
            )

        if fx_label is not None and out_x is not None:
            _style_force_axis_label(
                fx_label, x=out_x, y=label_y, fontsize=fonts['tick'],
                gui_mode=gui_mode, interpret=interpret,
            )

        if base_label is not None and base_x is not None:
            _style_force_axis_label(
                base_label, x=base_x, y=label_y, fontsize=fonts['tick'],
                gui_mode=gui_mode, interpret=interpret,
            )
            base_item = None
            out_artist = out_item[0] if out_item is not None else None
            x_tol = max(
                abs((out_x if out_x is not None else base_x) - base_x) * 0.25,
                x_span * 0.012,
            )
            tagged = getattr(ax, '_interpret_force_base_value_artist', None)
            if tagged is not None:
                base_item = (tagged, base_x, value_y, base_x)
            else:
                for item in numeric_items:
                    if item[0] is out_artist:
                        continue
                    if abs(item[1] - base_x) <= x_tol and item[2] > 0.08:
                        base_item = item
                        break
            if base_item is not None:
                _style_force_axis_value(
                    base_item[0],
                    x=base_x,
                    y=value_y,
                    value=base_x,
                    fontsize=fonts['annotation'],
                    gui_mode=gui_mode,
                    interpret=interpret,
                )
                ax._interpret_force_base_value_artist = base_item[0]
            else:
                artist = ax.text(
                    base_x,
                    value_y,
                    _format_force_output_value(base_x),
                    fontsize=fonts['annotation'],
                    fontweight='bold',
                    ha='center',
                    va='center',
                    color=theme['text'] if theme else '#1a1a1a',
                    bbox=_force_text_bbox(gui_mode=gui_mode, interpret=interpret),
                    clip_on=False,
                    zorder=12,
                )
                ax._interpret_force_base_value_artist = artist

        for text in ax.texts:
            raw = (text.get_text() or '').strip()
            if theme:
                text.set_color(tick_color)
            if raw == 'higher' and out_x is not None:
                text.set_position((out_x - legend_offset, legend_y))
                text.set_fontsize(fonts['tick'])
                text.set_clip_on(False)
            elif raw == 'lower' and out_x is not None:
                text.set_position((out_x + legend_offset, legend_y))
                text.set_fontsize(fonts['tick'])
                text.set_clip_on(False)
            elif raw.startswith('$'):
                x_pos, _ = text.get_position()
                if out_x is not None and abs(x_pos - out_x) < legend_offset * 0.5:
                    text.set_position((x_pos, legend_y + 0.02))
                    text.set_fontsize(fonts['tick'])
                    text.set_clip_on(False)
            elif raw in ('f(x)', 'base value'):
                continue
            else:
                try:
                    float(raw)
                    continue
                except ValueError:
                    pass
                y_pos = text.get_position()[1]
                if y_pos <= 0.08:
                    text.set_fontsize(feat_size)
                    text.set_clip_on(False)
                    text.set_zorder(8)
                    if rot:
                        text.set_rotation(rot)
                        text.set_ha('right')
                        text.set_va('top')

        for label in ax.get_xticklabels():
            label.set_fontsize(fonts['tick'])
            if theme:
                label.set_color(tick_color)

        ax.spines['top'].set_color(spine_color)
        ax.spines['top'].set_visible(True)
        if theme:
            for spine in ax.spines.values():
                spine.set_color(spine_color)
            ax.tick_params(axis='both', colors=tick_color)
            if ax.get_xlabel():
                ax.set_xlabel(ax.get_xlabel(), color=label_color)
            if ax.get_ylabel():
                ax.set_ylabel(ax.get_ylabel(), color=label_color)

        for patch in ax.patches:
            if not _is_force_bar_polygon(patch):
                continue
            sign = _shap_patch_is_positive(patch)
            if sign is True:
                patch.set_facecolor(pos_color)
            elif sign is False:
                patch.set_facecolor(neg_color)

    try:
        fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=bottom)
    except Exception:
        pass


def shap_impact_axis_label(interpret) -> str:
    if getattr(interpret, 'is_survival', False):
        return 'SHAP value (impact on predicted risk score)'
    return 'SHAP value (impact on model output)'


def shap_plot_context_subtitle(interpret) -> str:
    parts: List[str] = []
    if getattr(interpret, 'is_survival', False):
        model = getattr(interpret, 'survival_model_name', None) or 'Survival model'
        parts.extend([f'Model: {abbreviate(model, category="survival")}', 'Target: risk score'])
    if hasattr(interpret, 'X_test') and hasattr(interpret.X_test, 'columns'):
        parts.append(f'{len(interpret.X_test.columns)} features')
    if hasattr(interpret, 'X_test') and hasattr(interpret.X_test, '__len__'):
        parts.append(f'n={len(interpret.X_test)} test')
    return ' · '.join(parts)


def shap_plot_title(base_title: str, interpret) -> str:
    if base_title.startswith('SHAP') or base_title.startswith('SurvSHAP'):
        title = base_title
    else:
        title = f'SHAP — {base_title}'
    method = str(getattr(interpret, 'method', '') or '').strip().lower()
    label = str(getattr(interpret, 'shap_algorithm_label', '') or '').strip()
    if method == 'shap' and label and label not in title:
        title = f'{title} [{label}]'
    return title


def shap_beeswarm_colormap(
    low_color: Optional[str] = None,
    high_color: Optional[str] = None,
):
    """SHAP-like gradient from blue through white to pink/red."""
    low = low_color or COLOR_LOW_FEATURE
    high = high_color or COLOR_HIGH_FEATURE
    return LinearSegmentedColormap.from_list(
        'gui_shap',
        [low, '#f7f7f7', high],
        N=256,
    )


def interpret_bar_colors_from_preset(preset_name: Optional[str] = None) -> tuple:
    """Return (positive_color, negative_color) for interpretability plots."""
    key = (preset_name or INTERPRET_DEFAULT_COLOR_PRESET).strip()
    return INTERPRET_COLOR_PRESETS.get(key, INTERPRET_COLOR_PRESETS[INTERPRET_DEFAULT_COLOR_PRESET])


interpret_colors_from_preset = interpret_bar_colors_from_preset


def interpret_style_kwargs(style_state: Optional[dict] = None) -> dict:
    """Extract font_size, color preset, and force-plot rotation from popup style_state."""
    state = style_state or {}
    return {
        'font_size': state.get('font_size'),
        'bar_color_preset': state.get('bar_color_preset') or state.get('color_preset'),
        'text_rotation': parse_force_text_rotation(state.get('text_rotation')),
    }


def interpret_font_sizes(base_size: Optional[int] = None) -> dict:
    """Typography scale for interpretability plots (matches classification chart pattern)."""
    size = int(base_size or INTERPRET_DEFAULT_FONT_SIZE)
    return {
        'feature': size,
        'axis': size + 3,
        'tick': max(6, size + 1),
        'annotation': max(7, size + 2),
        'title': size + 4,
    }


def shap_summary_plot_size(
    n_features: int,
    feature_names: Optional[Sequence[str]] = None,
) -> tuple:
    """Width/height in inches, with extra width for long radiomics feature names."""
    n = max(1, int(n_features))
    height = max(5.5, 0.45 * n + 2.2)
    width = _figure_width_for_feature_names(
        feature_names,
        minimum=12.0,
        maximum=INTERPRETABILITY_MAX_FIGURE_WIDTH,
        plot_kind=None,
    )
    return (width, height)


def _longest_label_chars(
    feature_names: Optional[Sequence[str]],
    *,
    default: int = 32,
) -> int:
    if not feature_names:
        return default
    return max((len(str(name)) for name in feature_names), default=default)


def _figure_width_for_feature_names(
    feature_names: Optional[Sequence[str]],
    *,
    minimum: float = INTERPRETABILITY_MIN_FIGURE_WIDTH,
    maximum: float = INTERPRETABILITY_MAX_FIGURE_WIDTH,
    plot_kind: Optional[str] = None,
) -> float:
    """Figure width in inches from y-axis label length (value = name on waterfall plots)."""
    if not feature_names:
        width = minimum
    else:
        longest = _longest_label_chars(feature_names)
        # About 0.14 in per character at feature tick size keeps long radiomics names readable.
        width = max(minimum, min(maximum, 9.0 + longest * 0.14))

    kind = (plot_kind or '').strip().lower()
    if kind in ('summary', 'violin', 'bar'):
        width = max(width, minimum + 2.0)
    return min(maximum, width)


def _waterfall_plot_figsize(
    feature_names: Optional[Sequence[str]] = None,
    *,
    max_features: int = 20,
    n_yticks: int = 0,
    tick_labels: Optional[Sequence[str]] = None,
) -> tuple:
    """Figure size for SHAP waterfall plots: "value = name" labels plus bar area."""
    labels = list(tick_labels or feature_names or [])
    n = max(4, n_yticks or len(labels) or int(max_features))
    longest = _longest_label_chars(labels)
    label_gutter_in = max(2.0, min(6.0, 0.11 * longest + 1.2))
    plot_body_in = max(7.5, min(11.0, 6.0 + 0.10 * n))
    width = label_gutter_in + plot_body_in + 0.8
    height = max(7.5, 0.45 * n + 2.5)
    return (width, height)


def _decision_plot_figsize(
    feature_names: Optional[Sequence[str]] = None,
    *,
    max_features: int = 20,
    n_yticks: int = 0,
) -> tuple:
    """Figure size for SHAP decision plots: label gutter plus plot body, in inches."""
    names = list(feature_names or [])
    n = max(4, n_yticks or len(names) or int(max_features))
    longest = _longest_label_chars(names)
    label_gutter_in = max(1.6, min(5.5, 0.10 * longest + 1.0))
    plot_body_in = max(8.0, min(12.0, 6.5 + 0.08 * n))
    width = label_gutter_in + plot_body_in + 0.8
    height = max(7.5, 0.30 * n + 3.8)
    return (width, height)


def _polish_decision_layout(
    fig,
    *,
    feature_names: Optional[Sequence[str]] = None,
    fonts: Optional[dict] = None,
    max_features: int = 20,
    tick_color: Optional[str] = None,
) -> None:
    """Center decision plot content and keep top/bottom scale labels visible."""
    fonts = fonts or interpret_font_sizes()
    primary_ax = _primary_shap_axis(fig)
    tick_names = _ytick_feature_names(primary_ax)
    names = list(tick_names) if tick_names else list(feature_names or [])
    n_y = len(tick_names) if tick_names else 0

    width, height = _decision_plot_figsize(
        names, max_features=max_features, n_yticks=n_y,
    )
    fig.set_size_inches(width, height)
    fig.set_dpi(DISPLAY_PLOT_DPI)

    try:
        # Reserve headroom for the top output-value scale SHAP draws above the plot.
        fig.tight_layout(pad=1.1, rect=[0.0, 0.06, 1.0, 0.90])
    except Exception:
        pass

    if primary_ax is None:
        return

    pos = primary_ax.get_position()
    longest = _longest_label_chars(names)
    label_gutter_in = max(1.6, min(5.5, 0.10 * longest + 1.0))
    target_left = min(0.36, max(0.10, label_gutter_in / max(width, 1.0)))
    plot_width = min(0.93, pos.x1) - target_left
    if plot_width > 0.25 and abs(pos.x0 - target_left) > 0.03:
        primary_ax.set_position([target_left, pos.y0, plot_width, pos.height])

    if names:
        _apply_feature_tick_font(
            primary_ax, names, font_size=fonts['feature'], tick_color=tick_color,
        )
    primary_ax.tick_params(axis='y', pad=4)
    for lbl in primary_ax.get_yticklabels():
        lbl.set_horizontalalignment('right')


def _subplot_margins_for_feature_names(
    feature_names: Optional[Sequence[str]],
    plot_kind: str,
) -> tuple:
    """Return (left, right, top, bottom) fractions for long y-axis labels."""
    longest = _longest_label_chars(feature_names, default=32)
    left = min(0.78, max(0.32, 0.20 + longest * 0.0050))
    if plot_kind == 'summary':
        right = 0.86
        bottom = 0.14
    elif plot_kind == 'bar':
        right = 0.90
        bottom = 0.14
    elif plot_kind == 'violin':
        right = 0.82
        bottom = 0.14
    else:
        right = 0.88
        bottom = 0.14
    return left, right, 0.96, bottom


def _ytick_feature_names(ax) -> List[str]:
    if ax is None:
        return []
    return [lbl.get_text() for lbl in ax.get_yticklabels() if (lbl.get_text() or '').strip()]


def interpretability_display_figsize(
    plot_id: str,
    *,
    max_features: int = 20,
    n_force_features: int = 10,
    feature_names: Optional[Sequence[str]] = None,
    text_rotation: Optional[int] = None,
) -> tuple:
    """Figure size in inches for on-screen interpretability plots."""
    pid = (plot_id or '').strip().lower()
    n = max(4, int(max_features))

    if 'summary' in pid:
        return shap_summary_plot_size(n, feature_names)
    if 'waterfall' in pid:
        return _waterfall_plot_figsize(feature_names, max_features=n)
    if 'force' in pid:
        return force_plot_figsize(
            n_force_features,
            text_rotation=parse_force_text_rotation(text_rotation),
        )
    if 'heatmap' in pid:
        width = _figure_width_for_feature_names(feature_names, plot_kind='heatmap')
        return (max(width, 14.0), max(8.5, 0.28 * n + 5.0))
    if 'decision' in pid:
        return _decision_plot_figsize(feature_names, max_features=n)
    if 'violin' in pid:
        width = _figure_width_for_feature_names(feature_names, plot_kind='violin')
        return (width, max(7.5, 0.38 * n + 3.0))
    if 'bar' in pid or pid == 'perm_plot':
        width = _figure_width_for_feature_names(feature_names, plot_kind='bar')
        return (width, max(7.0, 0.38 * n + 2.5))
    if 'dependence' in pid:
        return (10.0, 7.0)
    if 'lines' in pid:
        return (10.0, max(6.0, 0.3 * n + 3.2))
    return (16.0, 8.5)


def _resize_figure_for_display(
    fig,
    plot_kind: str,
    *,
    max_features: int = 20,
    feature_names: Optional[Sequence[str]] = None,
) -> None:
    """Set figure inches + DPI used for scrollable Qt canvas (ROC-style)."""
    if fig is None:
        return
    primary_ax = _primary_shap_axis(fig)
    tick_names = _ytick_feature_names(primary_ax)
    names = list(tick_names) if tick_names else list(feature_names or [])
    n_y = len(tick_names) if tick_names else 0
    n = max(4, n_y or int(max_features))

    height_by_kind = {
        'waterfall': max(8.0, 0.45 * n + 2.5),
        'bar': max(7.0, 0.42 * n + 2.5),
        'violin': max(7.5, 0.4 * n + 3.0),
        'heatmap': max(8.5, 0.28 * n + 5.0),
        'decision': max(8.0, 0.32 * n + 4.0),
    }
    if plot_kind == 'summary':
        width, height = shap_summary_plot_size(n, names)
    elif plot_kind == 'decision':
        width, height = _decision_plot_figsize(names, max_features=n)
    elif plot_kind == 'waterfall':
        width, height = _waterfall_plot_figsize(names, max_features=n, tick_labels=names)
    else:
        width = _figure_width_for_feature_names(names, plot_kind=plot_kind)
        height = height_by_kind.get(plot_kind, 8.5)
    fig.set_size_inches(width, height)
    fig.set_dpi(DISPLAY_PLOT_DPI)


def _primary_shap_axis(fig):
    candidates = []
    for ax in fig.get_axes():
        if getattr(ax, 'name', '') == 'colorbar':
            continue
        n_y = len(ax.get_yticklabels())
        if n_y > 0:
            candidates.append((n_y, ax))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    non_cb = [a for a in fig.get_axes() if getattr(a, 'name', '') != 'colorbar']
    return non_cb[0] if non_cb else None


def _format_shap_hover_number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 1000 or (abs(number) > 0 and abs(number) < 1e-3):
        return f'{number:.4g}'
    text = f'{number:.4f}'.rstrip('0').rstrip('.')
    return text or '0'


def _feature_name_for_y(y: float, yticks, ylabels: Sequence[str]) -> str:
    if not len(yticks) or not ylabels:
        return 'Feature'
    try:
        idx = int(min(range(len(yticks)), key=lambda i: abs(float(yticks[i]) - float(y))))
    except Exception:
        return 'Feature'
    if 0 <= idx < len(ylabels):
        name = (ylabels[idx] or '').strip()
        return name or f'Feature {idx + 1}'
    return 'Feature'


def _disconnect_plot_hover(canvas) -> None:
    old_cid = getattr(canvas, '_interpret_plot_hover_cid', None)
    if old_cid is None:
        old_cid = getattr(canvas, '_shap_summary_hover_cid', None)
    if old_cid is not None:
        try:
            canvas.mpl_disconnect(old_cid)
        except Exception:
            pass
    canvas._interpret_plot_hover_cid = None
    canvas._shap_summary_hover_cid = None


def _create_hover_annotation(ax):
    annot = ax.annotate(
        '',
        xy=(0, 0),
        xytext=(12, 12),
        textcoords='offset points',
        bbox={
            'boxstyle': 'round,pad=0.35',
            'fc': '#ffffff',
            'ec': '#636e72',
            'lw': 0.8,
            'alpha': 0.95,
        },
        fontsize=8,
        color='#2d3436',
        zorder=20,
    )
    annot.set_visible(False)
    highlight = ax.scatter(
        [], [],
        s=54,
        facecolors='none',
        edgecolors='#2d3436',
        linewidths=1.2,
        zorder=19,
    )
    highlight.set_visible(False)
    return annot, highlight


def _bind_point_hover(canvas, ax, points, *, text_fn, hit_radius_px: float = 12.0) -> bool:
    if ax is None or not points:
        return False
    _disconnect_plot_hover(canvas)
    annot, highlight = _create_hover_annotation(ax)
    radius2 = float(hit_radius_px) ** 2

    def _nearest(event):
        if event.x is None or event.y is None:
            return None
        best = None
        best_dist = None
        for point in points:
            try:
                display = ax.transData.transform((point['x'], point['y']))
                dist = (display[0] - event.x) ** 2 + (display[1] - event.y) ** 2
            except Exception:
                continue
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best = point
        if best is None or best_dist is None or best_dist > radius2:
            return None
        return best

    def _on_move(event):
        if event.inaxes is not ax:
            if annot.get_visible():
                annot.set_visible(False)
                highlight.set_visible(False)
                canvas.draw_idle()
            return
        point = _nearest(event)
        if point is None:
            if annot.get_visible():
                annot.set_visible(False)
                highlight.set_visible(False)
                canvas.draw_idle()
            return
        annot.xy = (point['x'], point['y'])
        annot.set_text(text_fn(point))
        annot.set_visible(True)
        highlight.set_offsets([[point['x'], point['y']]])
        highlight.set_visible(True)
        canvas.draw_idle()

    cid = canvas.mpl_connect('motion_notify_event', _on_move)
    canvas._interpret_plot_hover_cid = cid
    canvas._shap_summary_hover_cid = cid  # older attribute name
    canvas.figure._interpret_plot_hover_enabled = True
    return True


def collect_shap_summary_hover_points(ax) -> List[dict]:
    """
    Extract beeswarm dots from a SHAP summary / violin axis.

    Each point includes display/data coords, SHAP value (x), feature value (color
    array when present), and the feature name from the nearest y-tick label.
    """
    if ax is None:
        return []
    yticks = list(ax.get_yticks())
    ylabels = [lbl.get_text() for lbl in ax.get_yticklabels()]
    points: List[dict] = []
    for collection in ax.collections:
        try:
            offsets = collection.get_offsets()
        except Exception:
            continue
        if offsets is None or len(offsets) == 0:
            continue
        try:
            color_values = collection.get_array()
        except Exception:
            color_values = None
        for i, offset in enumerate(offsets):
            try:
                x = float(offset[0])
                y = float(offset[1])
            except Exception:
                continue
            feature_value = None
            if color_values is not None:
                try:
                    feature_value = float(color_values[i])
                    if feature_value != feature_value:  # NaN
                        feature_value = None
                except Exception:
                    feature_value = None
            points.append({
                'x': x,
                'y': y,
                'shap': x,
                'feature_value': feature_value,
                'feature': _feature_name_for_y(y, yticks, ylabels),
                'artist': collection,
                'index': i,
                'collection_size': int(len(offsets)),
            })
    return points


def collect_scatter_hover_points(ax, *, x_label: str = 'x', y_label: str = 'y') -> List[dict]:
    """Collect generic scatter points (e.g. SHAP dependence / PDP scatter)."""
    if ax is None:
        return []
    xlabel = (ax.get_xlabel() or x_label or 'x').strip() or 'x'
    ylabel = (ax.get_ylabel() or y_label or 'y').strip() or 'y'
    points: List[dict] = []
    for collection in ax.collections:
        try:
            offsets = collection.get_offsets()
        except Exception:
            continue
        if offsets is None or len(offsets) == 0:
            continue
        try:
            color_values = collection.get_array()
        except Exception:
            color_values = None
        for i, offset in enumerate(offsets):
            try:
                x = float(offset[0])
                y = float(offset[1])
            except Exception:
                continue
            color_value = None
            if color_values is not None:
                try:
                    color_value = float(color_values[i])
                except Exception:
                    color_value = None
            points.append({
                'x': x,
                'y': y,
                'x_label': xlabel,
                'y_label': ylabel,
                'color_value': color_value,
            })
    return points


def collect_bar_hover_points(ax) -> List[dict]:
    """Collect horizontal or vertical bar patches with tick labels."""
    if ax is None:
        return []
    ylabels = [lbl.get_text().strip() for lbl in ax.get_yticklabels()]
    xlabels = [lbl.get_text().strip() for lbl in ax.get_xticklabels()]
    yticks = list(ax.get_yticks())
    xticks = list(ax.get_xticks())
    points: List[dict] = []
    for patch in getattr(ax, 'patches', []):
        try:
            x = float(patch.get_x())
            y = float(patch.get_y())
            width = float(patch.get_width())
            height = float(patch.get_height())
        except Exception:
            continue
        # Horizontal bars are most common in interpretability charts.
        if abs(width) >= abs(height):
            cx = x + width / 2.0
            cy = y + height / 2.0
            label = _feature_name_for_y(cy, yticks, ylabels)
            value = width
            orientation = 'h'
        else:
            cx = x + width / 2.0
            cy = y + height / 2.0
            label = _feature_name_for_y(cx, xticks, xlabels)
            value = height
            orientation = 'v'
        if not label or label == 'Feature':
            continue
        points.append({
            'x': cx,
            'y': cy,
            'feature': label,
            'value': value,
            'orientation': orientation,
        })
    return points


def collect_line_hover_points(ax, *, max_points_per_line: int = 250) -> List[dict]:
    """Sample points along Line2D artists (PDP / ICE curves)."""
    if ax is None:
        return []
    xlabel = (ax.get_xlabel() or 'Feature').strip() or 'Feature'
    ylabel = (ax.get_ylabel() or 'Prediction').strip() or 'Prediction'
    points: List[dict] = []
    for line_idx, line in enumerate(getattr(ax, 'lines', [])):
        try:
            xdata = list(line.get_xdata())
            ydata = list(line.get_ydata())
        except Exception:
            continue
        n = min(len(xdata), len(ydata))
        if n == 0:
            continue
        step = max(1, n // max(1, int(max_points_per_line)))
        for i in range(0, n, step):
            try:
                x = float(xdata[i])
                y = float(ydata[i])
            except Exception:
                continue
            if x != x or y != y:  # NaN
                continue
            points.append({
                'x': x,
                'y': y,
                'x_label': xlabel,
                'y_label': ylabel,
                'line_index': line_idx,
            })
    return points


def _beeswarm_tooltip(point: dict) -> str:
    feature = point.get('feature') or 'Feature'
    shap_txt = _format_shap_hover_number(point.get('shap'))
    lines = []
    sample_id = point.get('sample_id')
    if sample_id:
        lines.append(f'sample_id = {sample_id}')
    if point.get('feature_value') is None:
        lines.append(f'{feature}')
        lines.append(f'SHAP = {shap_txt}')
    else:
        value_txt = _format_shap_hover_number(point['feature_value'])
        lines.append(f'{feature} = {value_txt}')
        lines.append(f'SHAP = {shap_txt}')
    return '\n'.join(lines)


def _scatter_tooltip(point: dict) -> str:
    lines = []
    sample_id = point.get('sample_id')
    if sample_id:
        lines.append(f'sample_id = {sample_id}')
    x_label = point.get('x_label') or 'x'
    y_label = point.get('y_label') or 'y'
    lines.extend([
        f'{x_label} = {_format_shap_hover_number(point.get("x"))}',
        f'{y_label} = {_format_shap_hover_number(point.get("y"))}',
    ])
    if point.get('color_value') is not None:
        lines.append(f'Color = {_format_shap_hover_number(point["color_value"])}')
    return '\n'.join(lines)


def _survshap_dependence_tooltip(point: dict) -> str:
    """Hover for Survival SurvSHAP Dependence; y is always labeled ``SHAP value``."""
    lines = []
    sample_id = point.get('sample_id')
    if sample_id:
        lines.append(f'sample_id = {sample_id}')
    x_label = point.get('x_label') or 'Feature'
    lines.append(f'{x_label} = {_format_shap_hover_number(point.get("x"))}')
    lines.append(f'SHAP value = {_format_shap_hover_number(point.get("y"))}')
    if point.get('color_value') is not None:
        lines.append(f'Color = {_format_shap_hover_number(point["color_value"])}')
    return '\n'.join(lines)


def _bar_tooltip(point: dict) -> str:
    lines = []
    sample_id = point.get('sample_id')
    if sample_id:
        lines.append(f'sample_id = {sample_id}')
    feature = point.get('feature') or 'Feature'
    value = _format_shap_hover_number(point.get('value'))
    lines.append(f'{feature}')
    lines.append(f'Value = {value}')
    return '\n'.join(lines)


def _line_tooltip(point: dict) -> str:
    lines = []
    sample_id = point.get('sample_id')
    if sample_id:
        lines.append(f'sample_id = {sample_id}')
    x_label = point.get('x_label') or 'Feature'
    y_label = point.get('y_label') or 'Prediction'
    lines.append(f'{x_label} = {_format_shap_hover_number(point.get("x"))}')
    lines.append(f'{y_label} = {_format_shap_hover_number(point.get("y"))}')
    return '\n'.join(lines)


def _as_2d_float_matrix(values) -> Optional[np.ndarray]:
    if values is None:
        return None
    try:
        if hasattr(values, 'values') and not isinstance(values, np.ndarray):
            arr = np.asarray(values.values, dtype=float)
        else:
            arr = np.asarray(values, dtype=float)
    except Exception:
        return None
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        return None
    return arr


def _feature_index_lookup(feature_names: Optional[Sequence[str]]) -> dict:
    lookup = {}
    for idx, name in enumerate(feature_names or []):
        key = str(name).strip()
        if key:
            lookup[key] = idx
            lookup[key.lower()] = idx
    return lookup


def resolve_sample_id_for_beeswarm_point(
    point: dict,
    *,
    sample_ids: Optional[Sequence[str]] = None,
    feature_matrix=None,
    shap_matrix=None,
    feature_names: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """
    Map a beeswarm hover point back to a sample_id.

    Uses the point's ``sample_id``, else the collection index when there is one
    point per sample (SHAP keeps row order), else matches (feature value, SHAP
    value) against the plotted matrices.
    """
    if not sample_ids:
        return None
    fixed = point.get('sample_id')
    if fixed:
        return str(fixed)

    n_ids = len(sample_ids)
    try:
        idx_i = int(point.get('index'))
    except Exception:
        idx_i = None
    collection_size = point.get('collection_size')
    try:
        collection_size = int(collection_size) if collection_size is not None else None
    except Exception:
        collection_size = None
    # One PathCollection per feature with N dots in original row order.
    if (
        idx_i is not None
        and 0 <= idx_i < n_ids
        and collection_size is not None
        and collection_size == n_ids
    ):
        return str(sample_ids[idx_i])

    X = _as_2d_float_matrix(feature_matrix)
    S = _as_2d_float_matrix(shap_matrix)
    if X is None or S is None:
        if idx_i is not None and 0 <= idx_i < n_ids:
            return str(sample_ids[idx_i])
        return None

    n = min(n_ids, X.shape[0], S.shape[0])
    if n <= 0:
        return None
    # Same shape as plotted beeswarm: index is the sample row.
    if idx_i is not None and 0 <= idx_i < n and collection_size == n:
        return str(sample_ids[idx_i])

    lookup = _feature_index_lookup(feature_names)
    feat = str(point.get('feature') or '').strip()
    feat_idx = lookup.get(feat, lookup.get(feat.lower()))
    if feat_idx is None or not (0 <= int(feat_idx) < min(X.shape[1], S.shape[1])):
        # Last resort: trust collection index when in range.
        if idx_i is not None and 0 <= idx_i < n:
            return str(sample_ids[idx_i])
        return None
    feat_idx = int(feat_idx)
    fv = point.get('feature_value')
    sv = point.get('shap')
    if sv is None:
        if idx_i is not None and 0 <= idx_i < n:
            return str(sample_ids[idx_i])
        return None
    try:
        sv = float(sv)
        fv = float(fv) if fv is not None and fv == fv else None
    except Exception:
        if idx_i is not None and 0 <= idx_i < n:
            return str(sample_ids[idx_i])
        return None

    x_col = X[:n, feat_idx]
    s_col = S[:n, feat_idx]
    max_abs_s = float(np.nanmax(np.abs(s_col))) if n else 0.0
    max_abs_x = float(np.nanmax(np.abs(x_col))) if n else 0.0
    # Looser than pure float equality: plot paths often cast float32 / jitter color.
    s_tol = max(1e-5, abs(sv) * 1e-5, max_abs_s * 1e-5)
    x_tol = max(1e-5, (abs(fv) * 1e-5 if fv is not None else 0.0), max_abs_x * 1e-5)

    matches = []
    for i in range(n):
        si = s_col[i]
        if si != si:
            continue
        if abs(float(si) - sv) > s_tol:
            continue
        if fv is None:
            matches.append(i)
            continue
        xi = x_col[i]
        if xi != xi:
            continue
        if abs(float(xi) - fv) <= x_tol:
            matches.append(i)
    if len(matches) == 1:
        return str(sample_ids[matches[0]])
    if len(matches) > 1:
        # Tie-break: closest feature value, then lowest index.
        if fv is not None:
            matches.sort(
                key=lambda i: (abs(float(x_col[i]) - fv), i),
            )
        return str(sample_ids[matches[0]])

    # Soft fallback: nearest by SHAP (primary) + feature value (secondary).
    scale_s = max(s_tol, float(np.nanstd(s_col) or 0.0), 1e-6)
    scale_x = max(x_tol, float(np.nanstd(x_col) or 0.0), 1e-6)
    best_i = None
    best_d = None
    for i in range(n):
        si = s_col[i]
        if si != si:
            continue
        d_s = ((float(si) - sv) / scale_s) ** 2
        if fv is None:
            d = d_s
        else:
            xi = x_col[i]
            if xi != xi:
                continue
            d = d_s + ((float(xi) - fv) / scale_x) ** 2
        if best_d is None or d < best_d:
            best_d = d
            best_i = i
    # Accept generous nearest match; beeswarm color/SHAP casts can drift.
    if best_i is not None and best_d is not None and best_d <= 4.0:
        return str(sample_ids[best_i])
    if idx_i is not None and 0 <= idx_i < n:
        return str(sample_ids[idx_i])
    return None


def enrich_hover_points_with_sample_ids(
    points: List[dict],
    *,
    sample_ids: Optional[Sequence[str]] = None,
    feature_matrix=None,
    shap_matrix=None,
    feature_names: Optional[Sequence[str]] = None,
    fixed_sample_id: Optional[str] = None,
    mode: str = 'beeswarm',
) -> List[dict]:
    """Attach ``sample_id`` onto hover points when resolvable."""
    if not points:
        return points
    if fixed_sample_id:
        for point in points:
            point['sample_id'] = str(fixed_sample_id)
        return points
    if not sample_ids:
        return points

    if mode == 'beeswarm':
        for point in points:
            sid = resolve_sample_id_for_beeswarm_point(
                point,
                sample_ids=sample_ids,
                feature_matrix=feature_matrix,
                shap_matrix=shap_matrix,
                feature_names=feature_names,
            )
            if sid:
                point['sample_id'] = sid
        return points

    if mode == 'scatter':
        # Dependence-style: match by x feature value (+ optional color) when possible.
        X = _as_2d_float_matrix(feature_matrix)
        lookup = _feature_index_lookup(feature_names)
        x_name = str((points[0].get('x_label') if points else '') or '').strip()
        feat_idx = lookup.get(x_name, lookup.get(x_name.lower()))
        if X is not None and feat_idx is not None:
            n = min(len(sample_ids), X.shape[0])
            col = X[:n, int(feat_idx)]
            for point in points:
                try:
                    xv = float(point.get('x'))
                except Exception:
                    continue
                tol = max(1e-6, abs(xv) * 1e-6)
                match = None
                for i in range(n):
                    if col[i] == col[i] and abs(float(col[i]) - xv) <= tol:
                        match = i
                        break
                if match is not None:
                    point['sample_id'] = str(sample_ids[match])
        return points

    if mode == 'line':
        # ICE curves: one line per instance when lengths match.
        for point in points:
            line_idx = point.get('line_index')
            try:
                idx = int(line_idx)
            except Exception:
                continue
            if 0 <= idx < len(sample_ids):
                point['sample_id'] = str(sample_ids[idx])
        return points

    return points


def attach_shap_summary_hover(canvas, *, plot_id: str = '', hover_context: Optional[dict] = None) -> bool:
    """Wrapper for summary beeswarm hover (older name)."""
    return attach_interpretability_plot_hover(
        canvas, plot_id=plot_id, hover_context=hover_context,
    )


def attach_interpretability_plot_hover(
    canvas,
    *,
    plot_id: str = '',
    hover_context: Optional[dict] = None,
) -> bool:
    """
    Enable mouse-over tooltips for supported interpretability plots.

    ``hover_context`` may include:
    - sample_ids: sequence aligned to plotted rows
    - feature_matrix / shap_matrix / feature_names: for beeswarm matching
    - fixed_sample_id: for single-instance plots (LIME local/table)
    """
    if canvas is None or getattr(canvas, 'figure', None) is None:
        return False
    pid = (plot_id or '').strip().lower()
    fig = canvas.figure
    ctx = hover_context or {}
    sample_ids = ctx.get('sample_ids')
    feature_matrix = ctx.get('feature_matrix')
    shap_matrix = ctx.get('shap_matrix')
    feature_names = ctx.get('feature_names')
    fixed_sample_id = ctx.get('fixed_sample_id')

    # Beeswarm-style: summary + violin
    if (
        ('summary' in pid and 'waterfall' not in pid)
        or pid.endswith('violin')
        or pid == 'shap_violin'
        or pid == 'kernel_shap_violin'
    ):
        ax = _primary_shap_axis(fig)
        points = collect_shap_summary_hover_points(ax)
        points = enrich_hover_points_with_sample_ids(
            points,
            sample_ids=sample_ids,
            feature_matrix=feature_matrix,
            shap_matrix=shap_matrix,
            feature_names=feature_names,
            fixed_sample_id=fixed_sample_id,
            mode='beeswarm',
        )
        ok = _bind_point_hover(canvas, ax, points, text_fn=_beeswarm_tooltip)
        if ok:
            fig._shap_summary_hover_enabled = True
        return ok

    # Dependence / SHAP PDP scatter
    if pid in ('shap_pdp', 'kernel_shap_pdp') or 'dependence' in pid:
        axes = [a for a in fig.get_axes() if getattr(a, 'name', '') != 'colorbar']
        tooltip_fn = (
            _survshap_dependence_tooltip
            if 'survshap_dependence' in pid
            else _scatter_tooltip
        )
        for ax in axes:
            points = collect_scatter_hover_points(ax)
            points = enrich_hover_points_with_sample_ids(
                points,
                sample_ids=sample_ids,
                feature_matrix=feature_matrix,
                feature_names=feature_names,
                fixed_sample_id=fixed_sample_id,
                mode='scatter',
            )
            if _bind_point_hover(canvas, ax, points, text_fn=tooltip_fn):
                return True
        return False

    # Bar importance charts
    if (
        pid in ('shap_bar', 'kernel_shap_bar', 'perm_plot', 'perm_importance', 'lime_local', 'lime_importance')
        or pid.endswith('_bar')
        or ('perm' in pid and 'plot' in pid)
    ):
        axes = [a for a in fig.get_axes() if getattr(a, 'name', '') != 'colorbar']
        for ax in axes:
            points = collect_bar_hover_points(ax)
            # Only local LIME bars represent one sample.
            if fixed_sample_id and ('lime_local' in pid or pid == 'lime_local'):
                points = enrich_hover_points_with_sample_ids(
                    points, fixed_sample_id=fixed_sample_id, mode='beeswarm',
                )
            if _bind_point_hover(canvas, ax, points, text_fn=_bar_tooltip, hit_radius_px=16.0):
                return True
        return False

    # PDP / ICE curves
    if (
        pid in ('pdp_single', 'pdp_two', 'ice_plot')
        or pid.startswith('pdp_')
        or pid.startswith('ice_')
    ):
        axes = [a for a in fig.get_axes() if getattr(a, 'name', '') != 'colorbar']
        for ax in axes:
            points = collect_scatter_hover_points(ax)
            if points:
                points = enrich_hover_points_with_sample_ids(
                    points,
                    sample_ids=sample_ids,
                    feature_matrix=feature_matrix,
                    feature_names=feature_names,
                    fixed_sample_id=fixed_sample_id,
                    mode='scatter',
                )
                if _bind_point_hover(canvas, ax, points, text_fn=_scatter_tooltip):
                    return True
            points = collect_line_hover_points(ax)
            points = enrich_hover_points_with_sample_ids(
                points,
                sample_ids=sample_ids,
                fixed_sample_id=fixed_sample_id,
                mode='line',
            )
            if _bind_point_hover(canvas, ax, points, text_fn=_line_tooltip, hit_radius_px=14.0):
                return True
        return False

    return False


def _is_impact_axis_label_text(text: str) -> bool:
    low = (text or '').strip().lower()
    return 'shap value' in low and 'impact' in low


def _clear_duplicate_shap_xlabels(
    fig,
    primary_ax,
    impact_label: str,
    *,
    axis_font_size: int = AXIS_LABEL_FONT_SIZE,
    labelpad: int = 6,
) -> None:
    if getattr(fig, 'supxlabel', None) is not None:
        try:
            fig.supxlabel.set_visible(False)
        except Exception:
            pass

    for ax in fig.get_axes():
        if ax is not primary_ax:
            ax.set_xlabel('')

    for text in list(getattr(fig, 'texts', [])):
        if _is_impact_axis_label_text(text.get_text()):
            text.set_visible(False)

    for ax in fig.get_axes():
        for text in list(ax.texts):
            if _is_impact_axis_label_text(text.get_text()):
                text.set_visible(False)

    if primary_ax is not None:
        primary_ax.set_xlabel(
            impact_label,
            fontsize=axis_font_size,
            color='#333333',
            labelpad=labelpad,
        )


def _is_waterfall_base_value_text(text: str) -> bool:
    t = (text or '').strip()
    low = t.lower()
    return 'e[f' in low or 'base value' in low


def _polish_waterfall_layout(
    fig,
    primary_ax,
    *,
    fonts: dict,
    feature_names: Optional[Sequence[str]] = None,
    max_features: int = 20,
    tick_color: Optional[str] = None,
) -> None:
    """Center waterfall content and keep E[f(X)] / f(x) annotations visible."""
    if primary_ax is None or fig is None:
        return

    tick_names = _ytick_feature_names(primary_ax)
    names = list(tick_names) if tick_names else list(feature_names or [])
    n_y = len(tick_names) if tick_names else 0

    width, height = _waterfall_plot_figsize(
        names,
        max_features=max_features,
        n_yticks=n_y,
        tick_labels=tick_names or names,
    )
    fig.set_size_inches(width, height)
    fig.set_dpi(DISPLAY_PLOT_DPI)

    try:
        fig.tight_layout(pad=1.1, rect=[0.0, 0.10, 1.0, 0.92])
    except Exception:
        pass

    pos = primary_ax.get_position()
    longest = _longest_label_chars(tick_names or names)
    label_gutter_in = max(2.0, min(6.0, 0.11 * longest + 1.2))
    target_left = min(0.38, max(0.10, label_gutter_in / max(width, 1.0)))
    plot_width = min(0.90, pos.x1) - target_left
    if plot_width > 0.25 and abs(pos.x0 - target_left) > 0.03:
        new_pos = [target_left, pos.y0, plot_width, pos.height]
        for ax in fig.get_axes():
            if getattr(ax, 'name', '') == 'colorbar':
                continue
            ax.set_position(new_pos)

    if names:
        _apply_feature_tick_font(
            primary_ax, names, font_size=fonts['feature'], tick_color=tick_color,
        )
    primary_ax.tick_params(axis='y', pad=4)
    for lbl in primary_ax.get_yticklabels():
        lbl.set_horizontalalignment('right')

    primary_ax.set_xlabel(
        primary_ax.get_xlabel() or '',
        fontsize=fonts['axis'],
        color='#333333',
        labelpad=14,
    )
    primary_ax.tick_params(axis='x', labelsize=fonts['tick'], colors='#333333', pad=4)

    for text in list(getattr(fig, 'texts', [])):
        txt = (text.get_text() or '').strip()
        if _is_waterfall_base_value_text(txt):
            pos = text.get_position()
            if len(pos) >= 2:
                text.set_position((pos[0], pos[1] - 0.028))
            text.set_fontsize(fonts['annotation'])

    for ax in fig.get_axes():
        for text in list(ax.texts):
            txt = (text.get_text() or '').strip()
            if _is_waterfall_base_value_text(txt):
                text.set_fontsize(fonts['annotation'])
                pos = text.get_position()
                if len(pos) >= 2:
                    text.set_position((pos[0], pos[1] - 0.04))


def _apply_shap_heatmap_colors(fig, positive_color: str, negative_color: str) -> None:
    cmap = shap_beeswarm_colormap(negative_color, positive_color)
    for ax in fig.get_axes():
        if getattr(ax, 'name', '') == 'colorbar':
            for child in ax.get_children():
                if hasattr(child, 'set_cmap'):
                    child.set_cmap(cmap)
            continue
        for child in ax.get_children():
            if hasattr(child, 'set_cmap') and hasattr(child, 'get_array'):
                try:
                    arr = child.get_array()
                    if arr is not None:
                        child.set_cmap(cmap)
                except Exception:
                    pass


def _apply_decision_line_colors(fig, positive_color: str, negative_color: str) -> None:
    palette = [positive_color, negative_color]
    for ax in fig.get_axes():
        for i, line in enumerate(ax.get_lines()):
            line.set_color(palette[i % len(palette)])


def _apply_figure_font_polish(fig, fonts: dict) -> None:
    for ax in fig.get_axes():
        if getattr(ax, 'name', '') == 'colorbar':
            ax.tick_params(labelsize=fonts['tick'])
            continue
        title = ax.get_title()
        if title:
            ax.set_title(title, fontsize=fonts['title'])
        if ax.get_xlabel():
            ax.set_xlabel(ax.get_xlabel(), fontsize=fonts['axis'])
        if ax.get_ylabel():
            ax.set_ylabel(ax.get_ylabel(), fontsize=fonts['axis'])
        ax.tick_params(axis='both', labelsize=fonts['tick'])
        for lbl in ax.get_yticklabels():
            lbl.set_fontsize(fonts['feature'])
        for text in ax.texts:
            text.set_fontsize(fonts['annotation'])
    for text in fig.texts:
        text.set_fontsize(fonts['annotation'])


def _recolor_signed_patches(ax, positive_color: str, negative_color: str, *, uniform: bool = False) -> None:
    for patch in ax.patches:
        if uniform:
            patch.set_facecolor(positive_color)
            continue
        sign = _shap_patch_is_positive(patch)
        if sign is True:
            patch.set_facecolor(positive_color)
        elif sign is False:
            patch.set_facecolor(negative_color)


def _line_is_average_overlay(line) -> bool:
    """True for the PDP overlay drawn with ``kind='both'`` (dashed / 'average')."""
    label = str(getattr(line, 'get_label', lambda: '')() or '').strip().lower()
    if label == 'average':
        return True
    ls = line.get_linestyle() if hasattr(line, 'get_linestyle') else None
    if ls in ('--', 'dashed'):
        return True
    return False


def _axis_has_labeled_multi_series(ax) -> bool:
    """True when the axes have 2 or more labeled line series (legend-driven multi-feature plots)."""
    labeled = 0
    for line in ax.get_lines():
        label = str(line.get_label() or '')
        if label and not label.startswith('_'):
            labeled += 1
            if labeled >= 2:
                return True
    return False


def ice_partial_dependence_kwargs(
    *,
    ice_color: Optional[str] = None,
    average_color: Optional[str] = None,
) -> dict:
    """sklearn ``PartialDependenceDisplay.from_estimator`` kwargs for ICE plots.

    Matches the scikit-learn ICE example: all individual curves share one colour;
    the average (PDP) is a dashed overlay. See
    https://scikit-learn.org/stable/modules/partial_dependence.html#individual-conditional-expectation-ice-plot
    """
    return {
        'kind': 'both',
        'ice_lines_kw': {
            'color': ice_color or 'tab:blue',
            'alpha': 0.3,
            'linewidth': 0.5,
        },
        'pd_line_kw': {
            'color': average_color or 'tab:orange',
            'linestyle': '--',
            'linewidth': 1.5,
        },
    }


def style_ice_plot_lines(ax, *, ice_color: str, average_color: str) -> None:
    """Keep ICE curves one colour; keep the average overlay dashed and distinct."""
    if ax is None:
        return
    lines = list(ax.get_lines())
    if not lines:
        return
    average_idxs = {i for i, line in enumerate(lines) if _line_is_average_overlay(line)}
    if not average_idxs and len(lines) > 1:
        average_idxs = {len(lines) - 1}
    for i, line in enumerate(lines):
        if i in average_idxs:
            line.set_color(average_color)
            line.set_linestyle('--')
            try:
                if float(line.get_linewidth() or 0) < 1.5:
                    line.set_linewidth(1.5)
            except Exception:
                line.set_linewidth(1.5)
        else:
            line.set_color(ice_color)
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            if text.get_text().strip().lower() == 'average':
                text.set_text('Average')


def _is_pdp_ice_plot_id(plot_id: Optional[str]) -> bool:
    pid = (plot_id or '').lower()
    return (
        pid in ('pdp_single', 'pdp_two', 'pdp_grid', 'ice_plot')
        or pid.startswith('pdp_')
        or pid.startswith('ice_')
    )


def style_sklearn_pdp_axis(ax, *, curve_color: str, rug_color: str) -> None:
    """Recolor sklearn ``PartialDependenceDisplay`` 1D PDP curves and rug marks.

    sklearn labels PDP lines as ``_child0`` (matplotlib "no legend" convention), so
    the generic line recolor loop skips them unless handled here.
    """
    if ax is None:
        return
    lines = list(ax.get_lines())
    if lines:
        for line in lines:
            if _line_is_average_overlay(line):
                line.set_color(curve_color)
            else:
                line.set_color(curve_color)
    for coll in ax.collections:
        if type(coll).__name__ == 'LineCollection':
            for setter_name in ('set_color', 'set_edgecolor'):
                setter = getattr(coll, setter_name, None)
                if setter is None:
                    continue
                try:
                    setter(rug_color)
                    break
                except Exception:
                    continue


def _style_generic_interpretability_figure(
    fig,
    plot_id: str,
    fonts: dict,
    positive_color: str,
    negative_color: str,
    *,
    gui_mode=None,
    interpret=None,
) -> None:
    """Apply font and color styling to LIME, permutation, PDP, survival, etc."""
    if fig is None:
        return

    cmap = shap_beeswarm_colormap(negative_color, positive_color)
    pid = (plot_id or '').lower()
    signed_bars = pid.startswith('lime') or 'local' in pid
    is_pdp_ice = _is_pdp_ice_plot_id(pid)
    is_ice = pid.startswith('ice')
    fig_color, ax_color, tick_color, label_color, title_color, spine_color, theme = (
        _interpret_axis_colors(gui_mode=gui_mode, interpret=interpret)
    )

    for ax in fig.get_axes():
        ax.set_facecolor(ax_color)
        title = ax.get_title()
        if title:
            ax.set_title(title, fontsize=fonts['title'], color=title_color)
        if ax.get_xlabel():
            ax.set_xlabel(ax.get_xlabel(), fontsize=fonts['axis'], color=label_color)
        if ax.get_ylabel():
            ax.set_ylabel(ax.get_ylabel(), fontsize=fonts['axis'], color=label_color)
        ax.tick_params(axis='both', labelsize=fonts['tick'], colors=tick_color)
        for lbl in ax.get_yticklabels():
            lbl.set_fontsize(fonts['feature'])
            if theme:
                lbl.set_color(tick_color)
        for lbl in ax.get_xticklabels():
            lbl.set_fontsize(fonts['tick'])
            if theme:
                lbl.set_color(tick_color)
        if theme:
            for spine in ax.spines.values():
                spine.set_color(spine_color)

        _recolor_signed_patches(ax, positive_color, negative_color, uniform=not signed_bars)

        # Skip colorbar axes so their gradient is not recolored. ax.name is
        # 'rectilinear' for them, so check the colorbar backreference instead.
        if not hasattr(ax, '_colorbar'):
            for coll in ax.collections:
                if hasattr(coll, 'set_cmap'):
                    coll.set_cmap(cmap)
                elif hasattr(coll, 'set_facecolor') and not signed_bars:
                    try:
                        coll.set_facecolor(positive_color)
                    except Exception:
                        pass

        if is_pdp_ice and is_ice:
            style_ice_plot_lines(ax, ice_color=negative_color, average_color=positive_color)
        elif is_pdp_ice:
            style_sklearn_pdp_axis(
                ax, curve_color=positive_color, rug_color=negative_color,
            )
        elif _axis_has_labeled_multi_series(ax):
            # Keep explicit per-series colors (e.g. SurvSHAP(t) lines) in sync with
            # the legend. Alternating preset recolor would desync legend patches.
            pass
        else:
            color_i = 0
            for line in ax.get_lines():
                label = str(line.get_label() or '')
                if label.startswith('_'):
                    continue
                line.set_color(positive_color if color_i % 2 == 0 else negative_color)
                color_i += 1

        for text in ax.texts:
            text.set_fontsize(fonts['annotation'])
            if theme:
                text.set_color(label_color)

    for text in fig.texts:
        text.set_fontsize(fonts['annotation'])
        if theme:
            text.set_color(label_color)

    if theme:
        fig.patch.set_facecolor(fig_color)

    # Only for plots whose y-axis is feature names (LIME/permutation importance
    # bars, etc.). A numeric y-axis (line/scatter charts) would otherwise be
    # misread as feature-name labels and get its width recomputed from them.
    has_numeric_y_axis = 'lines' in pid or 'dependence' in pid
    tick_names: List[str] = []
    if not has_numeric_y_axis:
        for ax in fig.get_axes():
            tick_names.extend(_ytick_feature_names(ax))
    if tick_names:
        width = _figure_width_for_feature_names(tick_names, plot_kind='bar')
        fig.set_size_inches(width, fig.get_figheight())
        for ax in fig.get_axes():
            longest = _longest_label_chars(tick_names)
            left = min(0.78, max(0.34, 0.22 + longest * 0.0050))
            fig.subplots_adjust(left=left, right=0.90, top=0.92, bottom=0.12)
            ax.tick_params(axis='y', pad=6)
            for lbl in ax.get_yticklabels():
                lbl.set_horizontalalignment('right')
            break

    fig._interpret_plot_kind = getattr(fig, '_interpret_plot_kind', None) or 'generic'


def apply_interpretability_figure_style(
    fig,
    plot_id: str,
    method: str,
    style_state: Optional[dict] = None,
    *,
    gui_mode=None,
    interpret=None,
) -> None:
    """Post-process any interpretability figure with popup Color / Font size settings."""
    if fig is None:
        return

    kwargs = interpret_style_kwargs(style_state)
    fonts = interpret_font_sizes(kwargs.get('font_size'))
    positive_color, negative_color = interpret_colors_from_preset(kwargs.get('bar_color_preset'))
    plot_kind = getattr(fig, '_interpret_plot_kind', None)

    if plot_kind == 'force':
        _style_shap_force_figure(
            fig,
            fonts=fonts,
            positive_color=positive_color,
            negative_color=negative_color,
            text_rotation=kwargs.get('text_rotation'),
            gui_mode=gui_mode,
            interpret=interpret,
        )
    elif plot_kind == 'heatmap':
        _apply_shap_heatmap_colors(fig, positive_color, negative_color)
        _apply_figure_font_polish(fig, fonts)
    elif plot_kind == 'decision':
        _apply_decision_line_colors(fig, positive_color, negative_color)
        _apply_figure_font_polish(fig, fonts)
    elif plot_kind in ('summary', 'violin', 'beeswarm', 'bar', 'waterfall', 'scatter', 'dependence'):
        _apply_shap_bar_colors(
            fig, _primary_shap_axis(fig), positive_color, negative_color, plot_kind,
        )
    else:
        _style_generic_interpretability_figure(
            fig, plot_id, fonts, positive_color, negative_color,
            gui_mode=gui_mode, interpret=interpret,
        )

    finalize_interpretability_figure_background(fig, gui_mode=gui_mode, interpret=interpret)


def _artist_color_array_size(artist) -> int:
    if artist is None or not hasattr(artist, 'get_array'):
        return 0
    try:
        arr = artist.get_array()
    except Exception:
        return 0
    if arr is None:
        return 0
    try:
        return int(np.asarray(arr).size)
    except Exception:
        try:
            return len(arr)
        except Exception:
            return 0


def _facecolor_is_neutral_grey(artist) -> bool:
    """True for SHAP's grey NaN / missing-value markers."""
    getter = getattr(artist, 'get_facecolors', None) or getattr(artist, 'get_facecolor', None)
    if getter is None:
        return False
    try:
        fc = np.asarray(getter())
        if fc.size < 3:
            return False
        rgb = fc.reshape(-1, fc.shape[-1])[0, :3]
        return bool(np.allclose(rgb, to_rgb('#777777'), atol=0.08))
    except Exception:
        return False


def _apply_preset_colormap(fig, cmap, *, solid_color: Optional[str] = None) -> None:
    """Apply a Color-dropdown colormap to scatter dots, heat images, and colorbars."""
    if fig is None:
        return
    for ax in fig.get_axes():
        artists = list(getattr(ax, 'collections', [])) + list(getattr(ax, 'images', []))
        seen = {id(artist) for artist in artists}
        for child in ax.get_children():
            if id(child) not in seen and hasattr(child, 'set_cmap'):
                artists.append(child)
                seen.add(id(child))
        for artist in artists:
            if _artist_color_array_size(artist) > 0 and hasattr(artist, 'set_cmap'):
                try:
                    artist.set_cmap(cmap)
                except Exception:
                    pass
                continue
            if (
                solid_color
                and hasattr(artist, 'set_facecolor')
                and not _facecolor_is_neutral_grey(artist)
            ):
                try:
                    artist.set_facecolor(solid_color)
                except Exception:
                    pass


def _shap_default_feature_value_cmap():
    """Colormap SHAP violin ``fill_between`` patches are baked with."""
    try:
        from shap.plots.colors import red_blue_no_bounds

        return red_blue_no_bounds
    except Exception:
        return shap_beeswarm_colormap(COLOR_LOW_FEATURE, COLOR_HIGH_FEATURE)


def _recolor_violin_fill_patches(fig, cmap) -> None:
    """Remap SHAP violin fill_between faces (baked RGB, not a live colormap)."""
    if fig is None:
        return
    source = _shap_default_feature_value_cmap()
    ts = np.linspace(0.0, 1.0, 256)
    lut = np.array([np.asarray(source(t)[:3], dtype=float) for t in ts])
    for ax in fig.get_axes():
        if getattr(ax, 'name', '') == 'colorbar':
            continue
        for coll in getattr(ax, 'collections', []):
            if _artist_color_array_size(coll) > 0:
                continue
            if _facecolor_is_neutral_grey(coll):
                continue
            getter = getattr(coll, 'get_facecolors', None) or getattr(coll, 'get_facecolor', None)
            if getter is None:
                continue
            try:
                fc = np.asarray(getter(), dtype=float)
            except Exception:
                continue
            if fc.size < 3:
                continue
            t = getattr(coll, '_interpret_cmap_t', None)
            if t is None:
                rgb = fc.reshape(-1, fc.shape[-1])[0, :3]
                dists = np.linalg.norm(lut - rgb, axis=1)
                t = float(ts[int(np.argmin(dists))])
                try:
                    coll._interpret_cmap_t = t
                except Exception:
                    pass
            try:
                coll.set_facecolor(cmap(t))
            except Exception:
                pass


def _apply_shap_bar_colors(fig, primary_ax, positive_color: str, negative_color: str, plot_kind: str) -> None:
    """Recolor SHAP waterfall / bar patches and beeswarm / dependence scatter."""
    if fig is None:
        return

    cmap = shap_beeswarm_colormap(negative_color, positive_color)
    # Dependence uses the interaction-feature colormap (blue to pink), not solid bar colors.
    solid_dots = plot_kind in ('scatter', 'bar')
    _apply_preset_colormap(fig, cmap, solid_color=positive_color if solid_dots else None)
    if plot_kind == 'violin':
        _recolor_violin_fill_patches(fig, cmap)

    axes = [primary_ax] if primary_ax is not None else []
    axes.extend(
        ax for ax in fig.get_axes()
        if ax is not primary_ax and getattr(ax, 'name', '') != 'colorbar'
    )

    for ax in axes:
        if ax is None:
            continue
        for patch in ax.patches:
            if plot_kind in ('waterfall', 'bar'):
                # Skip the invisible hitbox patch under each arrow (alpha=0;
                # set_facecolor would reset it to opaque).
                try:
                    if patch.get_facecolor()[3] == 0:
                        continue
                except (TypeError, IndexError):
                    pass
                sign = _shap_patch_is_positive(patch)
                color = positive_color if sign is True else negative_color if sign is False else None
                if color is not None:
                    patch.set_facecolor(color)
                    patch.set_edgecolor(color)  # SHAP sets edge == face natively

        if plot_kind == 'waterfall':
            # Small bars' value labels are drawn outside the arrow, colored to
            # match. In-bar labels stay white for contrast.
            for text in ax.texts:
                # In-bar labels are flagged while still white: the theme later darkens
                # them, and a restyle must not then paint them in the bar color.
                if getattr(text, '_quadml_in_bar_label', False):
                    continue
                try:
                    r, g, b = to_rgb(text.get_color())[:3]
                except (ValueError, TypeError):
                    continue
                if min(r, g, b) > 0.9:
                    text._quadml_in_bar_label = True
                    continue  # white (or near-white) in-bar label
                raw = (text.get_text() or '').strip()
                if raw.startswith('+'):
                    text.set_color(positive_color)
                elif raw.startswith('-') or raw.startswith('−'):
                    text.set_color(negative_color)


def _apply_feature_tick_font(
    ax,
    display_feature_names: Optional[Sequence[str]] = None,
    *,
    font_size: int = FEATURE_NAME_FONT_SIZE,
    tick_color: Optional[str] = None,
) -> None:
    ylabels = ax.get_yticklabels()
    if not ylabels:
        return
    tick_kwargs = {'length': 0, 'pad': 4, 'labelsize': font_size}
    if tick_color:
        tick_kwargs['colors'] = tick_color
    if display_feature_names is not None and len(display_feature_names) == len(ylabels):
        ax.set_yticklabels(list(display_feature_names), fontsize=font_size)
    else:
        for lbl in ylabels:
            lbl.set_fontsize(font_size)
    ax.tick_params(axis='y', **tick_kwargs)


def _polish_shap_axes(
    fig,
    *,
    plot_kind: str,
    display_feature_names: Optional[Sequence[str]] = None,
    fonts: Optional[dict] = None,
    gui_mode=None,
    interpret=None,
) -> None:
    fonts = fonts or interpret_font_sizes()
    primary_ax = _primary_shap_axis(fig)
    fig_color, ax_color, tick_color, label_color, _title_color, spine_color, theme = (
        _interpret_axis_colors(gui_mode=gui_mode, interpret=interpret)
    )
    zero_line = theme['grid'] if theme else COLOR_ZERO_LINE
    cb_tick = tick_color if theme else '#555555'

    for ax in fig.get_axes():
        cb_name = getattr(ax, 'name', '')
        if cb_name == 'colorbar':
            ax.set_facecolor(ax_color)
            if getattr(ax, 'patch', None) is not None:
                ax.patch.set_facecolor(ax_color)
            ax.tick_params(labelsize=9, length=0, colors=cb_tick)
            for lbl in ax.get_yticklabels() + ax.get_xticklabels():
                lbl.set_fontsize(9)
                lbl.set_color(cb_tick)
            continue

        ax.set_facecolor(ax_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(spine_color)
        ax.spines['bottom'].set_color(spine_color)
        ax.tick_params(axis='x', labelsize=fonts['tick'], colors=tick_color)
        ax.tick_params(axis='y', labelsize=fonts['tick'], colors=tick_color)
        if theme:
            if ax.get_xlabel():
                ax.set_xlabel(ax.get_xlabel(), color=label_color, fontsize=fonts['axis'])
            if ax.get_ylabel():
                ax.set_ylabel(ax.get_ylabel(), color=label_color, fontsize=fonts['axis'])
            title = ax.get_title()
            if title:
                ax.set_title(title, color=_title_color, fontsize=fonts['title'])

        if plot_kind in ('summary', 'violin', 'beeswarm'):
            ax.grid(False)
            if ax is primary_ax:
                ax.axvline(0.0, color=zero_line, linewidth=0.9, zorder=0, alpha=0.9)
        elif plot_kind == 'bar':
            ax.axvline(0.0, color=zero_line, linewidth=0.9, zorder=0, alpha=0.9)
        elif plot_kind == 'heatmap':
            ax.grid(False)
        elif plot_kind == 'decision':
            ax.grid(False)

    if (
        primary_ax is not None
        and display_feature_names
        and plot_kind in _SHAP_YLABEL_PLOT_KINDS
    ):
        # Restyle only (keep shap's own labels) for dynamically-ordered plot kinds.
        names_for_relabel = (
            None if plot_kind in _SHAP_DYNAMIC_ROW_ORDER_PLOT_KINDS else display_feature_names
        )
        _apply_feature_tick_font(
            primary_ax, names_for_relabel,
            font_size=fonts['feature'], tick_color=tick_color,
        )


def style_shap_figure(
    fig,
    interpret,
    *,
    plot_kind: str = 'summary',
    display_feature_names: Optional[Sequence[str]] = None,
    xlabel_override: Optional[str] = None,
    narrow_bars: bool = False,
    font_size: Optional[int] = None,
    bar_color_preset: Optional[str] = None,
    text_rotation: Optional[int] = None,
) -> None:
    """
    Light post-processing that keeps SHAP's native layout.

    Avoids resizing bars, forced margins, or tiny fonts that distort beeswarm,
    heatmap, and waterfall plots.
    """
    del narrow_bars  # unused; native SHAP bar widths are kept

    if fig is None:
        return

    fonts = interpret_font_sizes(font_size)
    positive_color, negative_color = interpret_bar_colors_from_preset(bar_color_preset)
    gui_mode = getattr(interpret, 'gui_mode', None)
    fig_color, ax_color, tick_color, _label_color, _title_color, _spine_color, _theme = (
        _interpret_axis_colors(gui_mode=gui_mode, interpret=interpret)
    )

    fig.patch.set_facecolor(fig_color)
    impact_label = xlabel_override or shap_impact_axis_label(interpret)
    primary_ax = _primary_shap_axis(fig)

    if plot_kind == 'force':
        _style_shap_force_figure(
            fig,
            fonts=fonts,
            positive_color=positive_color,
            negative_color=negative_color,
            text_rotation=text_rotation,
            gui_mode=gui_mode,
            interpret=interpret,
        )
        finalize_interpretability_figure_background(fig, gui_mode=gui_mode, interpret=interpret)
        return

    _polish_shap_axes(
        fig,
        plot_kind=plot_kind,
        display_feature_names=display_feature_names,
        fonts=fonts,
        gui_mode=gui_mode,
        interpret=interpret,
    )

    xlabel_pad = 14 if plot_kind == 'waterfall' else 6
    if plot_kind in ('summary', 'violin', 'beeswarm', 'bar', 'scatter', 'waterfall'):
        _clear_duplicate_shap_xlabels(
            fig,
            primary_ax,
            impact_label,
            axis_font_size=fonts['axis'],
            labelpad=xlabel_pad,
        )

    if plot_kind in ('waterfall', 'bar', 'summary', 'violin', 'beeswarm', 'dependence', 'scatter'):
        _apply_shap_bar_colors(fig, primary_ax, positive_color, negative_color, plot_kind)
    elif plot_kind == 'heatmap':
        _apply_shap_heatmap_colors(fig, positive_color, negative_color)
    elif plot_kind == 'decision':
        _apply_decision_line_colors(fig, positive_color, negative_color)

    tick_names = _ytick_feature_names(primary_ax)
    layout_names = tick_names or list(display_feature_names or [])
    if plot_kind == 'decision':
        _polish_decision_layout(
            fig,
            feature_names=layout_names,
            fonts=fonts,
            max_features=int(getattr(interpret, 'max_features', 20) or 20),
            tick_color=tick_color,
        )
    elif plot_kind != 'waterfall':
        _resize_figure_for_display(
            fig,
            plot_kind,
            max_features=int(getattr(interpret, 'max_features', 20) or 20),
            feature_names=layout_names,
        )

    if primary_ax is not None and layout_names and plot_kind not in ('decision', 'waterfall'):
        if len(layout_names) == len(primary_ax.get_yticklabels()):
            _apply_feature_tick_font(
                primary_ax, layout_names, font_size=fonts['feature'], tick_color=tick_color,
            )
            primary_ax.tick_params(axis='y', pad=6)
            for lbl in primary_ax.get_yticklabels():
                lbl.set_horizontalalignment('right')

    try:
        if plot_kind in ('summary', 'bar', 'violin'):
            left, right, top, bottom = _subplot_margins_for_feature_names(layout_names, plot_kind)
            fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
            if primary_ax is not None and plot_kind in _SHAP_YLABEL_PLOT_KINDS:
                _apply_feature_tick_font(
                    primary_ax, layout_names,
                    font_size=fonts['feature'], tick_color=tick_color,
                )
                primary_ax.tick_params(axis='y', pad=6)
                for lbl in primary_ax.get_yticklabels():
                    lbl.set_horizontalalignment('right')
        elif plot_kind == 'heatmap':
            fig.tight_layout(pad=0.8, h_pad=0.6, w_pad=0.4)
    except Exception:
        pass

    if plot_kind == 'waterfall':
        _polish_waterfall_layout(
            fig,
            primary_ax,
            fonts=fonts,
            feature_names=layout_names,
            max_features=int(getattr(interpret, 'max_features', 20) or 20),
            tick_color=tick_color,
        )

    finalize_interpretability_figure_background(fig, gui_mode=gui_mode, interpret=interpret)
    fig._interpret_plot_kind = plot_kind


def embed_figure_image_preserving_aspect(
    shap_fig,
    target_fig,
    title: str,
    *,
    dpi: Optional[int] = None,
) -> None:
    """
    Register a styled SHAP figure for Qt display and 300 DPI export.

    No matplotlib suptitle is added; the popup window title identifies the plot,
    as in native SHAP figures.
    """
    del dpi

    display_title = title.split('\n', 1)[0].strip() if '\n' in title else title
    if ' · ' in display_title and display_title.lower().startswith('model:'):
        display_title = 'SHAP Plot'

    for text in list(shap_fig.texts):
        txt = (text.get_text() or '').strip()
        if txt.startswith('Model:') or 'Target: risk score' in txt:
            text.set_visible(False)

    target_fig._export_source_fig = shap_fig
    target_fig._export_title = display_title


def resolve_interpretability_display_figure(placeholder_fig):
    import matplotlib.pyplot as plt

    source = getattr(placeholder_fig, '_export_source_fig', None)
    if source is None:
        finalize_interpretability_figure_background(
            placeholder_fig,
            gui_mode=getattr(placeholder_fig, '_interpret_gui_mode', None),
        )
        return placeholder_fig

    export_title = getattr(placeholder_fig, '_export_title', None)
    source._export_source_fig = source
    if export_title:
        source._export_title = export_title
    finalize_interpretability_figure_background(
        source,
        gui_mode=getattr(source, '_interpret_gui_mode', None),
    )
    plt.close(placeholder_fig)
    return source


def close_stale_matplotlib_figures() -> None:
    plt.close('all')


def close_export_source_figure(fig) -> None:
    if fig is None:
        return
    source = getattr(fig, '_export_source_fig', None)
    if source is not None:
        plt.close(source)
    try:
        plt.close(fig)
    except Exception:
        pass
    fig._export_source_fig = None
    fig._export_title = None


def cleanup_interpretability_popup(popup) -> None:
    plot_widget = getattr(popup, 'plot_widget', None)
    if plot_widget is not None and getattr(plot_widget, 'canvas', None) is not None:
        close_export_source_figure(plot_widget.canvas.figure)
        plot_widget.canvas = None
    close_stale_matplotlib_figures()


def save_interpretability_figure(canvas_fig, file_path: str) -> None:
    source = getattr(canvas_fig, '_export_source_fig', None)
    fig_to_save = source if source is not None else canvas_fig
    export_title = getattr(canvas_fig, '_export_title', None)

    suptitle_artist = None
    existing_title = (fig_to_save.get_suptitle() or '').strip()
    if source is not None and export_title and not existing_title:
        suptitle_artist = fig_to_save.suptitle(
            export_title,
            fontsize=TITLE_FONT_SIZE,
            fontweight='bold',
            color=COLOR_TITLE,
            y=0.98,
        )

    file_ext = file_path.rsplit('.', 1)[-1].lower()
    save_kw = dict(bbox_inches='tight', facecolor=PLOT_BACKGROUND_WHITE, edgecolor='none')
    if file_ext == 'png':
        save_kw.update(dpi=INTERPRETABILITY_EXPORT_DPI, format='png')
    elif file_ext == 'pdf':
        save_kw['format'] = 'pdf'
    elif file_ext == 'svg':
        save_kw['format'] = 'svg'
    else:
        save_kw['dpi'] = INTERPRETABILITY_EXPORT_DPI

    # shap rasterizes dots past 500 points; force true vector for pdf/svg exports.
    rasterized_artists = []
    if file_ext in ('pdf', 'svg'):
        for artist in fig_to_save.findobj(lambda a: getattr(a, 'get_rasterized', None) and a.get_rasterized()):
            rasterized_artists.append(artist)
            artist.set_rasterized(False)

    try:
        fig_to_save.savefig(file_path, **save_kw)
    finally:
        for artist in rasterized_artists:
            artist.set_rasterized(True)
        if suptitle_artist is not None:
            suptitle_artist.remove()
