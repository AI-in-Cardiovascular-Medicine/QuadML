# -*- coding: utf-8 -*-
"""
Survival-specific plots: Kaplan-Meier curves and C-index comparisons.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.results.bootstrap_ci import (  # noqa: E402
    BOOTSTRAP_CI_ERROR_KW,
    BOOTSTRAP_CI_LEGEND_LABEL,
    asymmetric_ci_errors,
    bootstrap_ci_bounds_from_row as _shared_bootstrap_ci_bounds_from_row,
    bootstrap_ci_bounds_or_none as _shared_bootstrap_ci_bounds_or_none,
    bootstrap_ci_legend_handle,
    ci_error_matrix,
    series_has_bootstrap_ci,
)
from survival_config import (  # noqa: E402
    SURVIVAL_AFT_QUANTILE_XLABEL,
    SURVIVAL_DURATION_XLABEL,
    SURVIVAL_EVAL_HORIZON_XLABEL,
    SURVIVAL_FOLLOWUP_TIME_XLABEL,
)

logger = logging.getLogger(__name__)

_PLOT_SAVE_KW = dict(bbox_inches='tight', facecolor='#FFFFFF', edgecolor='none')


def _save_figure_white(fig, filepath: str, dpi: int = 300) -> None:
    fig.patch.set_facecolor('#FFFFFF')
    for ax in fig.get_axes():
        ax.set_facecolor('#FFFFFF')
    fig.savefig(filepath, dpi=dpi, **_PLOT_SAVE_KW)


def _mpl_theme_tokens():
    try:
        from shared.gui.gui_theme import matplotlib_theme_tokens
        return matplotlib_theme_tokens()
    except Exception:
        return None


def _ref_line_color(t=None) -> str:
    """Ideal / y=x / study-end reference lines: readable on light and dark axes."""
    t = t or _mpl_theme_tokens()
    if not t:
        return '#636e72'
    return t['tick'] if str(t.get('figure', '')).lower() != '#ffffff' else '#636e72'


def _annotation_color(t=None) -> str:
    t = t or _mpl_theme_tokens()
    if not t:
        return '#2d3436'
    return t['annotation']


def _muted_text_color(t=None) -> str:
    t = t or _mpl_theme_tokens()
    if not t:
        return '#555555'
    return t['text']


def _bar_edge_color(t=None) -> str:
    t = t or _mpl_theme_tokens()
    if not t:
        return 'white'
    return t['bar_edge']


def _expand_calibration_limits(ax, xs, ys) -> None:
    """Zoom calibration axes to plotted risk/incidence (keep a square [0, hi])."""
    vals = [float(v) for v in list(xs) + list(ys) if v is not None and np.isfinite(v)]
    if not vals:
        if not getattr(ax, '_calib_hi', None):
            ax.set_xlim(0.0, 1.05)
            ax.set_ylim(0.0, 1.05)
        return
    data_hi = float(np.max(vals))
    hi = min(1.05, max(0.05, data_hi * 1.08 + 0.02))
    prev = float(getattr(ax, '_calib_hi', 0.0) or 0.0)
    hi = max(hi, prev)
    ax._calib_hi = hi
    ax.set_xlim(0.0, hi)
    ax.set_ylim(0.0, hi)


def apply_survival_figure_theme(fig) -> None:
    """Apply the active GUI matplotlib theme to an on-screen survival figure."""
    if fig is None:
        return
    try:
        from shared.gui.gui_theme import apply_matplotlib_figure_theme
        apply_matplotlib_figure_theme(fig)
    except Exception:
        pass


C_INDEX_TRAIN_COLOR = '#7ec8e3'
C_INDEX_TEST_COLOR = '#c4b5fd'
C_INDEX_EXTERNAL_COLOR = '#82e0aa'
C_INDEX_SINGLE_COLOR = '#85b8f2'
C_INDEX_UNO_COLOR = '#f5b041'
CAL_METRIC_EXTERNAL_COLOR = '#82e0aa'

# (metric key in metrics dict / Final_Results, ideal reference, y-axis label, filename stem)
CALIBRATION_METRIC_PLOT_SPECS: Tuple[Tuple[str, float, str, str], ...] = (
    ('Mean Calibration', 1.0, 'Mean Calibration', 'mean_calibration'),
    ('Calibration Slope', 1.0, 'Calibration Slope', 'calibration_slope'),
    ('Integrated Calibration Index', 0.0, 'Integrated Calibration Index', 'ici'),
)


class SurvivalPlots:
    """Plotting helpers for survival pipeline outputs."""

    # Matplotlib tab10 blue / orange, widely used train vs test pairing
    DESCRIPTIVE_LINE_COLOR = '#1f77b4'
    OVERLAY_LINE_COLORS = ('#1f77b4', '#ff7f0e')
    DESCRIPTIVE_LINE_WIDTH = 2.0
    DESCRIPTIVE_CI_ALPHA = 0.35
    RISK_CI_ALPHA = 0.28
    RISK_LOW_COLOR = '#3182bd'
    RISK_HIGH_COLOR = '#e6550d'
    CALIBRATION_OVERLAY_COLORS = (
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    )
    CALIBRATION_SPLIT_COLORS = {
        'train': '#36A2EB',
        'test': '#FF6384',
        'external': '#16a085',
    }
    CENSOR_EVENT_COLOR = '#1f77b4'
    CENSOR_CENSORED_COLOR = '#2ca02c'
    CENSOR_LINE_WIDTH = 0.6
    CENSOR_MARKER_SIZE = 3.0
    CENSOR_MARKER_ALPHA = 0.65
    CENSOR_DEFAULT_VIEWPORT = 40

    def __init__(self):
        self.logger = logger

    @staticmethod
    def _ci_fill_rgba(line_color: str, alpha: float, *, lighten: float = 0.45):
        import matplotlib.colors as mcolors

        r, g, b, _ = mcolors.to_rgba(line_color)
        w = max(0.0, min(1.0, lighten))
        fill = ((1.0 - w) + w * r, (1.0 - w) + w * g, (1.0 - w) + w * b)
        return mcolors.to_rgba(fill, alpha=alpha)

    def _apply_ci_tint(
        self,
        artists,
        line_color: str,
        alpha: Optional[float] = None,
        *,
        lighten: float = 0.45,
    ) -> None:
        """Tint CI polygon(s); alpha is stored in facecolor only (avoid double fade)."""
        alpha = self.DESCRIPTIVE_CI_ALPHA if alpha is None else alpha
        rgba = self._ci_fill_rgba(line_color, alpha, lighten=lighten)
        for artist in artists:
            artist.set_facecolor(rgba)
            artist.set_edgecolor('none')
            artist.set_alpha(1.0)

    def _theme_live_figure(self, fig) -> None:
        apply_survival_figure_theme(fig)

    def _finish_descriptive_axes(self, ax) -> None:
        ax.grid(False)
        try:
            from shared.gui.gui_theme import apply_matplotlib_axes_theme
            apply_matplotlib_axes_theme(ax)
        except Exception:
            pass

    @staticmethod
    def _legend_loc_from_label(legend_position: Optional[str]) -> str:
        return {
            'Top Right': 'upper right',
            'Top Left': 'upper left',
            'Bottom Right': 'lower right',
            'Bottom Left': 'lower left',
            'Best': 'best',
        }.get((legend_position or '').strip(), 'upper right')

    @staticmethod
    def _apply_axes_font_sizes(ax, font_size: Optional[int]) -> None:
        if font_size is None:
            return
        title = ax.get_title()
        if title:
            ax.set_title(title, fontsize=font_size + 1)
        xlabel = ax.get_xlabel()
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=font_size)
        ylabel = ax.get_ylabel()
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=font_size)
        ax.tick_params(labelsize=font_size)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(font_size)

    def _add_km_at_risk_table(
        self,
        ax,
        *kmfitters,
        font_size: Optional[int] = None,
        rows_to_show: Optional[Sequence[str]] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        """Attach lifelines at-risk table below a KM axes."""
        if not kmfitters:
            return
        try:
            from lifelines.plotting import add_at_risk_counts
        except ImportError:
            return
        kwargs: Dict[str, Any] = {}
        if font_size is not None:
            kwargs['fontsize'] = max(5, int(font_size) - 1)
        if rows_to_show is not None:
            kwargs['rows_to_show'] = list(rows_to_show)
        if labels is not None:
            kwargs['labels'] = list(labels)
        try:
            add_at_risk_counts(*kmfitters, ax=ax, **kwargs)
        except TypeError:
            kwargs.pop('rows_to_show', None)
            kwargs.pop('labels', None)
            try:
                add_at_risk_counts(*kmfitters, ax=ax, **kwargs)
            except Exception as exc:
                logger.debug('Could not add KM at-risk table: %s', exc)
        except Exception as exc:
            logger.debug('Could not add KM at-risk table: %s', exc)

    @staticmethod
    def _skip_tight_layout_when_embedded(fig, *, embedded: bool = False) -> None:
        if not embedded:
            fig.tight_layout()
        apply_survival_figure_theme(fig)

    def _tint_ci_collections(self, ax, line_color: str, alpha: Optional[float] = None) -> None:
        self._apply_ci_tint(ax.collections, line_color, alpha)

    def _tint_overlay_ci_collections(self, ax) -> None:
        """Tint CI bands after overlay plots (two fitters give alternating collections)."""
        colors = self.OVERLAY_LINE_COLORS
        for idx, artist in enumerate(ax.collections):
            self._apply_ci_tint([artist], colors[idx % len(colors)])

    @staticmethod
    def _ensure_dir(path: str) -> None:
        os.makedirs(path, exist_ok=True)

    @staticmethod
    def _tagged_filename(base: str, subset: str, file_tag: Optional[str] = None) -> str:
        if file_tag:
            return f'{base}_{subset}_{file_tag}.png'
        return f'{base}_{subset}.png'

    @staticmethod
    def sanitize_plot_title(title: str) -> str:
        """Filesystem-safe stem shared with Visualization plot lookup."""
        return ''.join(c if c.isalnum() or c in ' _-' else '_' for c in str(title))[:80]

    @staticmethod
    def _saturate_hex_color(hex_color: str, factor: float) -> str:
        """Scale HSV saturation (factor 1.0 = base color)."""
        import colorsys

        from matplotlib.colors import to_hex, to_rgb

        factor = float(np.clip(factor, 0.2, 2.5))
        r, g, b = to_rgb(hex_color)
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        s = min(1.0, max(0.0, s * factor))
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return to_hex((r, g, b), keep_alpha=False)

    @staticmethod
    def _darken_hex_color(hex_color: str, factor: float = 0.62) -> str:
        from matplotlib.colors import to_hex, to_rgb

        r, g, b = to_rgb(hex_color)
        factor = float(np.clip(factor, 0.25, 1.0))
        return to_hex((r * factor, g * factor, b * factor), keep_alpha=False)

    @staticmethod
    def _plot_cache_path(output_folder: str, storage_id: str) -> str:
        return os.path.join(output_folder, f'plot_cache_{storage_id}.npz')

    @staticmethod
    def _plot_cache_field_key(subset: str, category: str, name: str) -> str:
        return f'{subset}::{category}::{name}'

    @classmethod
    def _default_palette_fields(cls) -> Dict[str, np.ndarray]:
        """Hex palettes stored once per pipeline plot cache for live restyle."""
        return {
            'palette::calibration_overlay': np.asarray(cls.CALIBRATION_OVERLAY_COLORS, dtype=object),
            'palette::risk_low': np.asarray([cls.RISK_LOW_COLOR], dtype=object),
            'palette::risk_high': np.asarray([cls.RISK_HIGH_COLOR], dtype=object),
            'palette::descriptive_line': np.asarray([cls.DESCRIPTIVE_LINE_COLOR], dtype=object),
            'palette::overlay_lines': np.asarray(cls.OVERLAY_LINE_COLORS, dtype=object),
            'palette::censor_event': np.asarray([cls.CENSOR_EVENT_COLOR], dtype=object),
            'palette::censor_censored': np.asarray([cls.CENSOR_CENSORED_COLOR], dtype=object),
            'palette::c_index_train': np.asarray([C_INDEX_TRAIN_COLOR], dtype=object),
            'palette::c_index_test': np.asarray([C_INDEX_TEST_COLOR], dtype=object),
        }

    @classmethod
    def _merge_plot_cache(
        cls,
        output_folder: str,
        storage_id: str,
        **fields: np.ndarray,
    ) -> Optional[str]:
        """Merge plot arrays and palettes into one ``plot_cache_<storage_id>.npz``."""
        if not output_folder or not storage_id or not fields:
            return None
        path = cls._plot_cache_path(output_folder, storage_id)
        merged: Dict[str, np.ndarray] = {}
        if os.path.isfile(path):
            try:
                with np.load(path, allow_pickle=True) as existing:
                    merged = {key: np.array(existing[key], copy=True) for key in existing.files}
            except Exception as exc:
                logger.debug('Could not read plot cache %s: %s', path, exc)
        for name, value in fields.items():
            merged[name] = value if isinstance(value, np.ndarray) else np.asarray(value)
        for key, value in cls._default_palette_fields().items():
            merged.setdefault(key, value)
        try:
            np.savez(path, **merged)
            for legacy in (
                f'plot_cache_risk_km_test_{storage_id}.npz',
                f'plot_cache_risk_km_train_{storage_id}.npz',
                f'plot_cache_calibration_test_{storage_id}.npz',
                f'plot_cache_censoring_timeline_test_{storage_id}.npz',
            ):
                legacy_path = os.path.join(output_folder, legacy)
                if os.path.isfile(legacy_path):
                    try:
                        os.remove(legacy_path)
                    except OSError:
                        pass
            return path
        except Exception as exc:
            logger.debug('Could not write plot cache %s: %s', path, exc)
            return None

    @classmethod
    def _read_plot_cache_fields(
        cls,
        output_folder: str,
        storage_id: str,
        subset: str,
        category: str,
        names: Sequence[str],
    ) -> Optional[Dict[str, np.ndarray]]:
        path = cls._plot_cache_path(output_folder, storage_id)
        if not os.path.isfile(path):
            return None
        try:
            with np.load(path, allow_pickle=True) as data:
                out: Dict[str, np.ndarray] = {}
                for name in names:
                    key = cls._plot_cache_field_key(subset, category, name)
                    if key not in data.files:
                        return None
                    out[name] = np.asarray(data[key])
                return out
        except Exception as exc:
            logger.debug('Could not read plot cache %s: %s', path, exc)
            return None

    @classmethod
    def _read_plot_cache_fields_available(
        cls,
        output_folder: str,
        storage_id: str,
        subset: str,
        category: str,
        names: Sequence[str],
    ) -> Optional[Dict[str, np.ndarray]]:
        """Read whichever named fields exist; None if the file or all fields are missing."""
        path = cls._plot_cache_path(output_folder, storage_id)
        if not os.path.isfile(path):
            return None
        try:
            with np.load(path, allow_pickle=True) as data:
                out: Dict[str, np.ndarray] = {}
                for name in names:
                    key = cls._plot_cache_field_key(subset, category, name)
                    if key in data.files:
                        out[name] = np.asarray(data[key])
                return out or None
        except Exception as exc:
            logger.debug('Could not read plot cache %s: %s', path, exc)
            return None

    @classmethod
    def load_plot_palette(
        cls,
        output_folder: str,
        storage_id: str,
        palette_name: str,
    ) -> Optional[np.ndarray]:
        """Load a stored hex palette (e.g. ``calibration_overlay``) from the plot cache."""
        path = cls._plot_cache_path(output_folder, storage_id)
        key = f'palette::{palette_name}'
        if not os.path.isfile(path):
            return None
        try:
            with np.load(path, allow_pickle=True) as data:
                if key not in data.files:
                    return None
                return np.asarray(data[key], dtype=object)
        except Exception as exc:
            logger.debug('Could not read palette %s from %s: %s', key, path, exc)
            return None

    @staticmethod
    def median_risk_threshold(risk_scores) -> Optional[float]:
        """Training-set median of finite predicted risk scores (low/high KM cut)."""
        if risk_scores is None:
            return None
        risk = np.asarray(risk_scores, dtype=float).ravel()
        risk = risk[np.isfinite(risk)]
        if risk.size == 0:
            return None
        return float(np.median(risk))

    @classmethod
    def persist_risk_km_cache(
        cls,
        output_folder: str,
        storage_id: str,
        duration,
        event,
        risk_scores,
        *,
        subset: str = 'test',
        risk_threshold: Optional[float] = None,
    ) -> Optional[str]:
        """Save arrays so Visualization can restyle risk-group KM live."""
        fields = {
            cls._plot_cache_field_key(subset, 'risk_km', 'duration'): np.asarray(duration, dtype=float),
            cls._plot_cache_field_key(subset, 'risk_km', 'event'): np.asarray(event, dtype=int),
            cls._plot_cache_field_key(subset, 'risk_km', 'risk'): np.asarray(risk_scores, dtype=float),
        }
        threshold = risk_threshold
        if threshold is None and str(subset).strip().lower() == 'train':
            threshold = cls.median_risk_threshold(risk_scores)
        if threshold is not None and np.isfinite(float(threshold)):
            fields[cls._plot_cache_field_key(subset, 'risk_km', 'risk_threshold')] = np.asarray(
                [float(threshold)], dtype=float,
            )
        return cls._merge_plot_cache(output_folder, storage_id, **fields)

    @staticmethod
    def persist_outcome_cache(
        output_folder: str,
        duration_train,
        event_train,
        duration_test,
        event_test,
        duration_external=None,
        event_external=None,
    ) -> Optional[str]:
        """Save train/test (and external) outcomes for descriptive KM/NA restyle."""
        if not output_folder:
            return None
        path = os.path.join(output_folder, 'survival_outcome_cache.npz')
        payload = dict(
            duration_train=np.asarray(duration_train, dtype=float),
            event_train=np.asarray(event_train, dtype=int),
        )
        if duration_test is not None and event_test is not None:
            payload['duration_test'] = np.asarray(duration_test, dtype=float)
            payload['event_test'] = np.asarray(event_test, dtype=int)
        if duration_external is not None and event_external is not None:
            d_ext = np.asarray(duration_external, dtype=float).ravel()
            e_ext = np.asarray(event_external, dtype=int).ravel()
            if d_ext.size > 0 and e_ext.size == d_ext.size:
                payload['duration_external'] = d_ext
                payload['event_external'] = e_ext
        try:
            np.savez(path, **payload)
            return path
        except Exception as exc:
            logger.debug('Could not write outcome cache %s: %s', path, exc)
            return None

    @staticmethod
    def load_outcome_cache(output_folder: str) -> Optional[Dict[str, np.ndarray]]:
        path = os.path.join(output_folder or '', 'survival_outcome_cache.npz')
        if not os.path.isfile(path):
            return None
        try:
            data = np.load(path)
            names = set(getattr(data, 'files', ()))
            out = {
                'duration_train': np.asarray(data['duration_train'], dtype=float),
                'event_train': np.asarray(data['event_train'], dtype=int),
            }
            if 'duration_test' in names and 'event_test' in names:
                out['duration_test'] = np.asarray(data['duration_test'], dtype=float)
                out['event_test'] = np.asarray(data['event_test'], dtype=int)
            else:
                out['duration_test'] = None
                out['event_test'] = None
            if 'duration_external' in names and 'event_external' in names:
                out['duration_external'] = np.asarray(data['duration_external'], dtype=float)
                out['event_external'] = np.asarray(data['event_external'], dtype=int)
            return out
        except Exception as exc:
            logger.debug('Could not read outcome cache %s: %s', path, exc)
            return None

    @classmethod
    def load_risk_km_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'test',
    ) -> Optional[Dict[str, np.ndarray]]:
        fields = cls._read_plot_cache_fields(
            output_folder, storage_id, subset, 'risk_km', ('duration', 'event', 'risk'),
        )
        if fields is not None:
            extra = cls._read_plot_cache_fields_available(
                output_folder, storage_id, subset, 'risk_km', ('risk_threshold',),
            )
            if extra:
                fields.update(extra)
            return fields
        legacy_path = os.path.join(
            output_folder, f'plot_cache_risk_km_{subset}_{storage_id}.npz',
        )
        if not os.path.isfile(legacy_path):
            return None
        try:
            data = np.load(legacy_path)
            return {
                'duration': np.asarray(data['duration'], dtype=float),
                'event': np.asarray(data['event'], dtype=int),
                'risk': np.asarray(data['risk'], dtype=float),
            }
        except Exception as exc:
            logger.debug('Could not read risk KM cache %s: %s', legacy_path, exc)
            return None

    @classmethod
    def persist_event_risk_cache(
        cls,
        output_folder: str,
        storage_id: str,
        duration,
        event,
        survival_probs,
        eval_times: Sequence[float],
        *,
        subset: str = 'test',
    ) -> Optional[str]:
        """Save S(t) so Visualization can plot r(T)=1-S(T) at a chosen horizon."""
        if not storage_id or not output_folder:
            return None
        surv = np.asarray(survival_probs, dtype=float)
        times = np.asarray(eval_times, dtype=float).ravel()
        if surv.ndim != 2 or surv.shape[1] != times.size or surv.shape[0] == 0:
            return None
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'event_risk', 'duration'): np.asarray(
                    duration, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'event_risk', 'event'): np.asarray(
                    event, dtype=int,
                ),
                cls._plot_cache_field_key(subset, 'event_risk', 'surv'): surv,
                cls._plot_cache_field_key(subset, 'event_risk', 'eval_times'): times,
            },
        )

    @classmethod
    def persist_decision_curve_cache(
        cls,
        output_folder: str,
        storage_id: str,
        payload: Optional[Dict[str, Any]],
        *,
        subset: str = 'test',
    ) -> Optional[str]:
        """Save stacked stdca arrays (one row per eval horizon)."""
        if not payload or not storage_id or not output_folder:
            return None
        times = np.asarray(payload.get('eval_times'), dtype=float).ravel()
        threshold = np.asarray(payload.get('threshold'), dtype=float).ravel()
        nb_model = np.asarray(payload.get('nb_model'), dtype=float)
        if times.size == 0 or threshold.size == 0 or nb_model.ndim != 2:
            return None
        if nb_model.shape != (times.size, threshold.size):
            return None
        nb_all = np.asarray(payload.get('nb_all'), dtype=float)
        nb_none = np.asarray(payload.get('nb_none'), dtype=float)
        nia = np.asarray(payload.get('nb_intervention_avoided'), dtype=float)
        km = np.asarray(payload.get('km_incidence'), dtype=float).ravel()
        if nb_all.shape != nb_model.shape:
            nb_all = np.full(nb_model.shape, np.nan, dtype=float)
        if nb_none.shape != nb_model.shape:
            nb_none = np.zeros(nb_model.shape, dtype=float)
        if nia.shape != nb_model.shape:
            nia = np.full(nb_model.shape, np.nan, dtype=float)
        if km.size != times.size:
            km = np.full(times.shape, np.nan, dtype=float)
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'decision_curve', 'eval_times'): times,
                cls._plot_cache_field_key(subset, 'decision_curve', 'threshold'): threshold,
                cls._plot_cache_field_key(subset, 'decision_curve', 'nb_model'): nb_model,
                cls._plot_cache_field_key(subset, 'decision_curve', 'nb_all'): nb_all,
                cls._plot_cache_field_key(subset, 'decision_curve', 'nb_none'): nb_none,
                cls._plot_cache_field_key(
                    subset, 'decision_curve', 'nb_intervention_avoided',
                ): nia,
                cls._plot_cache_field_key(subset, 'decision_curve', 'km_incidence'): km,
            },
        )

    @classmethod
    def load_decision_curve_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'test',
    ) -> Optional[Dict[str, np.ndarray]]:
        fields = cls._read_plot_cache_fields(
            output_folder,
            storage_id,
            subset,
            'decision_curve',
            (
                'eval_times', 'threshold', 'nb_model', 'nb_all', 'nb_none',
                'nb_intervention_avoided', 'km_incidence',
            ),
        )
        if fields is None:
            return None
        times = np.asarray(fields['eval_times'], dtype=float).ravel()
        threshold = np.asarray(fields['threshold'], dtype=float).ravel()
        nb_model = np.asarray(fields['nb_model'], dtype=float)
        if times.size == 0 or threshold.size == 0 or nb_model.ndim != 2:
            return None
        if nb_model.shape[0] != times.size or nb_model.shape[1] != threshold.size:
            return None
        return {
            'eval_times': times,
            'threshold': threshold,
            'nb_model': nb_model,
            'nb_all': np.asarray(fields['nb_all'], dtype=float),
            'nb_none': np.asarray(fields['nb_none'], dtype=float),
            'nb_intervention_avoided': np.asarray(
                fields['nb_intervention_avoided'], dtype=float,
            ),
            'km_incidence': np.asarray(fields['km_incidence'], dtype=float).ravel(),
        }

    @classmethod
    def load_event_risk_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'test',
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Load S(t) arrays for event-risk plots.

        Prefers dedicated ``event_risk`` fields, then optional ``risk_km`` surv
        fields, then the calibration cache (test/external only).
        """
        required = ('duration', 'event', 'surv', 'eval_times')
        fields = cls._read_plot_cache_fields(
            output_folder, storage_id, subset, 'event_risk', required,
        )
        if fields is not None:
            return fields
        km = cls._read_plot_cache_fields_available(
            output_folder, storage_id, subset, 'risk_km', required,
        )
        if km is not None and all(name in km for name in required):
            return km
        if subset in ('test', 'external'):
            cal = cls.load_calibration_cache(output_folder, storage_id, subset=subset)
            if cal is not None:
                surv = np.asarray(cal['survival_probs'], dtype=float)
                duration = np.asarray(cal['duration_test'], dtype=float).ravel()
                event = np.asarray(cal['event_test'], dtype=int).ravel()
                times = np.asarray(cal['eval_times'], dtype=float).ravel()
                if surv.ndim == 2 and surv.shape[0] == duration.size and surv.shape[1] == times.size:
                    return {
                        'duration': duration,
                        'event': event,
                        'surv': surv,
                        'eval_times': times,
                    }
        return None

    @classmethod
    def persist_aft_qq_cache(
        cls,
        output_folder: str,
        storage_id: str,
        fitted: Sequence[float],
        empirical: Sequence[float],
        *,
        subset: str = 'train',
    ) -> Optional[str]:
        """Save QQ point coordinates for live color restyle without reloading the AFT model."""
        if not storage_id:
            return None
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'aft_qq', 'fitted'): np.asarray(fitted, dtype=float),
                cls._plot_cache_field_key(subset, 'aft_qq', 'empirical'): np.asarray(empirical, dtype=float),
            },
        )

    @classmethod
    def load_aft_qq_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'train',
    ) -> Optional[Dict[str, np.ndarray]]:
        return cls._read_plot_cache_fields(
            output_folder, storage_id, subset, 'aft_qq', ('fitted', 'empirical'),
        )

    @classmethod
    def persist_aft_probability_cache(
        cls,
        output_folder: str,
        storage_id: str,
        empirical_s: Sequence[float],
        predicted_s: Sequence[float],
        *,
        subset: str = 'train',
    ) -> Optional[str]:
        if not storage_id:
            return None
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'aft_probability', 'empirical_s'): np.asarray(
                    empirical_s, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_probability', 'predicted_s'): np.asarray(
                    predicted_s, dtype=float,
                ),
            },
        )

    @classmethod
    def load_aft_probability_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'train',
    ) -> Optional[Dict[str, np.ndarray]]:
        return cls._read_plot_cache_fields(
            output_folder, storage_id, subset, 'aft_probability', ('empirical_s', 'predicted_s'),
        )

    @classmethod
    def persist_aft_timeline_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        times_low: Sequence[float],
        surv_low: Sequence[float],
        times_median: Sequence[float],
        surv_median: Sequence[float],
        times_high: Sequence[float],
        surv_high: Sequence[float],
        labels: Sequence[str],
        subset: str = 'train',
    ) -> Optional[str]:
        if not storage_id:
            return None
        label_arr = np.asarray(list(labels), dtype=object)
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'aft_timeline', 'times_low'): np.asarray(
                    times_low, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_timeline', 'surv_low'): np.asarray(
                    surv_low, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_timeline', 'times_median'): np.asarray(
                    times_median, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_timeline', 'surv_median'): np.asarray(
                    surv_median, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_timeline', 'times_high'): np.asarray(
                    times_high, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_timeline', 'surv_high'): np.asarray(
                    surv_high, dtype=float,
                ),
                cls._plot_cache_field_key(subset, 'aft_timeline', 'labels'): label_arr,
            },
        )

    @classmethod
    def load_aft_timeline_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'train',
    ) -> Optional[Dict[str, np.ndarray]]:
        return cls._read_plot_cache_fields(
            output_folder,
            storage_id,
            subset,
            'aft_timeline',
            (
                'times_low', 'surv_low',
                'times_median', 'surv_median',
                'times_high', 'surv_high',
                'labels',
            ),
        )

    @staticmethod
    def risk_threshold_from_cache(cache: Optional[Dict[str, Any]]) -> Optional[float]:
        if not cache:
            return None
        raw = cache.get('risk_threshold')
        if raw is None:
            return None
        try:
            val = float(np.asarray(raw, dtype=float).ravel()[0])
        except (TypeError, ValueError, IndexError):
            return None
        return val if np.isfinite(val) else None

    @classmethod
    def resolve_train_risk_threshold(cls, train_cache=None, *other_caches) -> Optional[float]:
        """Prefer a stored train cut; else median of train risk; else a stored cut on any cache."""
        stored = cls.risk_threshold_from_cache(train_cache)
        if stored is not None:
            return stored
        if train_cache is not None and train_cache.get('risk') is not None:
            computed = cls.median_risk_threshold(train_cache.get('risk'))
            if computed is not None:
                return computed
        for cache in other_caches:
            stored = cls.risk_threshold_from_cache(cache)
            if stored is not None:
                return stored
        return None

    def _render_risk_stratified_km_on_axes(
        self,
        ax,
        duration,
        event,
        risk_scores: np.ndarray,
        *,
        subset: str = 'test',
        risk_threshold: Optional[float] = None,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        embedded: bool = False,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        low_color: Optional[str] = None,
        high_color: Optional[str] = None,
    ) -> bool:
        """Draw low/high risk KM curves using the training-set median cut when given."""
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            return False

        d = np.asarray(duration, dtype=float).ravel()
        e = np.asarray(event, dtype=int).ravel()
        risk = np.asarray(risk_scores, dtype=float).ravel()
        if len(d) < 4 or len(risk) != len(d):
            return False

        used_train_cut = (
            risk_threshold is not None and np.isfinite(float(risk_threshold))
        )
        if used_train_cut:
            median_risk = float(risk_threshold)
        else:
            computed = self.median_risk_threshold(risk)
            if computed is None:
                return False
            median_risk = computed
        # Tie-aware split: many risks equal to the cut all fall on one side
        # with <=; use < instead when that balances the groups better.
        low_le = risk <= median_risk
        low_lt = risk < median_risk
        low_op, high_op = '<=', '>'
        low_mask = low_le
        if min(low_lt.sum(), (~low_lt).sum()) > min(low_le.sum(), (~low_le).sum()):
            low_mask, low_op, high_op = low_lt, '<', '>='
        high_mask = ~low_mask
        if low_mask.sum() < 2 or high_mask.sum() < 2:
            logger.warning(
                f'Risk-group KM ({subset}) not drawn: {int(low_mask.sum())} low / '
                f'{int(high_mask.sum())} high subject(s) around the cut {median_risk:.4g}; '
                'a group needs at least 2.'
            )
            return False

        line_sat = float(np.clip(line_saturation, 0.2, 2.5))
        ci_sat = float(np.clip(ci_saturation, 0.2, 2.5))
        ci_alpha = min(0.72, self.RISK_CI_ALPHA * ci_sat)
        ci_lighten = max(0.12, 0.38 - 0.12 * (ci_sat - 1.0))
        cut_label = 'train median' if used_train_cut else 'median'
        km_fitters = []
        group_colors = (
            (low_mask, f'Low risk ({low_op} {cut_label})', low_color or self.RISK_LOW_COLOR),
            (high_mask, f'High risk ({high_op} {cut_label})', high_color or self.RISK_HIGH_COLOR),
        )

        for mask, grp_label, base_color in group_colors:
            color = self._saturate_hex_color(base_color, line_sat)
            start_coll = len(ax.collections)
            kmf = KaplanMeierFitter()
            kmf.fit(d[mask], event_observed=e[mask], label=grp_label)
            kmf.plot_survival_function(
                ax=ax,
                color=color,
                linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                ci_show=True,
                ci_alpha=ci_alpha,
            )
            fill_color = self._saturate_hex_color(base_color, ci_sat * 0.85)
            self._apply_ci_tint(
                ax.collections[start_coll:],
                fill_color,
                alpha=ci_alpha,
                lighten=ci_lighten,
            )
            km_fitters.append(kmf)

        subset_label = subset.replace('_', ' ').title()
        label_font = int(font_size) if font_size is not None else (7 if embedded else 9)
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL, fontsize=label_font)
        ax.set_ylabel('Survival probability', fontsize=label_font)
        ax.set_title(f'Risk-stratified KM ({subset_label})', fontsize=max(10, label_font + 1))
        ax.tick_params(labelsize=max(7, label_font - 1))
        try:
            ax.legend(loc=legend_loc or 'best', fontsize=max(6, label_font - 1))
        except Exception:
            ax.legend(loc='best', fontsize=max(6, label_font - 1))
        self._add_km_at_risk_table(
            ax, *km_fitters,
            font_size=label_font,
            rows_to_show=['At risk'],
            labels=['Low', 'High'],
        )
        self._finish_descriptive_axes(ax)
        return True

    def draw_risk_stratified_km_on_figure(
        self,
        fig,
        duration,
        event,
        risk_scores: np.ndarray,
        *,
        subset: str = 'test',
        risk_threshold: Optional[float] = None,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        embedded: bool = False,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        low_color: Optional[str] = None,
        high_color: Optional[str] = None,
    ) -> bool:
        """Draw risk-group KM on *fig* with adjustable line and CI strength."""
        fig.clear()
        ax = fig.add_subplot(111)
        ok = self._render_risk_stratified_km_on_axes(
            ax, duration, event, risk_scores,
            subset=subset,
            risk_threshold=risk_threshold,
            line_saturation=line_saturation,
            ci_saturation=ci_saturation,
            embedded=embedded,
            font_size=font_size,
            legend_loc=legend_loc,
            low_color=low_color,
            high_color=high_color,
        )
        if ok:
            self._layout_risk_km_figure(fig, n_panels=1, embedded=embedded)
        return ok

    def _risk_km_group_colors(
        self,
        subset: str,
        color_overrides: Optional[Dict[str, Any]] = None,
        *,
        n_panels: int = 1,
    ) -> Tuple[str, str]:
        overrides = color_overrides or {}
        if n_panels <= 1:
            return (
                str(overrides.get('train') or self.RISK_LOW_COLOR),
                str(overrides.get('test') or self.RISK_HIGH_COLOR),
            )
        key = (subset or 'test').strip().lower()
        base = str(
            overrides.get(key)
            or {'train': self.RISK_LOW_COLOR, 'test': self.RISK_HIGH_COLOR, 'external': '#16a085'}.get(
                key, self.RISK_LOW_COLOR,
            )
        )
        return base, self._darken_hex_color(base, 0.58)

    def _layout_risk_km_figure(self, fig, *, n_panels: int, embedded: bool = False) -> None:
        if embedded:
            self._skip_tight_layout_when_embedded(fig, embedded=True)
            return
        if n_panels <= 1:
            try:
                fig.tight_layout(rect=[0.02, 0.04, 1.0, 0.96])
            except Exception:
                pass
            apply_survival_figure_theme(fig)
            return
        try:
            fig.subplots_adjust(
                left=0.07, right=0.99, top=0.90, bottom=0.24, wspace=0.42,
            )
        except Exception:
            pass
        apply_survival_figure_theme(fig)

    def draw_risk_km_panels_on_figure(
        self,
        fig,
        panels: Sequence[Tuple[str, Any, Any, Any]],
        *,
        risk_threshold: Optional[float] = None,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        embedded: bool = False,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        color_overrides: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Side-by-side risk-group KM for one or more cohorts (same train-median cut)."""
        usable = []
        for subset, duration, event, risk in panels:
            if duration is None or event is None or risk is None:
                continue
            usable.append((str(subset), duration, event, risk))
        if not usable:
            return False
        n = len(usable)
        if n == 1:
            subset, duration, event, risk = usable[0]
            low_c, high_c = self._risk_km_group_colors(
                subset, color_overrides, n_panels=1,
            )
            return self.draw_risk_stratified_km_on_figure(
                fig, duration, event, risk,
                subset=subset,
                risk_threshold=risk_threshold,
                line_saturation=line_saturation,
                ci_saturation=ci_saturation,
                embedded=embedded,
                font_size=font_size,
                legend_loc=legend_loc,
                low_color=low_c,
                high_color=high_c,
            )
        fig.clear()
        any_ok = False
        for idx, (subset, duration, event, risk) in enumerate(usable):
            ax = fig.add_subplot(1, n, idx + 1)
            low_c, high_c = self._risk_km_group_colors(
                subset, color_overrides, n_panels=n,
            )
            ok = self._render_risk_stratified_km_on_axes(
                ax, duration, event, risk,
                subset=subset,
                risk_threshold=risk_threshold,
                line_saturation=line_saturation,
                ci_saturation=ci_saturation,
                embedded=embedded,
                font_size=font_size,
                legend_loc=legend_loc,
                low_color=low_c,
                high_color=high_c,
            )
            if not ok:
                ax.text(
                    0.5, 0.5,
                    f'{subset.replace("_", " ").title()} risk-group KM unavailable',
                    ha='center', va='center', transform=ax.transAxes,
                )
                ax.axis('off')
            any_ok = any_ok or ok
        if any_ok:
            self._layout_risk_km_figure(fig, n_panels=n, embedded=embedded)
        return any_ok

    def draw_risk_km_train_test_on_figure(
        self,
        fig,
        duration_train,
        event_train,
        risk_train,
        duration_test,
        event_test,
        risk_test,
        *,
        risk_threshold: Optional[float] = None,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        embedded: bool = False,
    ) -> bool:
        """Side-by-side risk-group KM for train and test cohorts."""
        threshold = risk_threshold
        if threshold is None:
            threshold = self.median_risk_threshold(risk_train)
        return self.draw_risk_km_panels_on_figure(
            fig,
            (
                ('train', duration_train, event_train, risk_train),
                ('test', duration_test, event_test, risk_test),
            ),
            risk_threshold=threshold,
            line_saturation=line_saturation,
            ci_saturation=ci_saturation,
            embedded=embedded,
        )

    def draw_risk_km_test_external_on_figure(
        self,
        fig,
        duration_test,
        event_test,
        risk_test,
        duration_external,
        event_external,
        risk_external,
        *,
        risk_threshold: Optional[float] = None,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        embedded: bool = False,
    ) -> bool:
        """Side-by-side risk-group KM for test and external validation cohorts."""
        return self.draw_risk_km_panels_on_figure(
            fig,
            (
                ('test', duration_test, event_test, risk_test),
                ('external', duration_external, event_external, risk_external),
            ),
            risk_threshold=risk_threshold,
            line_saturation=line_saturation,
            ci_saturation=ci_saturation,
            embedded=embedded,
        )

    def draw_kaplan_meier_on_figure(
        self,
        fig,
        duration,
        event,
        *,
        subset: str = 'train',
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        line_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
        ax=None,
    ) -> bool:
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            return False

        if embedded and font_size is None:
            font_size = 8

        line_sat = float(np.clip(line_saturation, 0.2, 2.5))
        ci_sat = float(np.clip(ci_saturation, 0.2, 2.5))
        base_color = line_color or self.DESCRIPTIVE_LINE_COLOR
        color = self._saturate_hex_color(base_color, line_sat)
        ci_alpha = min(0.72, self.DESCRIPTIVE_CI_ALPHA * ci_sat)
        ci_lighten = max(0.12, 0.42 - 0.12 * (ci_sat - 1.0))

        own_figure = ax is None
        if own_figure:
            fig.clear()
            ax = fig.add_subplot(111)
        subset_label = subset.replace('_', ' ').title()
        kmf = KaplanMeierFitter()
        kmf.fit(duration, event_observed=event, label=subset_label)
        start_coll = len(ax.collections)
        kmf.plot_survival_function(
            ax=ax,
            color=color,
            linewidth=self.DESCRIPTIVE_LINE_WIDTH,
            ci_show=True,
            ci_alpha=ci_alpha,
        )
        self._apply_ci_tint(
            ax.collections[start_coll:],
            self._saturate_hex_color(base_color, ci_sat * 0.85),
            alpha=ci_alpha,
            lighten=ci_lighten,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Survival probability')
        ax.set_title(f'Kaplan–Meier ({subset_label})')
        self._finish_descriptive_axes(ax)
        self._add_km_at_risk_table(ax, kmf, font_size=font_size)
        self._apply_axes_font_sizes(ax, font_size)
        if own_figure:
            self._skip_tight_layout_when_embedded(fig, embedded=embedded)
        return True

    def draw_nelson_aalen_on_figure(
        self,
        fig,
        duration,
        event,
        *,
        subset: str = 'train',
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        line_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
        ax=None,
    ) -> bool:
        try:
            from lifelines import NelsonAalenFitter
        except ImportError:
            return False

        if embedded and font_size is None:
            font_size = 8

        line_sat = float(np.clip(line_saturation, 0.2, 2.5))
        ci_sat = float(np.clip(ci_saturation, 0.2, 2.5))
        base_color = line_color or self.DESCRIPTIVE_LINE_COLOR
        color = self._saturate_hex_color(base_color, line_sat)
        ci_alpha = min(0.72, self.DESCRIPTIVE_CI_ALPHA * ci_sat)
        ci_lighten = max(0.12, 0.42 - 0.12 * (ci_sat - 1.0))

        own_figure = ax is None
        if own_figure:
            fig.clear()
            ax = fig.add_subplot(111)
        naf = NelsonAalenFitter()
        naf.fit(duration, event_observed=event, label='')
        start_coll = len(ax.collections)
        naf.plot_cumulative_hazard(
            ax=ax,
            color=color,
            linewidth=self.DESCRIPTIVE_LINE_WIDTH,
            ci_show=True,
            ci_alpha=ci_alpha,
        )
        self._apply_ci_tint(
            ax.collections[start_coll:],
            self._saturate_hex_color(base_color, ci_sat * 0.85),
            alpha=ci_alpha,
            lighten=ci_lighten,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        subset_label = subset.replace('_', ' ').title()
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Cumulative hazard')
        ax.set_title(f'Nelson–Aalen ({subset_label})')
        self._finish_descriptive_axes(ax)
        self._apply_axes_font_sizes(ax, font_size)
        if own_figure:
            self._skip_tight_layout_when_embedded(fig, embedded=embedded)
        return True

    def draw_km_train_test_overlay_on_figure(
        self,
        fig,
        duration_train,
        event_train,
        duration_test,
        event_test,
        *,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        title: str = 'Kaplan–Meier — Train vs Test',
        train_color: Optional[str] = None,
        test_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
    ) -> bool:
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            return False

        if embedded and font_size is None:
            font_size = 8

        line_sat = float(np.clip(line_saturation, 0.2, 2.5))
        ci_sat = float(np.clip(ci_saturation, 0.2, 2.5))
        ci_alpha = min(0.72, self.DESCRIPTIVE_CI_ALPHA * ci_sat)
        ci_lighten = max(0.12, 0.42 - 0.12 * (ci_sat - 1.0))

        fig.clear()
        ax = fig.add_subplot(111)
        train_base = train_color or self.OVERLAY_LINE_COLORS[0]
        test_base = test_color or self.OVERLAY_LINE_COLORS[1]
        kmf_train = KaplanMeierFitter()
        kmf_test = KaplanMeierFitter()
        for kmf, duration, event, label, base_color in (
            (kmf_train, duration_train, event_train, 'Train', train_base),
            (kmf_test, duration_test, event_test, 'Test', test_base),
        ):
            color = self._saturate_hex_color(base_color, line_sat)
            start_coll = len(ax.collections)
            kmf.fit(duration, event_observed=event, label=label)
            kmf.plot_survival_function(
                ax=ax,
                color=color,
                linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                ci_show=True,
                ci_alpha=ci_alpha,
            )
            self._apply_ci_tint(
                ax.collections[start_coll:],
                self._saturate_hex_color(base_color, ci_sat * 0.85),
                alpha=ci_alpha,
                lighten=ci_lighten,
            )

        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Survival probability')
        ax.set_title(title)
        self._finish_descriptive_axes(ax)
        ax.legend(loc=legend_loc, fontsize=7 if embedded else None)
        self._add_km_at_risk_table(ax, kmf_train, kmf_test, font_size=font_size)
        self._apply_axes_font_sizes(ax, font_size)
        self._skip_tight_layout_when_embedded(fig, embedded=embedded)
        return True

    def draw_na_train_test_overlay_on_figure(
        self,
        fig,
        duration_train,
        event_train,
        duration_test,
        event_test,
        *,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        title: str = 'Nelson–Aalen — Train vs Test',
        train_color: Optional[str] = None,
        test_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
    ) -> bool:
        try:
            from lifelines import NelsonAalenFitter
        except ImportError:
            return False

        if embedded and font_size is None:
            font_size = 8

        line_sat = float(np.clip(line_saturation, 0.2, 2.5))
        ci_sat = float(np.clip(ci_saturation, 0.2, 2.5))
        ci_alpha = min(0.72, self.DESCRIPTIVE_CI_ALPHA * ci_sat)
        ci_lighten = max(0.12, 0.42 - 0.12 * (ci_sat - 1.0))

        fig.clear()
        ax = fig.add_subplot(111)
        train_base = train_color or self.OVERLAY_LINE_COLORS[0]
        test_base = test_color or self.OVERLAY_LINE_COLORS[1]
        for duration, event, label, base_color in (
            (duration_train, event_train, 'Train', train_base),
            (duration_test, event_test, 'Test', test_base),
        ):
            color = self._saturate_hex_color(base_color, line_sat)
            start_coll = len(ax.collections)
            naf = NelsonAalenFitter()
            naf.fit(duration, event_observed=event, label=label)
            naf.plot_cumulative_hazard(
                ax=ax,
                color=color,
                linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                ci_show=True,
                ci_alpha=ci_alpha,
            )
            self._apply_ci_tint(
                ax.collections[start_coll:],
                self._saturate_hex_color(base_color, ci_sat * 0.85),
                alpha=ci_alpha,
                lighten=ci_lighten,
            )

        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Cumulative hazard')
        ax.set_title(title)
        self._finish_descriptive_axes(ax)
        ax.legend(loc=legend_loc, fontsize=7 if embedded else None)
        self._apply_axes_font_sizes(ax, font_size)
        self._skip_tight_layout_when_embedded(fig, embedded=embedded)
        return True

    def draw_descriptive_split_overlay_on_figure(
        self,
        fig,
        outcomes: Dict[str, np.ndarray],
        splits: Sequence[str],
        *,
        kind: str = 'km',
        color_overrides=None,
        line_saturation: float = 1.0,
        ci_saturation: float = 1.0,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
        title: Optional[str] = None,
    ) -> bool:
        """Overlay Train / Test / External KM or NA curves on one axes."""
        kind = 'na' if str(kind or '').strip().lower().startswith('na') else 'km'
        try:
            if kind == 'km':
                from lifelines import KaplanMeierFitter as _Fitter
            else:
                from lifelines import NelsonAalenFitter as _Fitter
        except ImportError:
            return False

        split_titles = {'train': 'Train', 'test': 'Test', 'external': 'External'}
        series = []
        for split in splits or ():
            key = str(split or '').strip().lower()
            duration = outcomes.get(f'duration_{key}') if outcomes else None
            event = outcomes.get(f'event_{key}') if outcomes else None
            if duration is None or event is None:
                continue
            series.append((key, split_titles.get(key, key.title()), duration, event))
        if not series:
            return False

        if embedded and font_size is None:
            font_size = 8
        line_sat = float(np.clip(line_saturation, 0.2, 2.5))
        ci_sat = float(np.clip(ci_saturation, 0.2, 2.5))
        ci_alpha = min(0.72, self.DESCRIPTIVE_CI_ALPHA * ci_sat)
        ci_lighten = max(0.12, 0.42 - 0.12 * (ci_sat - 1.0))
        overrides = color_overrides or {}

        fig.clear()
        ax = fig.add_subplot(111)
        fitters = []
        for key, label, duration, event in series:
            base_color = overrides.get(key) or self.CALIBRATION_SPLIT_COLORS.get(
                key, self.DESCRIPTIVE_LINE_COLOR,
            )
            color = self._saturate_hex_color(base_color, line_sat)
            fitter = _Fitter()
            fitter.fit(duration, event_observed=event, label=label)
            start_coll = len(ax.collections)
            if kind == 'km':
                fitter.plot_survival_function(
                    ax=ax, color=color, linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                    ci_show=True, ci_alpha=ci_alpha,
                )
            else:
                fitter.plot_cumulative_hazard(
                    ax=ax, color=color, linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                    ci_show=True, ci_alpha=ci_alpha,
                )
            self._apply_ci_tint(
                ax.collections[start_coll:],
                self._saturate_hex_color(base_color, ci_sat * 0.85),
                alpha=ci_alpha,
                lighten=ci_lighten,
            )
            fitters.append(fitter)

        plot_name = 'Kaplan-Meier' if kind == 'km' else 'Nelson-Aalen'
        split_label = ' & '.join(label for _key, label, _d, _e in series)
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Survival probability' if kind == 'km' else 'Cumulative hazard')
        ax.set_title(title or f'{plot_name} {split_label}')
        self._finish_descriptive_axes(ax)
        ax.legend(loc=legend_loc, fontsize=7 if embedded else None)
        if kind == 'km':
            self._add_km_at_risk_table(ax, *fitters, font_size=font_size)
        self._apply_axes_font_sizes(ax, font_size)
        self._skip_tight_layout_when_embedded(fig, embedded=embedded)
        return True

    def plot_kaplan_meier(
        self,
        duration,
        event,
        title: str,
        output_folder: str,
        subset: str = 'train',
    ) -> Optional[str]:
        """
        Save a Kaplan-Meier survival curve (requires lifelines).

        ``title`` is used for the output filename only (pipeline combination);
        the figure itself shows only the train/test subset, not the combo label.
        """
        try:
            from lifelines import KaplanMeierFitter
            from lifelines.plotting import add_at_risk_counts
        except ImportError:
            self.logger.warning('lifelines not installed; skipping KM plot.')
            return None

        self._ensure_dir(output_folder)
        subset_label = subset.replace('_', ' ').title()
        kmf = KaplanMeierFitter()
        kmf.fit(duration, event_observed=event, label='')

        fig, ax = plt.subplots(figsize=(9, 6))
        kmf.plot_survival_function(
            ax=ax,
            color=self.DESCRIPTIVE_LINE_COLOR,
            linewidth=self.DESCRIPTIVE_LINE_WIDTH,
            ci_show=True,
            ci_alpha=self.DESCRIPTIVE_CI_ALPHA,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        self._tint_ci_collections(ax, self.DESCRIPTIVE_LINE_COLOR)
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Survival probability')
        ax.set_title(f'Kaplan–Meier ({subset_label})')
        self._finish_descriptive_axes(ax)
        try:
            add_at_risk_counts(kmf, ax=ax, labels=[''])
        except Exception:
            pass
        fig.tight_layout()

        safe_title = self.sanitize_plot_title(title)
        filepath = os.path.join(output_folder, f'KM_{subset}_{safe_title}.png')
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def plot_kaplan_meier_train_test_comparison(
        self,
        duration_train,
        event_train,
        duration_test,
        event_test,
        title: str,
        output_folder: str,
    ) -> Optional[str]:
        """Overlay train and test Kaplan-Meier curves on one figure."""
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            self.logger.warning('lifelines not installed; skipping KM comparison plot.')
            return None

        self._ensure_dir(output_folder)
        fig, ax = plt.subplots(figsize=(9, 6))
        for duration, event, label, color in (
            (duration_train, event_train, 'Train', self.OVERLAY_LINE_COLORS[0]),
            (duration_test, event_test, 'Test', self.OVERLAY_LINE_COLORS[1]),
        ):
            kmf = KaplanMeierFitter()
            kmf.fit(duration, event_observed=event, label=label)
            kmf.plot_survival_function(
                ax=ax,
                color=color,
                linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                ci_show=True,
                ci_alpha=self.DESCRIPTIVE_CI_ALPHA,
            )

        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Survival probability')
        ax.set_title('Kaplan–Meier — Train vs Test')
        self._tint_overlay_ci_collections(ax)
        self._finish_descriptive_axes(ax)
        ax.legend(loc='best')
        fig.tight_layout()

        safe_title = self.sanitize_plot_title(title)
        filepath = os.path.join(output_folder, f'KM_train_vs_test_{safe_title}.png')
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def plot_nelson_aalen(
        self,
        duration,
        event,
        title: str,
        output_folder: str,
        subset: str = 'train',
    ) -> Optional[str]:
        """Save a Nelson-Aalen cumulative hazard curve (requires lifelines)."""
        try:
            from lifelines import NelsonAalenFitter
        except ImportError:
            self.logger.warning('lifelines not installed; skipping Nelson–Aalen plot.')
            return None

        self._ensure_dir(output_folder)
        subset_label = subset.replace('_', ' ').title()
        naf = NelsonAalenFitter()
        naf.fit(duration, event_observed=event, label='')

        fig, ax = plt.subplots(figsize=(9, 6))
        naf.plot_cumulative_hazard(
            ax=ax,
            color=self.DESCRIPTIVE_LINE_COLOR,
            linewidth=self.DESCRIPTIVE_LINE_WIDTH,
            ci_show=True,
            ci_alpha=self.DESCRIPTIVE_CI_ALPHA,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        self._tint_ci_collections(ax, self.DESCRIPTIVE_LINE_COLOR)
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Cumulative hazard')
        ax.set_title(f'Nelson–Aalen ({subset_label})')
        self._finish_descriptive_axes(ax)
        fig.tight_layout()

        safe_title = self.sanitize_plot_title(title)
        filepath = os.path.join(output_folder, f'NA_{subset}_{safe_title}.png')
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def plot_nelson_aalen_train_test_comparison(
        self,
        duration_train,
        event_train,
        duration_test,
        event_test,
        title: str,
        output_folder: str,
    ) -> Optional[str]:
        """Overlay train and test Nelson-Aalen cumulative hazard curves."""
        try:
            from lifelines import NelsonAalenFitter
        except ImportError:
            self.logger.warning('lifelines not installed; skipping NA comparison plot.')
            return None

        self._ensure_dir(output_folder)
        fig, ax = plt.subplots(figsize=(9, 6))
        for duration, event, label, color in (
            (duration_train, event_train, 'Train', self.OVERLAY_LINE_COLORS[0]),
            (duration_test, event_test, 'Test', self.OVERLAY_LINE_COLORS[1]),
        ):
            naf = NelsonAalenFitter()
            naf.fit(duration, event_observed=event, label=label)
            naf.plot_cumulative_hazard(
                ax=ax,
                color=color,
                linewidth=self.DESCRIPTIVE_LINE_WIDTH,
                ci_show=True,
                ci_alpha=self.DESCRIPTIVE_CI_ALPHA,
            )

        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Cumulative hazard')
        ax.set_title('Nelson–Aalen — Train vs Test')
        self._tint_overlay_ci_collections(ax)
        self._finish_descriptive_axes(ax)
        ax.legend(loc='best')
        fig.tight_layout()

        safe_title = self.sanitize_plot_title(title)
        filepath = os.path.join(output_folder, f'NA_train_vs_test_{safe_title}.png')
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    @staticmethod
    def _finite_metric_value(row, *column_names: str) -> float:
        """Read the first finite float from a CSV row across candidate column names."""
        getter = getattr(row, 'get', None)
        for col in column_names:
            try:
                val = getter(col) if getter is not None else row[col]
            except (KeyError, TypeError, IndexError):
                continue
            if val is None:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(num):
                return num
        return float('nan')

    @classmethod
    def harrell_c_index_from_row(cls, row, split: str) -> float:
        split = split.strip().title()
        return cls._finite_metric_value(
            row,
            f'Harrell C-index | {split}',
            f'C-index | {split}',
            f'C-index {split}',
        )

    @classmethod
    def uno_c_index_from_row(cls, row, split: str) -> float:
        split = split.strip().title()
        return cls._finite_metric_value(
            row,
            f'Uno C-index | {split}',
            f'Uno C-index {split}',
        )

    @classmethod
    def bootstrap_ci_bounds_from_row(
        cls,
        row,
        metric_name: str,
        split: str,
        *,
        ci_level: int = 95,
    ) -> Tuple[float, float]:
        """
        Read bootstrap CI bounds for a metric from a Final_Results row.

        Prefers compact ``'{metric} {level}% CI | {split}'`` = ``[low, high]``,
        then numeric ``... CI low | split`` / ``... CI high | split``.
        """
        return _shared_bootstrap_ci_bounds_from_row(
            row, metric_name, split, ci_level=ci_level,
        )

    @classmethod
    def bootstrap_ci_bounds_or_none(
        cls,
        row,
        metric_name: str,
        split: str,
    ) -> Optional[Tuple[float, float]]:
        return _shared_bootstrap_ci_bounds_or_none(row, metric_name, split)

    @classmethod
    def calibration_metric_from_row(
        cls, row, metric_name: str, split: str, horizon_label: Optional[str] = None,
    ) -> float:
        """Read Mean Calibration / Calibration Slope / ICI for one split.

        ``horizon_label`` is a short token such as ``1y``. None reads the
        horizon-averaged summary column.
        """
        split = split.strip().title()
        metric = str(metric_name).strip()
        if horizon_label:
            token = str(horizon_label).strip()
            return cls._finite_metric_value(
                row,
                f'{metric} {token} | {split}',
                f'{metric} {token} {split}',
            )
        val = cls._finite_metric_value(
            row,
            f'{metric} | {split}',
            f'{metric} {split}',
        )
        if np.isfinite(val):
            return val
        labels = cls._horizon_labels_from_metrics(row, split, prefixes=(metric,))
        horizon_vals = []
        for token in labels:
            hv = cls._finite_metric_value(
                row,
                f'{metric} {token} | {split}',
                f'{metric} {token} {split}',
            )
            if np.isfinite(hv):
                horizon_vals.append(hv)
        if horizon_vals:
            return float(np.mean(horizon_vals))
        return val

    @classmethod
    def calibration_metric_from_dict(
        cls,
        metrics: Optional[Dict[str, Any]],
        metric_name: str,
    ) -> float:
        if not metrics:
            return float('nan')
        try:
            val = float(metrics.get(metric_name, float('nan')))
        except (TypeError, ValueError):
            return float('nan')
        return val if np.isfinite(val) else float('nan')

    def draw_c_index_bar_on_axes(
        self,
        ax,
        pipeline_labels: Sequence[str],
        values: Sequence[float],
        *,
        train_values: Optional[Sequence[float]] = None,
        values_ci: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
        train_values_ci: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
        metric_name: str = 'Harrell C-index',
        title: Optional[str] = None,
        annotate: bool = True,
        train_color: Optional[str] = None,
        test_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'upper right',
        show_values: bool = False,
        show_ci: bool = True,
    ) -> bool:
        """Draw grouped (train/test) or single-series C-index bars on *ax*.

        Optional ``values_ci`` / ``train_values_ci`` are per-bar ``(low, high)``
        bootstrap intervals (or ``None``) drawn as asymmetric error bars.
        """
        if not pipeline_labels:
            return False
        if not show_ci:
            values_ci = None
            train_values_ci = None

        train_fill = train_color or C_INDEX_TRAIN_COLOR
        test_fill = test_color or C_INDEX_TEST_COLOR
        label_font = font_size or 7

        labels = list(pipeline_labels)
        n = len(labels)
        ci_hi_candidates: List[float] = []

        if train_values is not None:
            train_vals = [float(v) if np.isfinite(v) else 0.0 for v in train_values]
            test_vals = [float(v) if np.isfinite(v) else 0.0 for v in values]
            if not any(v > 0 for v in train_vals) and not any(v > 0 for v in test_vals):
                return False
            x = np.arange(n)
            offsets, bar_w, xlim = self._grouped_bar_layout(n, 2)
            train_yerr = (
                ci_error_matrix(train_vals, list(train_values_ci))
                if train_values_ci is not None and len(train_values_ci) == n
                else None
            )
            test_yerr = (
                ci_error_matrix(test_vals, list(values_ci))
                if values_ci is not None and len(values_ci) == n
                else None
            )
            bars_train = ax.bar(
                x + offsets[0], train_vals, bar_w,
                label='Train',
                color=train_fill,
                edgecolor=_bar_edge_color(),
                linewidth=1.2,
                alpha=0.92,
                **({'yerr': train_yerr, 'error_kw': dict(BOOTSTRAP_CI_ERROR_KW)}
                   if train_yerr is not None else {}),
            )
            bars_test = ax.bar(
                x + offsets[1], test_vals, bar_w,
                label='Test',
                color=test_fill,
                edgecolor=_bar_edge_color(),
                linewidth=1.2,
                alpha=0.92,
                **({'yerr': test_yerr, 'error_kw': dict(BOOTSTRAP_CI_ERROR_KW)}
                   if test_yerr is not None else {}),
            )
            if xlim is not None:
                ax.set_xlim(*xlim)
            for series_ci in (train_values_ci, values_ci):
                if not series_ci:
                    continue
                for bound in series_ci:
                    if bound is not None and np.isfinite(bound[1]):
                        ci_hi_candidates.append(float(bound[1]))
            if annotate and show_values:
                for bars, vals, yerr in (
                    (bars_train, train_vals, train_yerr),
                    (bars_test, test_vals, test_yerr),
                ):
                    for i, (bar, raw) in enumerate(zip(bars, vals)):
                        if raw <= 0:
                            continue
                        top = raw
                        if yerr is not None:
                            top = raw + float(yerr[1, i])
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            top + 0.015,
                            f'{raw:.3f}',
                            ha='center',
                            va='bottom',
                            fontsize=max(5, label_font - 1),
                        )
            ax.set_xticks(x)
            handles, leg_labels = ax.get_legend_handles_labels()
            if train_yerr is not None or test_yerr is not None:
                handles = list(handles) + [bootstrap_ci_legend_handle()]
                leg_labels = list(leg_labels) + [BOOTSTRAP_CI_LEGEND_LABEL]
            ax.legend(
                handles, leg_labels,
                frameon=True, fancybox=True, framealpha=0.9,
                fontsize=label_font, loc=legend_loc,
            )
        else:
            test_vals = [float(v) for v in values if np.isfinite(v)]
            if not test_vals:
                return False
            if len(test_vals) != n:
                paired = [
                    float(v) for v in values
                    if v is not None and np.isfinite(float(v))
                ]
                if len(paired) != n:
                    return False
                test_vals = paired
            x = np.arange(n)
            bar_color = (
                test_color
                or (C_INDEX_UNO_COLOR if 'uno' in metric_name.lower() else C_INDEX_SINGLE_COLOR)
            )
            test_yerr = (
                ci_error_matrix(test_vals, list(values_ci))
                if values_ci is not None and len(values_ci) == n
                else None
            )
            if values_ci:
                for bound in values_ci:
                    if bound is not None and np.isfinite(bound[1]):
                        ci_hi_candidates.append(float(bound[1]))
            _offsets, bar_w, xlim = self._grouped_bar_layout(n, 1)
            bars = ax.bar(
                x, test_vals, bar_w,
                color=bar_color,
                edgecolor=_bar_edge_color(),
                linewidth=1.2,
                alpha=0.92,
                **({'yerr': test_yerr, 'error_kw': dict(BOOTSTRAP_CI_ERROR_KW)}
                   if test_yerr is not None else {}),
            )
            if xlim is not None:
                ax.set_xlim(*xlim)
            if annotate:
                for i, (bar, val) in enumerate(zip(bars, test_vals)):
                    top = val
                    if test_yerr is not None:
                        top = val + float(test_yerr[1, i])
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        top + 0.015,
                        f'{val:.3f}',
                        ha='center',
                        va='bottom',
                        fontsize=7,
                    )
            ax.set_xticks(x)
            if test_yerr is not None:
                ax.legend(
                    handles=[bootstrap_ci_legend_handle()],
                    labels=[BOOTSTRAP_CI_LEGEND_LABEL],
                    frameon=True, fancybox=True, framealpha=0.9,
                    fontsize=label_font, loc=legend_loc,
                )

        tick_font = font_size or 8
        ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=tick_font)
        y_top = 1.08
        if ci_hi_candidates:
            y_top = max(y_top, max(ci_hi_candidates) + 0.06)
        ax.set_ylim(0.0, y_top)
        ylabel = metric_name
        has_ci = series_has_bootstrap_ci(values_ci, train_values_ci)
        if has_ci:
            ylabel = f'{metric_name} (95% CI)'
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        self._apply_axes_font_sizes(ax, font_size)
        ax.axhline(0.5, color=_ref_line_color(), linestyle='--', linewidth=1, alpha=0.55)
        ax.yaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        bottom = self._c_index_bar_bottom_margin(labels)
        ax.figure.subplots_adjust(bottom=bottom, top=0.88)
        apply_survival_figure_theme(ax.figure)
        return True

    def plot_c_index_bar(
        self,
        pipeline_labels: Sequence[str],
        c_index_values: Sequence[float],
        title: str,
        output_folder: str,
        subset: str = 'test',
        *,
        train_values: Optional[Sequence[float]] = None,
        values_ci: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
        train_values_ci: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
        metric_name: str = 'Harrell C-index',
        filename: Optional[str] = None,
        dpi: int = 300,
    ) -> Optional[str]:
        """Bar chart of C-index across pipelines (optionally grouped train vs test)."""
        if not pipeline_labels:
            return None
        self._ensure_dir(output_folder)
        width = max(8.0, len(pipeline_labels) * 0.55)
        fig, ax = plt.subplots(figsize=(width, 5.5))
        if not self.draw_c_index_bar_on_axes(
            ax,
            pipeline_labels,
            c_index_values,
            train_values=train_values,
            values_ci=values_ci,
            train_values_ci=train_values_ci,
            metric_name=metric_name,
            title=title,
        ):
            plt.close(fig)
            return None
        outfile = filename or f'c_index_{subset}_comparison.png'
        filepath = os.path.join(output_folder, outfile)
        _save_figure_white(fig, filepath, dpi=dpi)
        plt.close(fig)
        return filepath

    def plot_pipeline_c_index_summary(
        self,
        metrics_train: Dict[str, Any],
        metrics_test: Dict[str, Any],
        title: str,
        output_folder: str,
        *,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        """Train vs test Harrell C-index for one fitted pipeline combination."""
        train_val = metrics_train.get('Harrell C-index', float('nan'))
        test_val = metrics_test.get('Harrell C-index', float('nan'))
        try:
            train_val = float(train_val)
            test_val = float(test_val)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(train_val) and not np.isfinite(test_val):
            return None

        self._ensure_dir(output_folder)
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        labels = ['Train', 'Test']
        values = [
            train_val if np.isfinite(train_val) else 0.0,
            test_val if np.isfinite(test_val) else 0.0,
        ]
        colors = [C_INDEX_TRAIN_COLOR, C_INDEX_TEST_COLOR]
        bars = ax.bar(labels, values, color=colors, width=0.45, edgecolor=_bar_edge_color(), linewidth=1.2, alpha=0.92)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel('Harrell C-index')
        ax.set_title(title or 'Harrell C-index — Train vs Test', fontsize=11)
        ax.axhline(0.5, color=_ref_line_color(), linestyle='--', linewidth=1, alpha=0.55)
        ax.yaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.015,
                    f'{val:.3f}',
                    ha='center',
                    va='bottom',
                    fontsize=10,
                )
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        fname = self._tagged_filename('c_index_train_test', 'summary', file_tag)
        filepath = os.path.join(output_folder, fname)
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def plot_pipeline_calibration_metrics_summary(
        self,
        metrics_train: Dict[str, Any],
        metrics_test: Dict[str, Any],
        title: str,
        output_folder: str,
        *,
        metrics_external: Optional[Dict[str, Any]] = None,
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        """
        Train / Test / External bars for Mean Calibration, Slope, and ICI
        (one pipeline combination).
        """
        panels = []
        for metric_key, ideal, ylabel, _stem in CALIBRATION_METRIC_PLOT_SPECS:
            train_v = self.calibration_metric_from_dict(metrics_train, metric_key)
            test_v = self.calibration_metric_from_dict(metrics_test, metric_key)
            ext_v = self.calibration_metric_from_dict(metrics_external, metric_key)
            if not (np.isfinite(train_v) or np.isfinite(test_v) or np.isfinite(ext_v)):
                continue
            panels.append((ylabel, ideal, train_v, test_v, ext_v))

        if not panels:
            return None

        self._ensure_dir(output_folder)
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6), squeeze=False)
        axes_list = list(axes[0])

        for ax, (ylabel, ideal, train_v, test_v, ext_v) in zip(axes_list, panels):
            labels = ['Train', 'Test']
            values = [
                train_v if np.isfinite(train_v) else 0.0,
                test_v if np.isfinite(test_v) else 0.0,
            ]
            colors = [C_INDEX_TRAIN_COLOR, C_INDEX_TEST_COLOR]
            if metrics_external is not None and np.isfinite(ext_v):
                labels.append('External')
                values.append(float(ext_v))
                colors.append(CAL_METRIC_EXTERNAL_COLOR)

            bars = ax.bar(
                labels, values, color=colors, width=0.55,
                edgecolor=_bar_edge_color(), linewidth=1.2, alpha=0.92,
            )
            ax.axhline(ideal, color=_ref_line_color(), linestyle='--', linewidth=1.1, alpha=0.7)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(ylabel, fontsize=10)
            ax.yaxis.grid(True, linestyle='--', alpha=0.25)
            ax.set_axisbelow(True)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)

            finite_vals = [v for v in (train_v, test_v, ext_v) if np.isfinite(v)]
            if finite_vals:
                lo = min(min(finite_vals), ideal)
                hi = max(max(finite_vals), ideal)
                pad = max(0.05, 0.12 * (hi - lo if hi > lo else 1.0))
                ax.set_ylim(lo - pad, hi + pad)

            for bar, raw in zip(bars, (train_v, test_v, ext_v)[: len(bars)]):
                if not np.isfinite(raw):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (0.02 if bar.get_height() >= 0 else -0.02),
                    f'{raw:.3f}',
                    ha='center',
                    va='bottom' if bar.get_height() >= 0 else 'top',
                    fontsize=9,
                )

        fig.suptitle(title or 'Calibration metrics — Train vs Test', fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fname = self._tagged_filename('calibration_metrics', 'summary', file_tag)
        filepath = os.path.join(output_folder, fname)
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def draw_model_calibration_metric_comparison_on_figure(
        self,
        fig,
        model_df: pd.DataFrame,
        model_name: str,
        *,
        metric_name: str = 'Mean Calibration',
        ideal: float = 1.0,
        include_external: bool = True,
        train_color: Optional[str] = None,
        test_color: Optional[str] = None,
        external_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'upper right',
        show_values: bool = False,
        show_ci: bool = True,
        horizon_label: Optional[str] = None,
        splits: Optional[Sequence[str]] = None,
        y_axis_from_zero: bool = False,
    ) -> bool:
        """Grouped split bars across pipeline rows for one calibration metric."""
        wanted = [
            str(s).strip().title()
            for s in (splits or ('Train', 'Test'))
            if str(s).strip()
        ]
        if not wanted:
            wanted = ['Train', 'Test']
        auto_external = splits is None and include_external
        if auto_external and 'External' not in wanted:
            wanted = list(wanted) + ['External']

        labels: List[str] = []
        train_vals: List[float] = []
        test_vals: List[float] = []
        ext_vals: List[float] = []
        train_cis: List[Optional[Tuple[float, float]]] = []
        test_cis: List[Optional[Tuple[float, float]]] = []
        ext_cis: List[Optional[Tuple[float, float]]] = []
        has_external = False
        ci_metric = (
            f'{metric_name} {horizon_label}'.strip()
            if horizon_label else metric_name
        )

        for _, row in model_df.iterrows():
            tr = self.calibration_metric_from_row(
                row, metric_name, 'Train', horizon_label=horizon_label,
            )
            te = self.calibration_metric_from_row(
                row, metric_name, 'Test', horizon_label=horizon_label,
            )
            ex = self.calibration_metric_from_row(
                row, metric_name, 'External', horizon_label=horizon_label,
            )
            if not any((
                'Train' in wanted and np.isfinite(tr),
                'Test' in wanted and np.isfinite(te),
                'External' in wanted and np.isfinite(ex),
            )):
                continue
            labels.append(self._pipeline_combo_label(row))
            train_vals.append(tr if np.isfinite(tr) else float('nan'))
            test_vals.append(te if np.isfinite(te) else float('nan'))
            train_cis.append(
                self.bootstrap_ci_bounds_or_none(row, ci_metric, 'Train')
                if np.isfinite(tr) else None
            )
            test_cis.append(
                self.bootstrap_ci_bounds_or_none(row, ci_metric, 'Test')
                if np.isfinite(te) else None
            )
            if 'External' in wanted and np.isfinite(ex):
                has_external = True
                ext_vals.append(float(ex))
                ext_cis.append(self.bootstrap_ci_bounds_or_none(row, ci_metric, 'External'))
            else:
                ext_vals.append(float('nan'))
                ext_cis.append(None)

        if 'External' in wanted and not has_external:
            wanted = [s for s in wanted if s != 'External']

        fig.clear()
        ax = fig.add_subplot(111)
        if not labels:
            ax.text(
                0.5, 0.5,
                f'No {metric_name} values found for this model in Final_Results.csv',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return False

        train_fill = train_color or C_INDEX_TRAIN_COLOR
        test_fill = test_color or C_INDEX_TEST_COLOR
        ext_fill = external_color or CAL_METRIC_EXTERNAL_COLOR
        label_font = font_size or 7
        series: List[Tuple[str, str, List[float], List[Optional[Tuple[float, float]]]]] = []
        if 'Train' in wanted:
            series.append(('Train', train_fill, train_vals, train_cis))
        if 'Test' in wanted:
            series.append(('Test', test_fill, test_vals, test_cis))
        if 'External' in wanted and has_external:
            series.append(('External', ext_fill, ext_vals, ext_cis))
        if not series:
            ax.text(
                0.5, 0.5,
                f'No {metric_name} values for the selected Results to display split',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return False

        n = len(labels)
        x = np.arange(n)
        n_series = len(series)
        offsets, bar_w, xlim = self._grouped_bar_layout(n, n_series)

        all_bars = []
        all_vals = []
        drew_ci = False
        ci_hi_candidates: List[float] = []
        ci_lo_candidates: List[float] = []
        for offset, (name, color, vals, cis) in zip(offsets, series):
            yerr = None
            if show_ci:
                yerr = ci_error_matrix(vals, list(cis))
            bars = ax.bar(
                x + offset, vals, bar_w, label=name,
                color=color, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                **({'yerr': yerr, 'error_kw': dict(BOOTSTRAP_CI_ERROR_KW)}
                   if yerr is not None else {}),
            )
            all_bars.append(bars)
            all_vals.append(vals)
            if yerr is not None:
                drew_ci = True
                for bound in cis:
                    if bound is not None and np.isfinite(bound[1]):
                        ci_hi_candidates.append(float(bound[1]))
                    if bound is not None and np.isfinite(bound[0]):
                        ci_lo_candidates.append(float(bound[0]))

        if xlim is not None:
            ax.set_xlim(*xlim)
        ax.axhline(ideal, color=_ref_line_color(), linestyle='--', linewidth=1.1, alpha=0.7,
                   label=f'Ideal ({ideal:g})')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=label_font)
        ax.set_ylabel(metric_name)
        horizon_suffix = f' — {horizon_label}' if horizon_label else ' — Average'
        split_suffix = ''
        if n_series == 1:
            split_suffix = f' ({series[0][0].lower()})'
        ax.set_title(f'{model_name} — {metric_name}{horizon_suffix}{split_suffix}', fontsize=11)
        ax.yaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

        finite_all = [
            v for series_vals in all_vals for v in series_vals
            if np.isfinite(v)
        ]
        if finite_all:
            hi = max(max(finite_all), ideal)
            if ci_hi_candidates:
                hi = max(hi, max(ci_hi_candidates))
            pad = max(0.05, 0.12 * (hi if hi > 0 else 1.0))
            lo = min(min(finite_all), ideal, *ci_lo_candidates)
            if y_axis_from_zero and lo >= 0:
                ax.set_ylim(0.0, hi + pad)
            else:
                ax.set_ylim(lo - pad, hi + pad)
                if y_axis_from_zero:
                    ax.axhline(0.0, color=_ref_line_color(), linewidth=0.8, alpha=0.6)

        if show_values:
            for bars, vals in zip(all_bars, all_vals):
                for bar, val in zip(bars, vals):
                    if not np.isfinite(val) or abs(val) < 1e-12:
                        continue
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f'{val:.2f}',
                        ha='center',
                        va='bottom' if bar.get_height() >= 0 else 'top',
                        fontsize=max(6, label_font - 1),
                    )

        self._legend_with_bootstrap_ci(
            ax, loc=legend_loc, fontsize=max(7, label_font), drew_ci=drew_ci,
        )
        bottom = self._c_index_bar_bottom_margin(labels)
        fig.subplots_adjust(bottom=bottom, top=0.88)
        return True

    @staticmethod
    def _horizon_labels_from_metrics(
        metrics: Dict[str, Any],
        split: str,
        prefixes: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Discover short horizon labels (1y, 30d, ...) from metric dict / CSV row keys."""
        import re

        if prefixes is None:
            prefixes = tuple(spec[0] for spec in CALIBRATION_METRIC_PLOT_SPECS)
        found: List[str] = []
        seen = set()
        split_t = (split or 'Test').strip().title()
        # Keep only compact horizon tokens, never CI / overall columns.
        horizon_re = re.compile(r'^(\d+(?:\.\d+)?d|\d+y)$', re.IGNORECASE)
        for key in metrics.keys():
            key_s = str(key)
            for prefix in prefixes:
                bare = f'{prefix} '
                if not key_s.startswith(bare):
                    continue
                rest = key_s[len(bare):]
                if ' | ' in rest:
                    lb, sp = rest.split(' | ', 1)
                    if sp.strip().title() != split_t:
                        continue
                    label = lb.strip()
                else:
                    label = rest.strip()
                if not label or label.startswith('|'):
                    continue
                if not horizon_re.match(label):
                    continue
                if label not in seen:
                    seen.add(label)
                    found.append(label)

        def _horizon_sort_key(lb: str):
            m = horizon_re.match(lb)
            if not m:
                return (2, 0.0, lb)
            token = m.group(1)
            unit = token[-1].lower()
            try:
                n = float(token[:-1])
            except ValueError:
                return (2, 0.0, lb)
            days = n * 365.0 if unit == 'y' else n
            return (0, days, lb)

        return sorted(found, key=_horizon_sort_key)

    @staticmethod
    def _horizon_label_to_days(label: str) -> float:
        """Calendar days for compact horizon tokens such as ``30d`` or ``1y``."""
        import re

        token = str(label or '').strip()
        match = re.match(r'^(\d+(?:\.\d+)?)([dy])$', token, re.IGNORECASE)
        if not match:
            return float('nan')
        amount = float(match.group(1))
        return amount * 365.0 if match.group(2).lower() == 'y' else amount

    @staticmethod
    def _horizon_x_days(labels: Sequence[str]) -> np.ndarray:
        """Numeric evaluation horizons (days) aligned with ``labels``."""
        return np.asarray(
            [SurvivalPlots._horizon_label_to_days(lb) for lb in labels],
            dtype=float,
        )

    @staticmethod
    def _set_horizon_day_xlim(ax, x_days: Sequence[float]) -> None:
        x = np.asarray(x_days, dtype=float).ravel()
        if x.size == 0:
            return
        if x.size == 1:
            pad = max(1.0, abs(float(x[0])) * 0.05)
            ax.set_xlim(float(x[0]) - pad, float(x[0]) + pad)
            return
        span = float(x[-1] - x[0])
        x_sorted = np.sort(x)
        gaps = np.diff(x_sorted)
        positive = gaps[gaps > 0]
        base = float(np.min(positive)) if positive.size else span
        # At least enough to clear the outermost dodged point (see
        # _horizon_dodge_offsets_days), not just a fraction of the total span.
        pad = max(1.0, span * 0.02, base * 0.1)
        ax.set_xlim(float(x[0]) - pad, float(x[-1]) + pad)

    @staticmethod
    def _calibration_horizon_ylim(
        ax,
        metric_key: str,
        ideal: float,
        series_ys: Sequence[Sequence[float]],
        series_bounds: Optional[
            Sequence[Sequence[Optional[Tuple[float, float]]]]
        ] = None,
    ) -> None:
        """
        Floor at 0 for Calibration-by-horizon panels, lowered (with a zero line)
        when a value or CI bound is negative, e.g. an inverted Calibration Slope.

        Matplotlib autoscale alone zooms Calibration Slope into about [0.92, 1.06]
        when points sit near 1 and CIs are modest, which makes whiskers look
        broken. ICI stays non-negative on the display axis.
        """
        vals: List[float] = []
        try:
            ideal_f = float(ideal)
        except (TypeError, ValueError):
            ideal_f = float('nan')
        if np.isfinite(ideal_f):
            vals.append(ideal_f)
        for ys in series_ys or ():
            for y in ys:
                try:
                    yf = float(y)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(yf):
                    vals.append(yf)
        if series_bounds:
            for bounds in series_bounds:
                for bound in bounds or ():
                    if bound is None:
                        continue
                    for edge in bound[:2]:
                        try:
                            bf = float(edge)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(bf):
                            vals.append(bf)
        if not vals:
            return
        hi = float(max(vals))
        key = str(metric_key).strip()
        lo = 0.0 if key == 'Integrated Calibration Index' else min(0.0, float(min(vals)))
        if key == 'Integrated Calibration Index':
            hi = max(hi, 0.05)
        else:
            # Mean Calibration / Calibration Slope (ideally close to 1)
            hi = max(hi, ideal_f if np.isfinite(ideal_f) else 1.0, 1.0)
        pad = max(0.02, 0.08 * (hi - lo if hi > lo else 1.0))
        if lo < 0:
            ax.axhline(0.0, color=_ref_line_color(), linewidth=0.8, alpha=0.6)
            ax.set_ylim(lo - pad, hi + pad)
        else:
            ax.set_ylim(lo, hi + pad)

    @staticmethod
    def _horizon_dodge_offsets_days(
        n_series: int,
        x_days: Sequence[float],
        *,
        max_frac: float = 0.14,
    ) -> List[float]:
        """Symmetric x dodge in days so overlaid series at one horizon separate."""
        n = max(1, int(n_series))
        if n == 1:
            return [0.0]
        x = np.sort(np.asarray(x_days, dtype=float).ravel())
        if x.size >= 2:
            gaps = np.diff(x)
            positive = gaps[gaps > 0]
            base = float(np.min(positive)) if positive.size else float(x[-1] - x[0])
        elif x.size == 1:
            base = max(1.0, abs(float(x[0])) * 0.05)
        else:
            base = 1.0
        total = max(base * max_frac, 1.0 if base >= 1.0 else base * max_frac)
        step = total / max(1, n - 1)
        start = -0.5 * total
        return [start + i * step for i in range(n)]

    def draw_calibration_horizon_profile_on_figure(
        self,
        fig,
        metrics: Dict[str, Any],
        *,
        split: str = 'Test',
        title: Optional[str] = None,
        line_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'upper right',
        show_values: bool = False,
        connect_points: bool = True,
        show_ci: bool = True,
    ) -> bool:
        """Draw Mean Cal / Slope / ICI vs evaluation horizons on an existing figure."""
        split = (split or 'Test').strip().title()
        labels = self._horizon_labels_from_metrics(metrics, split)
        if not labels:
            try:
                from survival_config import DEFAULT_EVAL_TIME_LABELS
                labels = list(DEFAULT_EVAL_TIME_LABELS)
            except ImportError:
                labels = ['1y', '2y', '3y', '4y', '5y']

        series = []
        for metric_key, ideal, ylabel, stem in CALIBRATION_METRIC_PLOT_SPECS:
            ys = []
            for lb in labels:
                val = metrics.get(f'{metric_key} {lb}', float('nan'))
                if not np.isfinite(val) if isinstance(val, (int, float)) else True:
                    try:
                        val = float(metrics.get(f'{metric_key} {lb} | {split}', float('nan')))
                    except (TypeError, ValueError):
                        val = float('nan')
                else:
                    try:
                        val = float(val)
                    except (TypeError, ValueError):
                        val = float('nan')
                ys.append(val if np.isfinite(val) else np.nan)
            if any(np.isfinite(y) for y in ys):
                series.append((ylabel, ideal, ys, stem, metric_key))

        fig.clear()
        if not series:
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                f'No per-horizon calibration metrics found for {split}',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return False

        n = len(series)
        axes = fig.subplots(1, n, squeeze=False)[0]
        x = self._horizon_x_days(labels)
        color = line_color or '#6c5ce7'
        label_font = int(font_size) if font_size is not None else 9
        tick_font = max(8, label_font)
        for ax, (ylabel, ideal, ys, _stem, metric_key) in zip(axes, series):
            line, = ax.plot(
                x, ys, marker='o', color=color,
                linestyle='-' if connect_points else 'None',
                linewidth=2.0 if connect_points else 0,
                label=f'{split} values',
            )
            bounds = self._horizon_ci_bounds_for_split(metrics, metric_key, split, labels)
            drew_ci = bool(show_ci) and self._errorbar_horizon_ci(
                ax, x, ys, bounds, color=line.get_color(),
            )
            ax.axhline(
                ideal, color=_ref_line_color(), linestyle='--', linewidth=1.0, alpha=0.7,
                label=f'Ideal ({ideal:g})',
            )
            ax.set_xticks(x)
            self._apply_horizon_xticklabels(
                ax, labels, x_days=x, tick_font=tick_font, fig=fig, n_panels=n,
            )
            self._set_horizon_day_xlim(ax, x)
            self._calibration_horizon_ylim(
                ax,
                metric_key,
                ideal,
                [ys],
                [bounds if show_ci else [None] * len(ys)],
            )
            ax.set_ylabel(ylabel, fontsize=label_font)
            ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL, fontsize=label_font)
            ax.set_title(f'{ylabel} ({split})', fontsize=max(9, label_font))
            ax.tick_params(axis='y', labelsize=max(7, label_font - 1))
            ax.yaxis.grid(True, linestyle='--', alpha=0.25)
            ax.set_axisbelow(True)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            if show_values:
                for xi, yi, bound in zip(x, ys, bounds):
                    if not np.isfinite(yi):
                        continue
                    y_ann = float(yi)
                    if show_ci and bound is not None and np.isfinite(bound[1]):
                        y_ann = max(y_ann, float(bound[1]))
                    ax.annotate(
                        f'{yi:.3g}',
                        (xi, y_ann),
                        textcoords='offset points',
                        xytext=(0, 6),
                        ha='center',
                        va='bottom',
                        fontsize=max(6, label_font - 1),
                        color=_annotation_color(),
                    )
            self._legend_with_bootstrap_ci(
                ax,
                loc=legend_loc or 'upper right',
                fontsize=max(6, label_font - 1),
                drew_ci=drew_ci,
            )

        fig.suptitle(
            title or f'Calibration metrics by horizon ({split})',
            fontsize=max(10, label_font + 1),
        )
        bottom = 0.14 if len(labels) > 6 else 0.06
        fig.tight_layout(rect=[0, bottom, 1, 0.92])
        apply_survival_figure_theme(fig)
        return True

    _COMPARE_SPLIT_STYLE = {
        'Train': {'linestyle': '--', 'marker': 's'},
        'Test': {'linestyle': '-', 'marker': 'o'},
        'External': {'linestyle': '-.', 'marker': 'D'},
    }

    def draw_calibration_horizon_compare_on_figure(
        self,
        fig,
        combo_rows: Sequence[Tuple[str, Dict[str, Any]]],
        *,
        splits: Sequence[str] = ('Test',),
        colors_by_split: Optional[Dict[str, Sequence]] = None,
        title: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'upper right',
        show_values: bool = False,
        footnote: Optional[str] = None,
        connect_points: bool = True,
        show_ci: bool = True,
        pipeline_styles: Optional[Sequence[dict]] = None,
    ) -> bool:
        """Overlay Mean Cal / Slope / ICI vs horizon; splits share one panel per metric."""
        split_names = [str(s).strip().title() for s in (splits or ()) if str(s).strip()]
        if not split_names:
            split_names = ['Test']
        rows = [
            (str(label), metrics)
            for label, metrics in (combo_rows or [])
            if isinstance(metrics, dict)
        ]
        prefixes = tuple(spec[0] for spec in CALIBRATION_METRIC_PLOT_SPECS)
        labels = self._union_horizon_labels(
            [metrics for _lb, metrics in rows], split_names, prefixes,
        )
        metric_series = []
        for metric_key, ideal, ylabel, stem in CALIBRATION_METRIC_PLOT_SPECS:
            has_any = False
            for _label, metrics in rows:
                for split in split_names:
                    ys = self._calibration_metric_values_for_split(
                        metrics, metric_key, split, labels,
                    )
                    if any(np.isfinite(y) for y in ys):
                        has_any = True
                        break
                if has_any:
                    break
            if has_any:
                metric_series.append((metric_key, ideal, ylabel, stem))

        empty_msg = 'No per-horizon calibration metrics for selected pipelines.'
        fig.clear()
        if not rows or not metric_series:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return False

        n_cols = len(metric_series)
        axes = fig.subplots(1, n_cols, squeeze=False)[0]
        label_font = int(font_size) if font_size is not None else 9
        tick_font = max(8, label_font)
        x = self._horizon_x_days(labels)
        multi_split = len(split_names) > 1
        n_series = max(1, len(rows) * len(split_names))
        has_ci = False
        for split in split_names:
            for _label, metrics in rows:
                for metric_key, _ideal, _ylabel, _stem in metric_series:
                    bounds = self._horizon_ci_bounds_for_split(
                        metrics, metric_key, split, labels,
                    )
                    if any(b is not None for b in bounds):
                        has_ci = True
                        break
                if has_ci:
                    break
            if has_ci:
                break
        # Always dodge, even without CI, so same-horizon points don't overlap.
        offsets = self._horizon_dodge_offsets_days(n_series, x)
        crowded = bool(has_ci and show_ci) and n_series > 8
        any_line = False
        any_ci = False
        for col_i, (metric_key, ideal, ylabel, _stem) in enumerate(metric_series):
            ax = axes[col_i]
            panel_ci = False
            panel_ys: List[Sequence[float]] = []
            panel_bounds: List[Sequence[Optional[Tuple[float, float]]]] = []
            for s_i, split in enumerate(split_names):
                split_colors = list((colors_by_split or {}).get(split) or [])
                style = self._COMPARE_SPLIT_STYLE.get(
                    split, {'linestyle': '-', 'marker': 'o'},
                )
                for p_idx, (combo_label, metrics) in enumerate(rows):
                    ys = np.asarray(
                        self._calibration_metric_values_for_split(
                            metrics, metric_key, split, labels,
                        ),
                        dtype=float,
                    )
                    if not np.isfinite(ys).any():
                        continue
                    color = (
                        split_colors[p_idx]
                        if p_idx < len(split_colors)
                        else None
                    )
                    series_label = (
                        f'{combo_label} {split}' if multi_split else combo_label
                    )
                    dodge = offsets[s_i * len(rows) + p_idx]
                    xd = x.astype(float) + dodge
                    pstyle = {}
                    if pipeline_styles and p_idx < len(pipeline_styles) and pipeline_styles[p_idx]:
                        pstyle = pipeline_styles[p_idx]
                    line_color = pstyle.get('color', color)
                    line_alpha = float(pstyle.get('alpha', 0.95))
                    line_width = float(pstyle.get('linewidth', 1.8 if connect_points else 0))
                    line_z = float(pstyle.get('zorder', 3))
                    marker_size = 4.5 if pstyle.get('pale') else 6
                    line, = ax.plot(
                        xd, ys,
                        marker=style['marker'],
                        linestyle=style['linestyle'] if connect_points else 'None',
                        linewidth=line_width if connect_points else 0,
                        markersize=marker_size,
                        color=line_color,
                        alpha=line_alpha,
                        zorder=line_z,
                        label=series_label,
                    )
                    bounds = self._horizon_ci_bounds_for_split(
                        metrics, metric_key, split, labels,
                    )
                    panel_ys.append(ys)
                    panel_bounds.append(bounds if show_ci else [None] * len(ys))
                    if show_ci and self._errorbar_horizon_ci(
                        ax, x, ys, bounds,
                        color=line.get_color(), dodge=dodge, crowded=crowded,
                    ):
                        panel_ci = True
                        any_ci = True
                    any_line = True
                    if self._horizon_value_labels_enabled(show_values, pstyle):
                        for xi, yi, bound in zip(xd, ys, bounds):
                            if not np.isfinite(yi):
                                continue
                            y_ann = float(yi)
                            if show_ci and bound is not None and np.isfinite(bound[1]):
                                y_ann = max(y_ann, float(bound[1]))
                            ax.annotate(
                                f'{yi:.3g}',
                                (xi, y_ann),
                                textcoords='offset points',
                                xytext=(0, 5),
                                ha='center',
                                va='bottom',
                                fontsize=max(6, label_font - 2),
                                color=line.get_color() or _annotation_color(),
                            )
            ax.axhline(
                ideal, color=_ref_line_color(), linestyle=':', linewidth=1.0, alpha=0.7,
                label=f'Ideal ({ideal:g})',
            )
            ax.set_xticks(x)
            self._apply_horizon_xticklabels(
                ax, labels, x_days=x, tick_font=tick_font, fig=fig, n_panels=n_cols,
            )
            self._set_horizon_day_xlim(ax, x)
            self._calibration_horizon_ylim(ax, metric_key, ideal, panel_ys, panel_bounds)
            ax.set_ylabel(ylabel, fontsize=label_font)
            ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL, fontsize=label_font)
            ax.set_title(ylabel, fontsize=max(9, label_font))
            ax.tick_params(axis='y', labelsize=max(7, label_font - 1))
            ax.yaxis.grid(True, linestyle='--', alpha=0.25)
            ax.set_axisbelow(True)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            if col_i == n_cols - 1:
                self._legend_with_bootstrap_ci(
                    ax,
                    loc=legend_loc or 'upper right',
                    fontsize=max(6, label_font - 1),
                    drew_ci=panel_ci or any_ci,
                )

        if not any_line:
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return False

        fig.suptitle(
            title or 'Calibration metrics by horizon (selected pipelines)',
            fontsize=max(10, label_font + 1),
        )
        bottom = 0.10 if footnote else 0.02
        if len(labels) > 6:
            bottom = max(bottom, 0.14)
        if footnote:
            fig.text(
                0.5, 0.01, footnote,
                ha='center', va='bottom',
                fontsize=max(6, label_font - 1),
                color=_muted_text_color(), wrap=True,
            )
        fig.tight_layout(rect=[0, bottom, 1, 0.92])
        apply_survival_figure_theme(fig)
        return True

    @staticmethod
    def _td_auc_values_for_split(
        metrics: Dict[str, Any],
        split: str,
        labels: Sequence[str],
    ) -> List[float]:
        split_t = (split or 'Test').strip().title()
        ys: List[float] = []
        for lb in labels:
            raw = metrics.get(f'AUC {lb} | {split_t}')
            if raw in (None, ''):
                raw = metrics.get(f'AUC {lb} {split_t}')
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = float('nan')
            ys.append(val if np.isfinite(val) else float('nan'))
        return ys

    @staticmethod
    def _calibration_metric_values_for_split(
        metrics: Dict[str, Any],
        metric_key: str,
        split: str,
        labels: Sequence[str],
    ) -> List[float]:
        split_t = (split or 'Test').strip().title()
        ys: List[float] = []
        for lb in labels:
            raw = metrics.get(f'{metric_key} {lb} | {split_t}')
            if raw in (None, ''):
                raw = metrics.get(f'{metric_key} {lb} {split_t}')
            if raw in (None, ''):
                raw = metrics.get(f'{metric_key} {lb}')
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = float('nan')
            ys.append(val if np.isfinite(val) else float('nan'))
        return ys

    @classmethod
    def _horizon_ci_bounds_for_split(
        cls,
        metrics: Dict[str, Any],
        metric_name: str,
        split: str,
        labels: Sequence[str],
    ) -> List[Optional[Tuple[float, float]]]:
        """Per-horizon bootstrap ``(low, high)`` or ``None`` when that CI is missing."""
        prefix = str(metric_name).strip()
        return [
            cls.bootstrap_ci_bounds_or_none(metrics, f'{prefix} {lb}', split)
            for lb in labels
        ]

    @staticmethod
    def _horizon_value_labels_enabled(show_values: bool, pstyle: Optional[dict] = None) -> bool:
        """When pale-other-curves focuses one combo, value labels follow that selection."""
        return bool(show_values) and not bool((pstyle or {}).get('pale'))

    @staticmethod
    def _horizon_dodge_offsets(
        n_series: int, *, max_span: float = 0.64) -> List[float]:
        """Symmetric x offsets so several series at the same year do not overlap."""
        n = max(1, int(n_series))
        if n == 1:
            return [0.0]
        step = min(0.16, max_span / float(n - 1))
        span = step * (n - 1)
        start = -0.5 * span
        return [start + i * step for i in range(n)]

    @staticmethod
    def _errorbar_horizon_ci(
        ax,
        x,
        ys: Sequence[float],
        bounds: Optional[Sequence[Optional[Tuple[float, float]]]],
        *,
        color: Optional[str] = None,
        dodge: float = 0.0,
        crowded: bool = False,
    ) -> bool:
        """Draw vertical 95% CI whiskers at each finite horizon point. Returns True if any drawn."""
        if not bounds:
            return False
        xs: List[float] = []
        yv: List[float] = []
        lo_err: List[float] = []
        hi_err: List[float] = []
        for xi, yi, bound in zip(x, ys, bounds):
            if bound is None:
                continue
            try:
                yf = float(yi)
            except (TypeError, ValueError):
                continue
            errs = asymmetric_ci_errors(yf, bound[0], bound[1])
            if errs is None:
                continue
            xs.append(float(xi) + float(dodge))
            yv.append(yf)
            lo_err.append(errs[0])
            hi_err.append(errs[1])
        if not xs:
            return False
        cap = 2.2 if crowded else 3.0
        ewidth = 0.85 if crowded else 1.05
        ax.errorbar(
            xs, yv,
            yerr=np.vstack([lo_err, hi_err]),
            fmt='none',
            ecolor=color or BOOTSTRAP_CI_ERROR_KW['ecolor'],
            capsize=cap,
            elinewidth=ewidth,
            capthick=max(0.8, ewidth),
            alpha=float(BOOTSTRAP_CI_ERROR_KW.get('alpha', 0.85)),
            zorder=3,
        )
        return True

    @staticmethod
    def _legend_with_bootstrap_ci(ax, *, loc: str, fontsize: int, drew_ci: bool) -> None:
        try:
            handles, labels = ax.get_legend_handles_labels()
        except Exception:
            handles, labels = [], []
        if drew_ci and BOOTSTRAP_CI_LEGEND_LABEL not in labels:
            handles = list(handles) + [bootstrap_ci_legend_handle()]
            labels = list(labels) + [BOOTSTRAP_CI_LEGEND_LABEL]
        if not handles:
            return
        try:
            ax.legend(handles, labels, loc=loc, fontsize=fontsize)
        except Exception:
            pass

    @staticmethod
    def _td_auc_ylim_from_series(
        ys_list: Sequence[Sequence[float]],
        bounds_list: Sequence[Sequence[Optional[Tuple[float, float]]]],
    ) -> Tuple[float, float]:
        """Keep AUC in a readable band; expand down to 0 if a value or CI drops below 0.45."""
        lo = 0.45
        for ys, bounds in zip(ys_list, bounds_list):
            bound_iter = list(bounds) if bounds is not None else []
            for i, yi in enumerate(ys):
                try:
                    yf = float(yi)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(yf):
                    lo = min(lo, yf)
                if i < len(bound_iter) and bound_iter[i] is not None:
                    b_lo = bound_iter[i][0]
                    if np.isfinite(b_lo):
                        lo = min(lo, float(b_lo))
        if lo >= 0.45:
            return 0.45, 1.05
        return max(0.0, lo - 0.03), 1.05

    def _union_horizon_labels(
        self,
        metrics_list: Sequence[Dict[str, Any]],
        splits: Sequence[str],
        prefixes: Sequence[str],
    ) -> List[str]:
        found: List[str] = []
        seen = set()
        split_names = [str(s).strip().title() for s in (splits or ()) if str(s).strip()]
        if not split_names:
            split_names = ['Test']
        for metrics in metrics_list:
            if not isinstance(metrics, dict):
                continue
            for split in split_names:
                for lb in self._horizon_labels_from_metrics(
                    metrics, split, prefixes=prefixes,
                ):
                    if lb not in seen:
                        seen.add(lb)
                        found.append(lb)
        if not found:
            try:
                from survival_config import DEFAULT_EVAL_TIME_LABELS
                return list(DEFAULT_EVAL_TIME_LABELS)
            except ImportError:
                return ['1y', '2y', '3y', '4y', '5y']
        dummy_split = split_names[0]
        dummy = {
            f'{prefixes[0]} {lb} | {dummy_split}': 0.0 for lb in found
        }
        return self._horizon_labels_from_metrics(
            dummy, dummy_split, prefixes=(prefixes[0],),
        )

    def draw_td_auc_horizon_profile_on_figure(
        self,
        fig,
        metrics: Dict[str, Any],
        *,
        split: str = 'Test',
        title: Optional[str] = None,
        line_color: Optional[str] = None,
        train_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        show_values: bool = False,
        connect_points: bool = True,
        show_ci: bool = True,
    ) -> bool:
        """td-AUC vs user evaluation horizons (sksurv cumulative/dynamic AUC)."""
        split_raw = (split or 'Test').strip()
        overlay = split_raw.lower() in ('both', 'train_test')
        split = split_raw.title() if not overlay else 'Test'
        labels = self._horizon_labels_from_metrics(
            metrics, 'Test' if overlay else split, prefixes=('AUC',),
        )
        if not labels:
            labels = self._horizon_labels_from_metrics(
                metrics, 'Train' if overlay else split, prefixes=('AUC',),
            )
        if not labels:
            labels = self._horizon_labels_from_metrics(metrics, split)
        if not labels:
            try:
                from survival_config import DEFAULT_EVAL_TIME_LABELS
                labels = list(DEFAULT_EVAL_TIME_LABELS)
            except ImportError:
                labels = ['1y', '2y', '3y', '4y', '5y']

        series = (
            [('Train', train_color or '#74b9ff'), ('Test', line_color or '#0984e3')]
            if overlay else
            [(split, line_color or '#0984e3')]
        )
        plotted = []
        for name, color in series:
            ys = np.asarray(self._td_auc_values_for_split(metrics, name, labels), dtype=float)
            plotted.append((name, color, ys))
        fig.clear()
        ax = fig.add_subplot(111)
        if not any(np.isfinite(ys).any() for _n, _c, ys in plotted):
            label = 'train & test' if overlay else split
            ax.text(
                0.5, 0.5,
                f'No time-dependent AUC values found for {label}.\n'
                'Run search with scikit-survival so AUC {{horizon}} columns are filled.',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return False

        label_font = int(font_size) if font_size is not None else 9
        tick_font = max(8, label_font)
        x = self._horizon_x_days(labels)
        n_drawn = sum(1 for _n, _c, ys in plotted if np.isfinite(ys).any())
        has_ci = False
        for name, _color, ys in plotted:
            if not np.isfinite(ys).any():
                continue
            bounds = self._horizon_ci_bounds_for_split(metrics, 'AUC', name, labels)
            if any(b is not None for b in bounds):
                has_ci = True
                break
        offsets = self._horizon_dodge_offsets_days(
            n_drawn if (overlay and has_ci and show_ci) else 1, x,
        )
        dodge_i = 0
        drew_ci = False
        ylim_ys: List[Sequence[float]] = []
        ylim_bounds: List[Sequence[Optional[Tuple[float, float]]]] = []
        for name, color, ys in plotted:
            if not np.isfinite(ys).any():
                continue
            dodge = offsets[min(dodge_i, len(offsets) - 1)]
            dodge_i += 1
            xd = x.astype(float) + dodge
            line, = ax.plot(
                xd, ys, marker='o', markersize=7, color=color,
                linestyle='-' if connect_points else 'None',
                linewidth=2.0 if connect_points else 0,
                label=f'{name} td-AUC',
            )
            bounds = self._horizon_ci_bounds_for_split(metrics, 'AUC', name, labels)
            if show_ci and self._errorbar_horizon_ci(
                ax, x, ys, bounds, color=line.get_color(), dodge=dodge,
            ):
                drew_ci = True
            ylim_ys.append(ys)
            ylim_bounds.append(bounds if show_ci else [None] * len(bounds))
            finite = ys[np.isfinite(ys)]
            mean_auc = float(np.mean(finite)) if finite.size else float('nan')
            if np.isfinite(mean_auc) and not overlay:
                ax.axhline(
                    mean_auc, color=line.get_color(), linestyle='--', linewidth=1.2, alpha=0.85,
                    label=f'Mean td-AUC ({mean_auc:.3f})',
                )
        if overlay:
            means = []
            for _name, color, ys in plotted:
                finite = ys[np.isfinite(ys)]
                if finite.size:
                    means.append((color, float(np.mean(finite))))
            if len(means) == 1:
                color, mean_auc = means[0]
                ax.axhline(
                    mean_auc, color=color, linestyle='--', linewidth=1.2, alpha=0.85,
                    label=f'Mean td-AUC ({mean_auc:.3f})',
                )
        ax.axhline(
            0.5, color=_ref_line_color(), linestyle=':', linewidth=1.0, alpha=0.7,
            label='Chance (0.5)',
        )
        ax.set_xticks(x)
        self._apply_horizon_xticklabels(ax, labels, x_days=x, tick_font=tick_font)
        self._set_horizon_day_xlim(ax, x)
        ax.set_ylabel('Time-dependent AUC', fontsize=label_font)
        ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL, fontsize=label_font)
        ax.set_ylim(*self._td_auc_ylim_from_series(ylim_ys, ylim_bounds))
        ax.set_title(
            title or (
                'Time-dependent AUC vs time (train & test)'
                if overlay else f'Time-dependent AUC vs time ({split})'
            ),
            fontsize=max(10, label_font + 1),
        )
        ax.yaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis='y', labelsize=max(7, label_font - 1))
        if show_values:
            dodge_i = 0
            for _name, color, ys in plotted:
                if not np.isfinite(ys).any():
                    continue
                dodge = offsets[min(dodge_i, len(offsets) - 1)]
                dodge_i += 1
                bounds = self._horizon_ci_bounds_for_split(metrics, 'AUC', _name, labels)
                for xi, yi, bound in zip(x.astype(float) + dodge, ys, bounds):
                    if not np.isfinite(yi):
                        continue
                    y_ann = float(yi)
                    if show_ci and bound is not None and np.isfinite(bound[1]):
                        y_ann = max(y_ann, float(bound[1]))
                    ax.annotate(
                        f'{yi:.3g}',
                        (xi, y_ann),
                        textcoords='offset points',
                        xytext=(0, 6),
                        ha='center',
                        va='bottom',
                        fontsize=max(6, label_font - 1),
                        color=color,
                    )
        self._legend_with_bootstrap_ci(
            ax,
            loc=legend_loc or 'best',
            fontsize=max(6, label_font - 1),
            drew_ci=drew_ci,
        )
        fig.tight_layout()
        apply_survival_figure_theme(fig)
        return True

    def draw_td_auc_horizon_compare_on_figure(
        self,
        fig,
        combo_rows: Sequence[Tuple[str, Dict[str, Any]]],
        *,
        splits: Sequence[str] = ('Test',),
        colors_by_split: Optional[Dict[str, Sequence]] = None,
        title: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        show_values: bool = False,
        footnote: Optional[str] = None,
        connect_points: bool = True,
        show_ci: bool = True,
        pipeline_styles: Optional[Sequence[dict]] = None,
    ) -> bool:
        """Overlay td-AUC vs horizon for several pipelines on one axes."""
        split_names = [str(s).strip().title() for s in (splits or ()) if str(s).strip()]
        if not split_names:
            split_names = ['Test']
        rows = [
            (str(label), metrics)
            for label, metrics in (combo_rows or [])
            if isinstance(metrics, dict)
        ]
        labels = self._union_horizon_labels(
            [metrics for _lb, metrics in rows], split_names, prefixes=('AUC',),
        )
        empty_msg = (
            'No time-dependent AUC values for selected pipelines.\n'
            'Run search with scikit-survival so AUC {horizon} columns are filled.'
        )
        fig.clear()
        # Constrained (not one-shot tight_layout) so the ylabel stays visible if
        # the dialog is later resized smaller; it recomputes on every redraw.
        fig.set_layout_engine('constrained', rect=(0, 0.10 if footnote else 0.02, 1, 1))
        ax = fig.add_subplot(111)
        if not rows:
            ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return False

        label_font = int(font_size) if font_size is not None else 9
        tick_font = max(8, label_font)
        x = self._horizon_x_days(labels)
        multi_split = len(split_names) > 1
        n_series = max(1, len(rows) * len(split_names))
        has_ci = False
        for split in split_names:
            for _label, metrics in rows:
                bounds = self._horizon_ci_bounds_for_split(metrics, 'AUC', split, labels)
                if any(b is not None for b in bounds):
                    has_ci = True
                    break
            if has_ci:
                break
        # Always dodge, even without CI, so same-horizon points don't overlap.
        offsets = self._horizon_dodge_offsets_days(n_series, x)
        crowded = bool(has_ci and show_ci) and n_series > 8
        any_line = False
        drew_ci = False
        ylim_ys: List[Sequence[float]] = []
        ylim_bounds: List[Sequence[Optional[Tuple[float, float]]]] = []
        for s_i, split in enumerate(split_names):
            split_colors = list((colors_by_split or {}).get(split) or [])
            style = self._COMPARE_SPLIT_STYLE.get(
                split, {'linestyle': '-', 'marker': 'o'},
            )
            for p_idx, (combo_label, metrics) in enumerate(rows):
                ys = np.asarray(
                    self._td_auc_values_for_split(metrics, split, labels),
                    dtype=float,
                )
                if not np.isfinite(ys).any():
                    continue
                color = split_colors[p_idx] if p_idx < len(split_colors) else None
                series_label = (
                    f'{combo_label} {split}' if multi_split else combo_label
                )
                dodge = offsets[s_i * len(rows) + p_idx]
                xd = x.astype(float) + dodge
                pstyle = {}
                if pipeline_styles and p_idx < len(pipeline_styles) and pipeline_styles[p_idx]:
                    pstyle = pipeline_styles[p_idx]
                line_color = pstyle.get('color', color)
                line_alpha = float(pstyle.get('alpha', 0.95))
                line_width = float(pstyle.get('linewidth', 1.8 if connect_points else 0))
                line_z = float(pstyle.get('zorder', 3))
                marker_size = 4.5 if pstyle.get('pale') else 6
                line, = ax.plot(
                    xd, ys,
                    marker=style['marker'],
                    linestyle=style['linestyle'] if connect_points else 'None',
                    linewidth=line_width if connect_points else 0,
                    markersize=marker_size,
                    color=line_color,
                    alpha=line_alpha,
                    zorder=line_z,
                    label=series_label,
                )
                bounds = self._horizon_ci_bounds_for_split(metrics, 'AUC', split, labels)
                if show_ci and self._errorbar_horizon_ci(
                    ax, x, ys, bounds,
                    color=line.get_color(), dodge=dodge, crowded=crowded,
                ):
                    drew_ci = True
                ylim_ys.append(ys)
                ylim_bounds.append(bounds if show_ci else [None] * len(bounds))
                any_line = True
                if self._horizon_value_labels_enabled(show_values, pstyle):
                    for xi, yi, bound in zip(xd, ys, bounds):
                        if not np.isfinite(yi):
                            continue
                        y_ann = float(yi)
                        if show_ci and bound is not None and np.isfinite(bound[1]):
                            y_ann = max(y_ann, float(bound[1]))
                        ax.annotate(
                            f'{yi:.3g}',
                            (xi, y_ann),
                            textcoords='offset points',
                            xytext=(0, 5),
                            ha='center',
                            va='bottom',
                            fontsize=max(6, label_font - 2),
                            color=line.get_color() or _annotation_color(),
                        )

        if not any_line:
            ax.text(0.5, 0.5, empty_msg, ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return False

        ax.axhline(
            0.5, color=_ref_line_color(), linestyle=':', linewidth=1.0, alpha=0.7,
            label='Chance (0.5)',
        )
        ax.set_xticks(x)
        self._apply_horizon_xticklabels(ax, labels, x_days=x, tick_font=tick_font)
        self._set_horizon_day_xlim(ax, x)
        ax.set_ylabel('Time-dependent AUC', fontsize=label_font)
        ax.set_xlabel(SURVIVAL_EVAL_HORIZON_XLABEL, fontsize=label_font)
        ax.set_ylim(*self._td_auc_ylim_from_series(ylim_ys, ylim_bounds))
        ax.yaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis='y', labelsize=max(7, label_font - 1))
        self._legend_with_bootstrap_ci(
            ax,
            loc=legend_loc or 'best',
            fontsize=max(6, label_font - 1),
            drew_ci=drew_ci,
        )

        fig.suptitle(
            title or 'Time-dependent AUC vs time (selected pipelines)',
            fontsize=max(10, label_font + 1),
        )
        if footnote:
            fig.text(
                0.5, 0.01, footnote,
                ha='center', va='bottom',
                fontsize=max(6, label_font - 1),
                color=_muted_text_color(), wrap=True,
            )
        apply_survival_figure_theme(fig)
        return True

    def plot_calibration_horizon_profile(
        self,
        metrics: Dict[str, Any],
        title: str,
        output_folder: str,
        *,
        split: str = 'Test',
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        """Line plot of Mean Cal / Slope / ICI across 1y-5y for one split."""
        self._ensure_dir(output_folder)
        fig = plt.figure(figsize=(12.0, 4.2))
        ok = self.draw_calibration_horizon_profile_on_figure(
            fig, metrics, split=split, title=title,
        )
        if not ok:
            plt.close(fig)
            return None
        fname = self._tagged_filename(
            f'calibration_horizon_profile_{split.lower()}', 'summary', file_tag,
        )
        filepath = os.path.join(output_folder, fname)
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def draw_model_c_index_comparison_on_figure(
        self,
        fig,
        model_df: pd.DataFrame,
        model_name: str,
        *,
        grouped: bool = True,
        metric: str = 'harrell',
        train_color: Optional[str] = None,
        test_color: Optional[str] = None,
        external_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'upper right',
        show_values: bool = False,
        show_ci: bool = True,
        splits: Optional[Sequence[str]] = None,
    ) -> bool:
        """Live C-index bar chart for all pipeline rows of one survival model."""
        metric = (metric or 'harrell').strip().lower()
        wanted = [
            str(s).strip().title()
            for s in (splits or ('Train', 'Test'))
            if str(s).strip()
        ]
        if not wanted:
            wanted = ['Train', 'Test']
        labels: List[str] = []
        train_vals: List[float] = []
        test_vals: List[float] = []
        ext_vals: List[float] = []
        train_cis: List[Optional[Tuple[float, float]]] = []
        test_cis: List[Optional[Tuple[float, float]]] = []
        ext_cis: List[Optional[Tuple[float, float]]] = []
        has_external = False
        metric_key = 'Uno C-index' if metric == 'uno' else 'Harrell C-index'
        reader = self.uno_c_index_from_row if metric == 'uno' else self.harrell_c_index_from_row

        for _, row in model_df.iterrows():
            train_val = reader(row, 'Train')
            test_val = reader(row, 'Test')
            ext_val = reader(row, 'External')
            if not any((
                'Train' in wanted and np.isfinite(train_val),
                'Test' in wanted and np.isfinite(test_val),
                'External' in wanted and np.isfinite(ext_val),
            )):
                continue
            labels.append(self._pipeline_combo_label(row))
            train_vals.append(train_val if np.isfinite(train_val) else float('nan'))
            test_vals.append(test_val if np.isfinite(test_val) else float('nan'))
            train_cis.append(
                self.bootstrap_ci_bounds_or_none(row, metric_key, 'Train')
                if np.isfinite(train_val) else None
            )
            test_cis.append(
                self.bootstrap_ci_bounds_or_none(row, metric_key, 'Test')
                if np.isfinite(test_val) else None
            )
            if 'External' in wanted and np.isfinite(ext_val):
                has_external = True
                ext_vals.append(float(ext_val))
                ext_cis.append(self.bootstrap_ci_bounds_or_none(row, metric_key, 'External'))
            else:
                ext_vals.append(float('nan'))
                ext_cis.append(None)

        if 'External' in wanted and not has_external:
            wanted = [s for s in wanted if s != 'External']

        fig.clear()
        ax = fig.add_subplot(111)
        if not labels:
            ax.text(
                0.5, 0.5,
                'No C-index values found for this model in Final_Results.csv',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return False

        series: List[Tuple[str, str, List[float], List[Optional[Tuple[float, float]]]]] = []
        if 'Train' in wanted:
            series.append((
                'Train', train_color or C_INDEX_TRAIN_COLOR, train_vals, train_cis,
            ))
        if 'Test' in wanted:
            series.append((
                'Test', test_color or C_INDEX_TEST_COLOR, test_vals, test_cis,
            ))
        if 'External' in wanted and has_external:
            series.append((
                'External',
                external_color or C_INDEX_EXTERNAL_COLOR,
                ext_vals,
                ext_cis,
            ))
        if not series:
            ax.text(
                0.5, 0.5,
                'No C-index values for the selected Results to display split',
                ha='center', va='center', transform=ax.transAxes,
            )
            ax.axis('off')
            return False

        metric_name = metric_key
        n = len(labels)
        x = np.arange(n)
        n_series = len(series)
        offsets, bar_w, xlim = self._grouped_bar_layout(n, n_series)

        label_font = font_size or 7
        ci_hi_candidates: List[float] = []
        drew_ci = False
        for offset, (name, color, vals, cis) in zip(offsets, series):
            yerr = None
            if show_ci:
                yerr = ci_error_matrix(vals, list(cis))
            bars = ax.bar(
                x + offset, vals, bar_w, label=name,
                color=color, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                **({'yerr': yerr, 'error_kw': dict(BOOTSTRAP_CI_ERROR_KW)}
                   if yerr is not None else {}),
            )
            if yerr is not None:
                drew_ci = True
                for bound in cis:
                    if bound is not None and np.isfinite(bound[1]):
                        ci_hi_candidates.append(float(bound[1]))
            if show_values:
                for i, (bar, raw) in enumerate(zip(bars, vals)):
                    if not np.isfinite(raw) or raw <= 0:
                        continue
                    top = raw
                    if yerr is not None:
                        top = raw + float(yerr[1, i])
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        top + 0.015,
                        f'{raw:.3f}',
                        ha='center',
                        va='bottom',
                        fontsize=max(5, label_font - 1),
                    )

        if xlim is not None:
            ax.set_xlim(*xlim)
        split_txt = ' vs '.join(s.lower() for s, *_rest in series)
        ax.set_title(f'{model_name} — {metric_name} ({split_txt})', fontsize=max(8, label_font + 1))
        ax.set_ylabel(metric_name, fontsize=label_font)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=max(6, label_font - 1))
        ax.axhline(0.5, color=_ref_line_color(), linestyle='--', linewidth=1, alpha=0.55)
        ax.yaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        ymax = 1.08
        if ci_hi_candidates:
            ymax = max(ymax, max(ci_hi_candidates) + 0.06)
        ax.set_ylim(0.0, ymax)
        handles, leg_labels = ax.get_legend_handles_labels()
        if drew_ci:
            handles = list(handles) + [bootstrap_ci_legend_handle()]
            leg_labels = list(leg_labels) + [BOOTSTRAP_CI_LEGEND_LABEL]
        ax.legend(
            handles, leg_labels,
            frameon=True, fancybox=True, framealpha=0.9,
            fontsize=label_font, loc=legend_loc,
        )
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        apply_survival_figure_theme(fig)
        return True

    def plot_time_dependent_auc_curve(
        self,
        eval_times: Sequence[float],
        metrics: Dict[str, Any],
        title: str,
        output_folder: str,
        subset: str = 'test',
        file_tag: Optional[str] = None,
    ) -> Optional[str]:
        """
        Line plot of time-dependent AUC at each evaluation horizon.

        Requires at least two finite horizons (e.g. 1y and 2y). If only one
        horizon was computed (common when max follow-up is under about 2 years),
        no curve PNG is written; the value remains in Final_Results.csv only.
        """
        from survival_metrics import _labels_for_times

        times = np.asarray(eval_times, dtype=float)
        labels = _labels_for_times(times)
        values = []
        for lbl in labels:
            key = f'AUC {lbl}'
            v = metrics.get(key, float('nan'))
            values.append(float(v) if v is not None else float('nan'))
        values = np.asarray(values, dtype=float)

        finite = np.isfinite(values)
        if not finite.any():
            self.logger.warning('No finite td-AUC values for %s', title)
            return None

        times_ok = times[finite]
        values_ok = values[finite]
        labels_ok = [labels[i] for i in range(len(labels)) if finite[i]]

        if len(times_ok) < 2:
            print(
                f'[SURVIVAL] Skipping td-AUC curve plot for {title} ({subset}): '
                f'only {len(times_ok)} horizon(s) with data '
                f'({", ".join(labels_ok)}). A curve needs at least 2 time points; '
                'extend follow-up in the data (or use duration in days) for 2y-5y.',
            )
            return None

        self._ensure_dir(output_folder)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(times_ok, values_ok, 'o-', color='#0984e3', linewidth=2, markersize=8)
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL)
        ax.set_ylabel('Time-dependent AUC')
        ax.set_ylim(0, 1.05)
        subset_label = subset.replace('_', ' ').title()
        ax.set_title(f'Time-dependent AUC ({subset_label})')
        ax.grid(True, alpha=0.3)
        for t, lbl, v in zip(times_ok, labels_ok, values_ok):
            ax.annotate(lbl, (t, v), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
        fig.tight_layout()
        filepath = os.path.join(
            output_folder, self._tagged_filename('td_auc_curve', subset, file_tag),
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def plot_risk_stratified_km(
        self,
        duration,
        event,
        risk_scores: np.ndarray,
        title: str,
        output_folder: str,
        subset: str = 'test',
        n_groups: int = 2,
        file_tag: Optional[str] = None,
        risk_threshold: Optional[float] = None,
    ) -> Optional[str]:
        """Kaplan-Meier curves for low vs high risk (training-set median split)."""
        self._ensure_dir(output_folder)
        fig, _ax = plt.subplots(figsize=(9, 6))
        if not self.draw_risk_stratified_km_on_figure(
            fig, duration, event, risk_scores, subset=subset,
            risk_threshold=risk_threshold,
        ):
            plt.close(fig)
            return None
        if file_tag:
            self.persist_risk_km_cache(
                output_folder, file_tag, duration, event, risk_scores,
                subset=subset, risk_threshold=risk_threshold,
            )
        filepath = os.path.join(
            output_folder, self._tagged_filename('risk_group_km', subset, file_tag),
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    @classmethod
    def persist_calibration_cache(
        cls,
        output_folder: str,
        storage_id: str,
        duration_train,
        event_train,
        duration_test,
        event_test,
        survival_probs: np.ndarray,
        eval_times: Sequence[float],
        *,
        subset: str = 'test',
    ) -> Optional[str]:
        """Save arrays so Visualization can switch calibration horizons live."""
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'calibration', 'duration_train'): np.asarray(duration_train, dtype=float),
                cls._plot_cache_field_key(subset, 'calibration', 'event_train'): np.asarray(event_train, dtype=int),
                cls._plot_cache_field_key(subset, 'calibration', 'duration_test'): np.asarray(duration_test, dtype=float),
                cls._plot_cache_field_key(subset, 'calibration', 'event_test'): np.asarray(event_test, dtype=int),
                cls._plot_cache_field_key(subset, 'calibration', 'survival_probs'): np.asarray(survival_probs, dtype=float),
                cls._plot_cache_field_key(subset, 'calibration', 'eval_times'): np.asarray(eval_times, dtype=float),
            },
        )

    @classmethod
    def load_calibration_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'test',
    ) -> Optional[Dict[str, np.ndarray]]:
        fields = cls._read_plot_cache_fields(
            output_folder,
            storage_id,
            subset,
            'calibration',
            (
                'duration_train', 'event_train', 'duration_test', 'event_test',
                'survival_probs', 'eval_times',
            ),
        )
        if fields is not None:
            return fields
        legacy_path = os.path.join(
            output_folder, f'plot_cache_calibration_{subset}_{storage_id}.npz',
        )
        if not os.path.isfile(legacy_path):
            return None
        try:
            data = np.load(legacy_path)
            return {
                'duration_train': np.asarray(data['duration_train'], dtype=float),
                'event_train': np.asarray(data['event_train'], dtype=int),
                'duration_test': np.asarray(data['duration_test'], dtype=float),
                'event_test': np.asarray(data['event_test'], dtype=int),
                'survival_probs': np.asarray(data['survival_probs'], dtype=float),
                'eval_times': np.asarray(data['eval_times'], dtype=float),
            }
        except Exception as exc:
            logger.debug('Could not read calibration cache %s: %s', legacy_path, exc)
            return None

    def _calibration_bin_points(
        self,
        duration_test,
        event_test,
        pred: np.ndarray,
        horizon_time: float,
        *,
        n_bins: int = 5,
    ) -> Tuple[List[float], List[float]]:
        """
        Binned calibration at one horizon (reference grouped KM points).

        ``pred`` may be predicted S(t) or risk; values are converted to event
        risk ``p = 1 − S(t)`` when they look like survival probabilities.
        Returns (mean predicted risk, KM cumulative incidence) per quantile bin.
        """
        grouped = self._calibration_grouped(
            duration_test, event_test, pred, horizon_time, n_bins=n_bins,
        )
        if not grouped:
            return [], []
        return list(grouped['mean_pred']), list(grouped['obs'])

    def _calibration_grouped(
        self,
        duration_test,
        event_test,
        pred: np.ndarray,
        horizon_time: float,
        *,
        n_bins: int = 5,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Quantile-bin KM calibration, including 95% CI when available."""
        try:
            from survival_metrics import grouped_calibration_at_horizon
        except ImportError:
            return None

        d_te = np.asarray(duration_test, dtype=float).ravel()
        e_te = np.asarray(event_test, dtype=int).ravel()
        pred = np.clip(np.asarray(pred, dtype=float).ravel(), 0.0, 1.0)
        risk = np.clip(1.0 - pred, 0.0, 1.0)
        return grouped_calibration_at_horizon(
            d_te, e_te, risk, float(horizon_time), n_groups=int(n_bins),
        )

    def _calibration_smooth_points(
        self,
        duration_test,
        event_test,
        pred_survival: np.ndarray,
        horizon_time: float,
        *,
        min_evaluable: int = 10,
    ) -> Tuple[List[float], List[float], Optional[str]]:
        """
        Smooth calibration curve via Cox + RCS on CLL(risk) (Austin).

        Returns ``(xs, ys, skip_reason)`` on the event-risk scale. When the
        curve is unavailable, ``skip_reason`` explains why. Callers overlay
        KM bins when present and do not treat this as exclusive of binned points.
        """
        try:
            from survival_metrics import cox_rcs_calibration_curve
        except ImportError:
            return [], [], 'Cox+RCS calibrator unavailable'

        d_te = np.asarray(duration_test, dtype=float).ravel()
        e_te = np.asarray(event_test, dtype=int).ravel()
        surv = np.clip(np.asarray(pred_survival, dtype=float).ravel(), 0.0, 1.0)
        risk = np.clip(1.0 - surv, 0.0, 1.0)
        if int(np.isfinite(risk).sum()) < int(min_evaluable):
            return [], [], 'too few finite predictions at this horizon'

        curve = cox_rcs_calibration_curve(
            d_te, e_te, risk, float(horizon_time),
        )
        if curve is None:
            return [], [], 'Cox+RCS fit failed for this horizon'

        xs = np.asarray(curve['grid'], dtype=float)
        ys = np.asarray(curve['predict_grid'], dtype=float)
        ok = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[ok], ys[ok]
        if xs.size < 5:
            return [], [], 'too few finite Cox+RCS grid points'
        return list(xs), list(ys), None

    def _calibration_smooth_ci(
        self,
        duration_test,
        event_test,
        pred_survival: np.ndarray,
        horizon_time: float,
        grid: Sequence[float],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Bootstrap 95% CI for the Cox+RCS curve on *grid* (event-risk scale)."""
        try:
            from survival_metrics import bootstrap_cox_rcs_calibration_ci
        except ImportError:
            return None, None
        d_te = np.asarray(duration_test, dtype=float).ravel()
        e_te = np.asarray(event_test, dtype=int).ravel()
        surv = np.clip(np.asarray(pred_survival, dtype=float).ravel(), 0.0, 1.0)
        risk = np.clip(1.0 - surv, 0.0, 1.0)
        band = bootstrap_cox_rcs_calibration_ci(
            d_te, e_te, risk, float(horizon_time), np.asarray(grid, dtype=float),
        )
        if not band:
            return None, None
        lo = np.asarray(band['lo'], dtype=float)
        hi = np.asarray(band['hi'], dtype=float)
        if lo.size != hi.size or lo.size != len(grid):
            return None, None
        return lo, hi

    def _draw_calibration_panel(
        self,
        ax,
        duration_test,
        event_test,
        pred: np.ndarray,
        horizon_time: float,
        horizon_label: str,
        *,
        n_bins: int = 10,
        curve_mode: str = 'binned',
        color: Optional[str] = None,
        show_reference_line: bool = True,
        show_overall: bool = False,
        legend_label: Optional[str] = None,
        show_whiskers: bool = True,
        show_curve_ci: bool = False,
        show_smooth_curve: bool = True,
        alpha: float = 0.95,
        linewidth: float = 2.0,
        zorder: float = 3.0,
    ) -> None:
        """Draw KM quantile points (optional 95% CI) overlaid with a Cox+RCS curve."""
        _ = curve_mode  # kept for caller compatibility; both series are always drawn
        _ = show_overall
        color = color or self.CALIBRATION_SPLIT_COLORS.get('test', '#6c5ce7')
        alpha = float(alpha)
        linewidth = float(linewidth)
        zorder = float(zorder)
        fill_alpha = min(0.22, alpha * 0.25)
        err_alpha = min(0.85, alpha)

        d_te = np.asarray(duration_test, dtype=float).ravel()
        e_te = np.asarray(event_test, dtype=int).ravel()
        pred_s = np.clip(np.asarray(pred, dtype=float).ravel(), 0.0, 1.0)
        t = float(horizon_time)

        if show_reference_line:
            ax.plot(
                [0, 1], [0, 1], '--', color=_ref_line_color(), linewidth=1, zorder=1,
                label='Perfect calibration' if legend_label is None else None,
            )

        xs_all: List[float] = []
        ys_all: List[float] = []
        drew_smooth = False
        drew_bins = False

        xs_s, ys_s, _reason = self._calibration_smooth_points(d_te, e_te, pred_s, t)
        if xs_s and show_smooth_curve:
            if show_curve_ci:
                lo_s, hi_s = self._calibration_smooth_ci(d_te, e_te, pred_s, t, xs_s)
                if lo_s is not None and hi_s is not None:
                    ax.fill_between(
                        xs_s, lo_s, hi_s,
                        color=color, alpha=fill_alpha, linewidth=0, zorder=max(1.5, zorder - 1.5),
                    )
                    ys_all.extend([float(v) for v in lo_s if np.isfinite(v)])
                    ys_all.extend([float(v) for v in hi_s if np.isfinite(v)])
            ax.plot(
                xs_s, ys_s, color=color, linewidth=linewidth, alpha=alpha, zorder=zorder,
                label=legend_label if legend_label is not None else 'Smooth curve',
            )
            drew_smooth = True
            xs_all.extend(xs_s)
            ys_all.extend(ys_s)

        grouped = self._calibration_grouped(d_te, e_te, pred_s, t, n_bins=n_bins)
        if grouped:
            mean_pred = np.asarray(grouped['mean_pred'], dtype=float)
            mean_obs = np.asarray(grouped['obs'], dtype=float)
            obs_lo = np.asarray(grouped.get('obs_lo', np.full(mean_obs.shape, np.nan)), dtype=float)
            obs_hi = np.asarray(grouped.get('obs_hi', np.full(mean_obs.shape, np.nan)), dtype=float)
            n_pts = int(mean_pred.size)
            if show_whiskers:
                yerr_lo = np.where(np.isfinite(obs_lo), np.clip(mean_obs - obs_lo, 0.0, None), 0.0)
                yerr_hi = np.where(np.isfinite(obs_hi), np.clip(obs_hi - mean_obs, 0.0, None), 0.0)
                if np.any(np.isfinite(obs_lo) & np.isfinite(obs_hi)):
                    ax.errorbar(
                        mean_pred, mean_obs,
                        yerr=np.vstack([yerr_lo, yerr_hi]),
                        fmt='none', ecolor=color, elinewidth=1.2, capsize=3,
                        alpha=err_alpha, zorder=zorder + 0.5,
                    )
                ys_all.extend([float(v) for v in obs_lo if np.isfinite(v)])
                ys_all.extend([float(v) for v in obs_hi if np.isfinite(v)])
            bin_label = None
            if legend_label is None:
                bin_label = (
                    f'{n_pts} quantile groups (95% CI)' if show_whiskers
                    else f'{n_pts} quantile groups'
                )
            elif not drew_smooth:
                bin_label = legend_label
            ax.scatter(
                mean_pred, mean_obs, color=color, s=60, zorder=zorder + 1.0,
                label=bin_label, edgecolors='white', linewidths=0.4, alpha=alpha,
            )
            drew_bins = True
            xs_all.extend(mean_pred.tolist())
            ys_all.extend(mean_obs.tolist())

        if not drew_smooth and not drew_bins and not legend_label:
            ax.text(
                0.5, 0.5,
                'Cannot show a calibration plot for this horizon.\n'
                'Predicted risks may be too similar to form quantile bins,\n'
                'or the Cox+RCS smooth curve could not be fit.',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=10, color=_annotation_color(), wrap=True,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f'{horizon_label} (t={int(t)}d)', fontsize=10)
            return

        _expand_calibration_limits(ax, xs_all, ys_all)
        if not legend_label:
            ax.set_xlabel('Predicted risk P(T<=t)')
            ax.set_ylabel('Observed incidence (KM)')
            ax.set_title(f'{horizon_label} (t={int(t)}d)', fontsize=10)
            handles, _labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc='best', fontsize=8)
        ax.grid(False)

    @classmethod
    def calibration_point_color_for_split(cls, subset: str, overrides=None) -> str:
        """Train / Test / External point color, with optional toolbar overrides."""
        key = (subset or 'test').strip().lower()
        return (overrides or {}).get(key) or cls.CALIBRATION_SPLIT_COLORS.get(
            key, '#6c5ce7',
        )

    def draw_decision_curve_on_figure(
        self,
        fig,
        payload: Dict[str, Any],
        *,
        subset: str = 'test',
        model_color: str = '#36A2EB',
        model_linestyle: str = '-',
        extra_models: Optional[list] = None,
        graph_type: str = 'net_benefit',
        min_threshold: float = 0.0,
        max_threshold: float = 0.5,
        smooth_frac: float = 0.0,
        ymin: float = -0.01,
        ymax=None,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        show_references: bool = True,
        title: Optional[str] = None,
    ) -> bool:
        """Draw one stdca net-benefit (or NIA) curve using Classification DCA renderer."""
        if not payload:
            return False
        try:
            from classification.classification_plots import ClassificationPlots
        except ImportError:
            return False
        fig.clear()
        ax = fig.add_subplot(111)
        plots = ClassificationPlots()
        plots._render_decision_curve_axes(
            ax, payload, subset=subset,
            model_color=model_color,
            model_linestyle=model_linestyle,
            extra_models=extra_models,
            graph_type=graph_type,
            min_threshold=min_threshold,
            max_threshold=max_threshold,
            smooth_frac=smooth_frac,
            ymin=ymin,
            ymax=ymax,
            font_size=font_size,
            legend_position=legend_position,
            show_references=show_references,
        )
        if title:
            ax.set_title(title, fontsize=max(8, int(font_size or 10) + 1), fontweight='normal')
        try:
            from shared.gui.gui_theme import apply_matplotlib_figure_theme
            apply_matplotlib_figure_theme(fig)
        except Exception:
            pass
        return True

    def draw_calibration_on_figure(
        self,
        fig,
        duration_train,
        event_train,
        duration_test,
        event_test,
        survival_probs: np.ndarray,
        eval_times: Sequence[float],
        *,
        horizon_indices: Optional[Sequence[int]] = None,
        subset: str = 'test',
        overlay: bool = False,
        embedded: bool = False,
        curve_mode: str = 'binned',
        n_bins: int = 10,
        point_color: Optional[str] = None,
        color_overrides: Optional[Dict[str, Any]] = None,
        show_whiskers: bool = True,
        show_curve_ci: bool = False,
        show_smooth_curve: bool = True,
        font_size: Optional[int] = None,
    ) -> bool:
        """
        Draw calibration plot(s) on *fig*: KM quantile points (95% CI) with a
        Cox+RCS smooth curve. *horizon_indices* selects evaluation-time columns
        (``None`` = all); *overlay* draws them on one axes with distinct colors
        and a year legend. ``curve_mode`` is ignored (kept for compatibility).
        """
        _ = curve_mode
        surv = np.asarray(survival_probs, dtype=float)
        times = np.asarray(eval_times, dtype=float).ravel()
        if surv.ndim != 2 or surv.shape[1] != len(times) or len(times) == 0:
            return False

        try:
            from lifelines import KaplanMeierFitter  # noqa: F401
        except ImportError:
            return False

        if horizon_indices is None:
            indices = list(range(len(times)))
        else:
            indices = [int(i) for i in horizon_indices if 0 <= int(i) < len(times)]
        if not indices:
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                'Selected calibration horizon is not available\n'
                'for this pipeline (insufficient follow-up).',
                ha='center', va='center', transform=ax.transAxes, fontsize=11,
            )
            ax.axis('off')
            return True

        from survival_metrics import _labels_for_times

        labels = _labels_for_times(times)
        fig.clear()
        n_panels = len(indices)
        subset_label = subset.replace('_', ' ').title()
        split_color = point_color or self.calibration_point_color_for_split(
            subset, color_overrides,
        )

        if overlay and n_panels >= 1:
            ax = fig.add_subplot(111)
            fig.set_size_inches(6.5, 5.0) if embedded else (8, 7)
            ax.plot(
                [0, 1], [0, 1], '--', color=_ref_line_color(), linewidth=1,
                label='Perfect calibration', zorder=1,
            )
            for i, col_idx in enumerate(indices):
                color = self.CALIBRATION_OVERLAY_COLORS[i % len(self.CALIBRATION_OVERLAY_COLORS)]
                t_days = int(times[col_idx])
                legend_label = f'{labels[col_idx]} (t={t_days}d)'
                self._draw_calibration_panel(
                    ax,
                    duration_test,
                    event_test,
                    surv[:, col_idx],
                    float(times[col_idx]),
                    labels[col_idx],
                    n_bins=n_bins,
                    color=color,
                    show_reference_line=False,
                    show_overall=False,
                    legend_label=legend_label,
                    show_whiskers=show_whiskers,
                    show_curve_ci=show_curve_ci,
                    show_smooth_curve=show_smooth_curve,
                )
            ax.set_xlabel('Predicted risk P(T<=t)')
            ax.set_ylabel('Observed incidence (KM)')
            ax.set_title(f'Calibration — all horizons ({subset_label})')
            ax.legend(loc='best', fontsize=7 if embedded else 9)
            if embedded:
                ax.tick_params(labelsize=7)
                ax.set_xlabel(ax.get_xlabel(), fontsize=8)
                ax.set_ylabel(ax.get_ylabel(), fontsize=8)
                ax.set_title(ax.get_title(), fontsize=9)
            self._apply_axes_font_sizes(ax, font_size)
            if embedded:
                fig.tight_layout(rect=[0, 0.08, 1, 0.94], pad=0.6)
                fig.subplots_adjust(bottom=0.16, left=0.12, right=0.97)
            else:
                fig.tight_layout()
            apply_survival_figure_theme(fig)
            return True

        if n_panels == 1:
            axes_flat = [fig.add_subplot(111)]
            fig.set_size_inches(6.5, 5.0) if embedded else (7, 6)
        else:
            n_cols = min(3, n_panels)
            n_rows = int(np.ceil(n_panels / n_cols))
            axes_flat = []
            for idx in range(n_panels):
                axes_flat.append(fig.add_subplot(n_rows, n_cols, idx + 1))
            if embedded:
                fig.set_size_inches(6.5, min(5.8, 1.65 * n_rows + 1.0))
            else:
                fig.set_size_inches(4 * n_cols, 3.5 * n_rows)

        for ax, col_idx in zip(axes_flat, indices):
            self._draw_calibration_panel(
                ax,
                duration_test,
                event_test,
                surv[:, col_idx],
                float(times[col_idx]),
                labels[col_idx],
                n_bins=n_bins,
                color=split_color,
                show_whiskers=show_whiskers,
                show_curve_ci=show_curve_ci,
                show_smooth_curve=show_smooth_curve,
            )

        fig.suptitle(
            f'Calibration ({subset_label})',
            fontsize=(font_size + 2) if font_size is not None else (10 if embedded else 12),
        )
        if embedded:
            for ax in axes_flat:
                ax.tick_params(labelsize=7)
                if ax.get_xlabel():
                    ax.set_xlabel(ax.get_xlabel(), fontsize=8)
                if ax.get_ylabel():
                    ax.set_ylabel(ax.get_ylabel(), fontsize=8)
                if ax.get_title():
                    ax.set_title(ax.get_title(), fontsize=8)
        for ax in axes_flat:
            self._apply_axes_font_sizes(ax, font_size)
        if embedded:
            try:
                fig.tight_layout(rect=[0, 0.06, 1, 0.88], pad=0.35, h_pad=1.2, w_pad=0.55)
                fig.subplots_adjust(bottom=0.14, top=0.84, hspace=0.72, wspace=0.40, left=0.10, right=0.98)
            except Exception:
                fig.subplots_adjust(bottom=0.14, top=0.86, left=0.10, right=0.98)
        else:
            fig.tight_layout()
            if len(axes_flat) > 1:
                fig.subplots_adjust(top=0.90)
        apply_survival_figure_theme(fig)
        return True

    def _render_calibration_split_on_axes(
        self,
        ax,
        duration,
        event,
        survival_probs: np.ndarray,
        eval_times: Sequence[float],
        indices: Sequence[int],
        *,
        subset: str = 'test',
        overlay: bool = False,
        n_bins: int = 10,
        curve_mode: str = 'binned',
        point_color: Optional[str] = None,
        show_whiskers: bool = True,
        show_curve_ci: bool = False,
        show_smooth_curve: bool = True,
    ) -> None:
        """Draw one cohort's calibration curve(s) on *ax*."""
        _ = curve_mode
        surv = np.asarray(survival_probs, dtype=float)
        times = np.asarray(eval_times, dtype=float).ravel()
        subset_label = subset.replace('_', ' ').title()
        from survival_metrics import _labels_for_times
        labels = _labels_for_times(times)
        split_color = point_color or self.calibration_point_color_for_split(subset)
        use_overlay = bool(overlay) or len(indices) > 1
        if use_overlay:
            ax.plot(
                [0, 1], [0, 1], '--', color=_ref_line_color(), linewidth=1,
                label='Perfect calibration', zorder=1,
            )
            for i, col_idx in enumerate(indices):
                color = self.CALIBRATION_OVERLAY_COLORS[i % len(self.CALIBRATION_OVERLAY_COLORS)]
                t_days = int(times[col_idx])
                legend_label = f'{labels[col_idx]} (t={t_days}d)'
                self._draw_calibration_panel(
                    ax,
                    duration,
                    event,
                    surv[:, col_idx],
                    float(times[col_idx]),
                    labels[col_idx],
                    n_bins=n_bins,
                    color=color,
                    show_reference_line=False,
                    show_overall=False,
                    legend_label=legend_label,
                    show_whiskers=show_whiskers,
                    show_curve_ci=show_curve_ci,
                    show_smooth_curve=show_smooth_curve,
                )
            ax.set_xlabel('Predicted risk P(T<=t)')
            ax.set_ylabel('Observed incidence (KM)')
            ax.set_title(f'Calibration — {subset_label}')
            ax.legend(loc='best', fontsize=8)
            return
        col_idx = int(indices[0])
        self._draw_calibration_panel(
            ax,
            duration,
            event,
            surv[:, col_idx],
            float(times[col_idx]),
            labels[col_idx],
            n_bins=n_bins,
            color=split_color,
            show_whiskers=show_whiskers,
            show_curve_ci=show_curve_ci,
            show_smooth_curve=show_smooth_curve,
        )
        t_days = int(times[col_idx])
        ax.set_title(f'{subset_label} — {labels[col_idx]} (t={t_days}d)')

    def draw_calibration_splits_on_figure(
        self,
        fig,
        split_panels: Sequence[Tuple[str, Any, Any, np.ndarray, Sequence[float], Sequence[int]]],
        *,
        overlay: bool = False,
        embedded: bool = False,
        curve_mode: str = 'binned',
        n_bins: int = 10,
        color_overrides: Optional[Dict[str, Any]] = None,
        show_whiskers: bool = True,
        show_curve_ci: bool = False,
        show_smooth_curve: bool = True,
        font_size: Optional[int] = None,
    ) -> bool:
        """One calibration panel per cohort split (Train / Test / External)."""
        _ = curve_mode
        usable = []
        for item in split_panels or ():
            if not item or len(item) < 6:
                continue
            subset, duration, event, surv, times, indices = item[:6]
            surv = np.asarray(surv, dtype=float)
            times = np.asarray(times, dtype=float).ravel()
            idx = [int(i) for i in (indices or []) if 0 <= int(i) < len(times)]
            if surv.ndim != 2 or surv.shape[1] != len(times) or not idx:
                continue
            usable.append((str(subset), duration, event, surv, times, idx))
        if not usable:
            return False
        n = len(usable)
        fig.clear()
        axes = fig.subplots(1, n, squeeze=False)[0] if n > 1 else [fig.add_subplot(111)]
        if not embedded:
            fig.set_size_inches(max(6.5, 5.6 * n), 5.8)
        for ax, (subset, duration, event, surv, times, indices) in zip(axes, usable):
            self._render_calibration_split_on_axes(
                ax, duration, event, surv, times, indices,
                subset=subset, overlay=overlay, n_bins=n_bins, curve_mode=curve_mode,
                point_color=self.calibration_point_color_for_split(
                    subset, color_overrides,
                ),
                show_whiskers=show_whiskers,
                show_curve_ci=show_curve_ci,
                show_smooth_curve=show_smooth_curve,
            )
            if embedded:
                ax.tick_params(labelsize=7)
                ax.set_xlabel(ax.get_xlabel(), fontsize=8)
                ax.set_ylabel(ax.get_ylabel(), fontsize=8)
                ax.set_title(ax.get_title(), fontsize=9)
            self._apply_axes_font_sizes(ax, font_size)
        try:
            if embedded:
                fig.tight_layout(rect=[0, 0.06, 1, 0.96], pad=0.5)
            else:
                fig.tight_layout()
                fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, top=0.90, bottom=0.14)
        except Exception:
            pass
        apply_survival_figure_theme(fig)
        return True

    def plot_calibration_at_times(
        self,
        duration_train,
        event_train,
        duration_test,
        event_test,
        survival_probs: np.ndarray,
        eval_times: Sequence[float],
        title: str,
        output_folder: str,
        n_bins: int = 10,
        file_tag: Optional[str] = None,
        subset: str = 'test',
        curve_mode: str = 'binned',
    ) -> Optional[str]:
        """
        Calibration plot at each horizon (KM quantile points + Cox+RCS curve).
        """
        _ = curve_mode
        surv = np.asarray(survival_probs, dtype=float)
        times = np.asarray(eval_times, dtype=float)
        if surv.ndim != 2 or surv.shape[1] != len(times):
            return None

        self._ensure_dir(output_folder)
        fig = plt.figure(figsize=(12, 8))
        if not self.draw_calibration_on_figure(
            fig,
            duration_train,
            event_train,
            duration_test,
            event_test,
            survival_probs,
            eval_times,
            horizon_indices=None,
            subset=subset,
            n_bins=n_bins,
        ):
            plt.close(fig)
            return None

        if file_tag:
            self.persist_calibration_cache(
                output_folder,
                file_tag,
                duration_train,
                event_train,
                duration_test,
                event_test,
                survival_probs,
                eval_times,
                subset=subset,
            )
        cal_name = (
            f'calibration_{subset}_{file_tag}.png' if file_tag else f'calibration_{subset}.png'
        )
        filepath = os.path.join(output_folder, cal_name)
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    @staticmethod
    def _prepare_censoring_arrays(
        duration,
        event,
        subject_labels: Optional[Sequence[Any]] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float, int]]:
        """Filter, sort by descending follow-up, return (d, e, labels, study_end, n)."""
        d = np.asarray(duration, dtype=float).ravel()
        e = np.asarray(event, dtype=int).ravel()
        if len(d) == 0 or len(e) != len(d):
            return None

        mask = np.isfinite(d) & (d >= 0)
        d = d[mask]
        e = e[mask]
        if len(d) == 0:
            return None

        labels_arr: Optional[np.ndarray] = None
        if subject_labels is not None:
            arr = np.asarray(subject_labels, dtype=object).ravel()
            if len(arr) == len(mask):
                arr = arr[mask]
            if len(arr) == len(d):
                labels_arr = arr.astype(str)

        order = np.argsort(-d)
        d = d[order]
        e = e[order]
        if labels_arr is not None:
            labels_arr = labels_arr[order]

        study_end = float(np.nanmax(d))
        if not np.isfinite(study_end):
            return None
        return d, e, labels_arr, study_end, len(d)

    # Cohort-level censoring timeline (independent of model / FS / scaling / imputation).
    SHARED_CENSORING_STORAGE_ID = 'cohort'

    @classmethod
    def shared_censoring_png_name(cls, subset: str = 'test') -> str:
        """Untagged PNG stem written once per search split."""
        return cls._tagged_filename('right_censoring_timeline', subset, None)

    @classmethod
    def persist_censoring_cache(
        cls,
        output_folder: str,
        storage_id: str,
        duration,
        event,
        *,
        subset: str = 'test',
        subject_labels: Optional[Sequence[Any]] = None,
    ) -> Optional[str]:
        """Save arrays so Visualization can pan/zoom the censoring timeline live."""
        d = np.asarray(duration, dtype=float).ravel()
        labels = np.array([], dtype=str)
        if subject_labels is not None:
            arr = np.asarray(subject_labels, dtype=str).ravel()
            if len(arr) == len(d):
                labels = arr
        return cls._merge_plot_cache(
            output_folder,
            storage_id,
            **{
                cls._plot_cache_field_key(subset, 'censoring', 'duration'): d,
                cls._plot_cache_field_key(subset, 'censoring', 'event'): np.asarray(event, dtype=int),
                cls._plot_cache_field_key(subset, 'censoring', 'labels'): labels,
            },
        )

    @classmethod
    def load_censoring_cache(
        cls,
        output_folder: str,
        storage_id: str,
        *,
        subset: str = 'test',
    ) -> Optional[Dict[str, Any]]:
        fields = cls._read_plot_cache_fields(
            output_folder, storage_id, subset, 'censoring', ('duration', 'event', 'labels'),
        )
        if fields is not None:
            labels = fields['labels'] if len(fields['labels']) else None
            return {
                'duration': np.asarray(fields['duration'], dtype=float),
                'event': np.asarray(fields['event'], dtype=int),
                'labels': labels,
            }
        legacy_path = os.path.join(
            output_folder, f'plot_cache_censoring_timeline_{subset}_{storage_id}.npz',
        )
        if not os.path.isfile(legacy_path):
            return None
        try:
            data = np.load(legacy_path, allow_pickle=False)
            labels = data['labels'] if 'labels' in data.files else np.array([], dtype=str)
            return {
                'duration': np.asarray(data['duration'], dtype=float),
                'event': np.asarray(data['event'], dtype=int),
                'labels': labels if len(labels) else None,
            }
        except Exception as exc:
            logger.debug('Could not read censoring cache %s: %s', legacy_path, exc)
            return None

    @classmethod
    def load_shared_censoring_cache(
        cls,
        output_folder: str,
        *,
        subset: str = 'test',
        legacy_storage_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Prefer cohort cache; fall back to a legacy per-combo cache id."""
        cache = cls.load_censoring_cache(
            output_folder, cls.SHARED_CENSORING_STORAGE_ID, subset=subset,
        )
        if cache is not None:
            return cache
        if legacy_storage_id and legacy_storage_id != cls.SHARED_CENSORING_STORAGE_ID:
            return cls.load_censoring_cache(
                output_folder, legacy_storage_id, subset=subset,
            )
        return None

    def draw_censoring_timeline_on_figure(
        self,
        fig,
        duration,
        event,
        *,
        subset: str = 'test',
        subject_labels: Optional[Sequence[Any]] = None,
        viewport_start: int = 0,
        viewport_size: Optional[int] = None,
        event_color: Optional[str] = None,
        censor_color: Optional[str] = None,
        font_size: Optional[int] = None,
        ax=None,
    ) -> bool:
        """
        Horizontal per-subject timeline: time on x-axis, subjects on y-axis.

        Subjects are sorted by descending follow-up (longest at top). Only
        *viewport_size* subjects are drawn at once; use *viewport_start* to pan.
        When *ax* is provided, draw onto that axes without clearing *fig*.
        """
        prepared = self._prepare_censoring_arrays(duration, event, subject_labels)
        if prepared is None:
            return False
        d_all, e_all, _labels_all, study_end, n_subjects = prepared

        window = viewport_size if viewport_size is not None else self.CENSOR_DEFAULT_VIEWPORT
        window = max(1, min(int(window), n_subjects))
        start = max(0, min(int(viewport_start), max(0, n_subjects - window)))
        end = min(start + window, n_subjects)

        d = d_all[start:end]
        e = e_all[start:end]
        n_view = len(d)
        if n_view == 0:
            return False

        own_figure = ax is None
        if own_figure:
            fig.clear()
            ax = fig.add_subplot(111)
        y = np.arange(n_view, dtype=float)
        evt_color = event_color or self.CENSOR_EVENT_COLOR
        cens_color = censor_color or self.CENSOR_CENSORED_COLOR
        tick_font = font_size or 8

        for yi, t, ev in zip(y, d, e):
            is_event = int(ev) == 1
            color = evt_color if is_event else cens_color
            ax.hlines(
                yi, 0.0, t, color=color,
                linewidth=self.CENSOR_LINE_WIDTH,
                alpha=self.CENSOR_MARKER_ALPHA,
                zorder=2,
            )
            marker = 'o' if is_event else 'x'
            ax.plot(
                t, yi, marker=marker, color=color,
                markersize=self.CENSOR_MARKER_SIZE,
                markeredgewidth=0.6,
                alpha=self.CENSOR_MARKER_ALPHA,
                zorder=3,
            )

        ax.axvline(
            study_end, color=_ref_line_color(), linewidth=1.2,
            linestyle='--', label='Study end', zorder=1,
        )
        subset_label = subset.replace('_', ' ').title()
        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL, fontsize=tick_font)
        ax.set_ylabel('Subjects (sorted by follow-up — longest at top)', fontsize=tick_font)
        ax.set_title(f'Right Censoring Timeline ({subset_label})', fontsize=tick_font + 1)
        ax.set_yticks([])
        ax.set_ylim(n_view - 0.5, -0.5)
        ax.set_xlim(left=0.0)
        ax.tick_params(labelsize=tick_font)
        ax.xaxis.grid(True, linestyle='--', alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(loc='upper right', fontsize=tick_font)

        if n_view < n_subjects:
            note = (
                f'Showing subjects {start + 1}–{end} of {n_subjects} '
                f'(sorted by follow-up, descending). '
                f'Use the subject-range slider to pan.'
            )
        else:
            note = f'All {n_subjects} subjects (sorted by follow-up, descending).'
        if own_figure:
            fig.text(0.5, 0.01, note, ha='center', va='bottom', fontsize=8, color=_muted_text_color())
            fig.tight_layout(rect=[0, 0.04, 1, 1])
        else:
            ax.text(
                0.5, -0.12, note, ha='center', va='top',
                transform=ax.transAxes, fontsize=7, color=_muted_text_color(),
            )
        apply_survival_figure_theme(fig)
        return True

    def plot_right_censoring_timeline(
        self,
        duration,
        event,
        title: str,
        output_folder: str,
        subset: str = 'test',
        file_tag: Optional[str] = None,
        subject_labels: Optional[Sequence[Any]] = None,
    ) -> Optional[str]:
        """
        Save a readable censoring timeline PNG (default viewport subset).

        Full data is cached for interactive panning in Visualization.
        Prefer :meth:`write_shared_censoring_timeline` for search-time cohort plots.
        """
        _ = title
        prepared = self._prepare_censoring_arrays(duration, event, subject_labels)
        if prepared is None:
            return None

        self._ensure_dir(output_folder)
        fig, _ax = plt.subplots(figsize=(12, 8))
        if not self.draw_censoring_timeline_on_figure(
            fig, duration, event,
            subset=subset,
            subject_labels=subject_labels,
            viewport_start=0,
            viewport_size=self.CENSOR_DEFAULT_VIEWPORT,
        ):
            plt.close(fig)
            return None

        if file_tag:
            self.persist_censoring_cache(
                output_folder, file_tag, duration, event,
                subset=subset, subject_labels=subject_labels,
            )
        filepath = os.path.join(
            output_folder, self._tagged_filename('right_censoring_timeline', subset, file_tag),
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def write_shared_censoring_timeline(
        self,
        output_folder: str,
        duration,
        event,
        *,
        subset: str = 'test',
        subject_labels: Optional[Sequence[Any]] = None,
        overwrite: bool = False,
        save_png: bool = True,
    ) -> Optional[str]:
        """
        Write one cohort-level censoring cache (and optional PNG), not per pipeline combo.

        Idempotent for PNG: if the shared PNG already exists and *overwrite* is False, ensure
        the cohort cache is present and return the existing path.
        """
        if not output_folder:
            return None
        prepared = self._prepare_censoring_arrays(duration, event, subject_labels)
        if prepared is None:
            return None

        self._ensure_dir(output_folder)
        filepath = os.path.join(output_folder, self.shared_censoring_png_name(subset))
        cache_id = self.SHARED_CENSORING_STORAGE_ID

        if not save_png:
            self.persist_censoring_cache(
                output_folder, cache_id, duration, event,
                subset=subset, subject_labels=subject_labels,
            )
            return None

        if os.path.isfile(filepath) and not overwrite:
            if self.load_censoring_cache(output_folder, cache_id, subset=subset) is None:
                self.persist_censoring_cache(
                    output_folder, cache_id, duration, event,
                    subset=subset, subject_labels=subject_labels,
                )
            return filepath

        fig, _ax = plt.subplots(figsize=(12, 8))
        if not self.draw_censoring_timeline_on_figure(
            fig, duration, event,
            subset=subset,
            subject_labels=subject_labels,
            viewport_start=0,
            viewport_size=self.CENSOR_DEFAULT_VIEWPORT,
        ):
            plt.close(fig)
            return None

        self.persist_censoring_cache(
            output_folder, cache_id, duration, event,
            subset=subset, subject_labels=subject_labels,
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    # --- Parametric AFT diagnostic plots (Weibull / Log-Normal / Log-Logistic) ---

    @staticmethod
    def _aft_covariate_frame(train_df: pd.DataFrame) -> pd.DataFrame:
        from survival_metrics import LIFELINES_DURATION_COL, LIFELINES_EVENT_COL
        return train_df.drop(columns=[LIFELINES_DURATION_COL, LIFELINES_EVENT_COL], errors='ignore')

    @staticmethod
    def _mean_predicted_survival_series(aft, X: pd.DataFrame, model_name: str) -> pd.Series:
        """Average predicted S(t) across subjects at each time index (lifelines: rows=time, cols=subjects)."""
        from survival_metrics import align_lifelines_predictors

        X_aligned = align_lifelines_predictors(X, aft, model_name)
        sf = aft.predict_survival_function(X_aligned)
        if isinstance(sf, pd.DataFrame):
            return sf.mean(axis=1)
        arr = np.asarray(sf, dtype=float)
        if arr.ndim == 2:
            return pd.Series(arr.mean(axis=1), index=getattr(sf, 'index', None))
        return pd.Series(arr.ravel())

    def _compute_aft_qq_points(
        self,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        try:
            from lifelines import KaplanMeierFitter
            from lifelines.utils import qth_survival_times
        except ImportError:
            return None

        from survival_metrics import LIFELINES_DURATION_COL, LIFELINES_EVENT_COL
        durations = np.asarray(train_df[LIFELINES_DURATION_COL], dtype=float).ravel()
        events = np.asarray(train_df[LIFELINES_EVENT_COL], dtype=int).ravel()
        from survival_metrics import align_lifelines_predictors

        X = align_lifelines_predictors(
            self._aft_covariate_frame(train_df), aft, model_name,
        )
        if len(durations) < 5 or X.shape[1] == 0:
            return None

        kmf = KaplanMeierFitter()
        kmf.fit(durations, event_observed=events)
        mean_sf = self._mean_predicted_survival_series(aft, X, model_name)
        if mean_sf.empty:
            return None

        cdf = kmf.cumulative_density_.iloc[:, 0]
        q = np.unique(cdf.dropna().values)
        q = q[(q > 0.02) & (q < 0.98)]
        if len(q) < 3:
            return None

        emp_q = qth_survival_times(1.0 - q, kmf.survival_function_)
        model_q = qth_survival_times(1.0 - q, pd.DataFrame({'mean': mean_sf}))
        col_emp = emp_q.columns[0]
        col_mod = model_q.columns[0]
        pts = pd.DataFrame({
            'empirical': emp_q[col_emp].values,
            'fitted': model_q[col_mod].values,
        }).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pts) < 3:
            return None
        return (
            np.asarray(pts['fitted'], dtype=float),
            np.asarray(pts['empirical'], dtype=float),
        )

    def draw_aft_qq_arrays_on_figure(
        self,
        fig,
        fitted: Sequence[float],
        empirical: Sequence[float],
        *,
        subset: str = 'train',
        point_color: Optional[str] = None,
        reference_color: Optional[str] = None,
        font_size: Optional[int] = None,
        embedded: bool = False,
        ax=None,
    ) -> bool:
        fitted_arr = np.asarray(fitted, dtype=float).ravel()
        empirical_arr = np.asarray(empirical, dtype=float).ravel()
        if len(fitted_arr) < 3 or len(fitted_arr) != len(empirical_arr):
            return False
        min_v = float(min(np.nanmin(fitted_arr), np.nanmin(empirical_arr)))
        max_v = float(max(np.nanmax(fitted_arr), np.nanmax(empirical_arr)))
        if not np.isfinite(min_v) or not np.isfinite(max_v) or max_v <= min_v:
            return False

        own_figure = ax is None
        if own_figure:
            fig.clear()
            ax = fig.add_subplot(111)
        pt_color = point_color or '#0984e3'
        ref_color = reference_color or _ref_line_color()
        tick_font = font_size or (10 if embedded else 8)
        ax.scatter(
            fitted_arr, empirical_arr,
            facecolors=pt_color, edgecolors=_bar_edge_color(), linewidths=0.3, s=36, zorder=3,
            label='Data',
        )
        ax.plot(
            [min_v, max_v], [min_v, max_v],
            linestyle='--', color=ref_color, linewidth=2.0, alpha=0.9,
            zorder=4, label='Reference (y = x)',
        )
        ax.set_xlim(min_v, max_v)
        ax.set_ylim(min_v, max_v)
        ax.set_aspect('auto')
        ax.set_xlabel(SURVIVAL_AFT_QUANTILE_XLABEL, fontsize=tick_font)
        ax.set_ylabel('Empirical time quantiles (KM)', fontsize=tick_font)
        subset_label = subset.replace('_', ' ').title()
        ax.set_title(f'AFT QQ plot ({subset_label})', fontsize=tick_font + 1)
        ax.tick_params(labelsize=tick_font)
        ax.legend(loc='lower right', fontsize=max(6, tick_font - 1))
        ax.grid(False)
        if own_figure:
            if embedded:
                try:
                    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.11, top=0.90)
                except Exception:
                    pass
            else:
                fig.tight_layout()
        apply_survival_figure_theme(fig)
        return True

    def draw_aft_qq_on_figure(
        self,
        fig,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
        *,
        subset: str = 'train',
        point_color: Optional[str] = None,
        reference_color: Optional[str] = None,
        font_size: Optional[int] = None,
        embedded: bool = False,
        cache_folder: Optional[str] = None,
        cache_storage_id: Optional[str] = None,
    ) -> bool:
        pts = self._compute_aft_qq_points(aft, train_df, model_name)
        if pts is None:
            return False
        fitted, empirical = pts
        if cache_folder and cache_storage_id:
            self.persist_aft_qq_cache(
                cache_folder, cache_storage_id, fitted, empirical, subset=subset,
            )
        return self.draw_aft_qq_arrays_on_figure(
            fig, fitted, empirical,
            subset=subset,
            point_color=point_color,
            reference_color=reference_color,
            font_size=font_size,
            embedded=embedded,
        )

    def plot_aft_qq(
        self,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
        output_folder: str,
        *,
        file_tag: Optional[str] = None,
        subset: str = 'train',
    ) -> Optional[str]:
        """QQ plot: KM time quantiles vs mean AFT time quantiles (censoring-aware)."""
        self._ensure_dir(output_folder)
        fig = plt.figure(figsize=(8, 8))
        if not self.draw_aft_qq_on_figure(
            fig, aft, train_df, model_name, subset=subset,
            cache_folder=output_folder, cache_storage_id=file_tag,
        ):
            plt.close(fig)
            return None
        filepath = os.path.join(
            output_folder, self._tagged_filename('aft_qq', subset, file_tag),
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def _compute_aft_probability_points(
        self,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        try:
            from lifelines import KaplanMeierFitter
        except ImportError:
            return None

        from survival_metrics import LIFELINES_DURATION_COL, LIFELINES_EVENT_COL
        durations = np.asarray(train_df[LIFELINES_DURATION_COL], dtype=float).ravel()
        events = np.asarray(train_df[LIFELINES_EVENT_COL], dtype=int).ravel()
        from survival_metrics import align_lifelines_predictors

        X = align_lifelines_predictors(
            self._aft_covariate_frame(train_df), aft, model_name,
        )
        if len(durations) < 3 or X.shape[1] == 0:
            return None

        kmf = KaplanMeierFitter()
        kmf.fit(durations, event_observed=events)
        mean_sf = self._mean_predicted_survival_series(aft, X, model_name)
        if mean_sf.empty:
            return None

        t_max = float(np.nanmax(durations[np.isfinite(durations)]))
        if not np.isfinite(t_max) or t_max <= 0:
            return None
        timeline = np.linspace(0.0, t_max * 0.995, min(120, max(30, len(durations))))
        emp_s = np.array([float(kmf.predict(t)) for t in timeline], dtype=float)
        t_idx = mean_sf.index.values.astype(float)
        s_vals = mean_sf.values.astype(float)
        pred_s = np.array(
            [float(np.interp(t, t_idx, s_vals)) if len(t_idx) > 1 else float(s_vals[0]) for t in timeline],
            dtype=float,
        )
        return emp_s, pred_s

    def draw_aft_probability_arrays_on_figure(
        self,
        fig,
        empirical_s: Sequence[float],
        predicted_s: Sequence[float],
        *,
        subset: str = 'train',
        point_color: Optional[str] = None,
        reference_color: Optional[str] = None,
        font_size: Optional[int] = None,
        embedded: bool = False,
        ax=None,
    ) -> bool:
        emp_s = np.asarray(empirical_s, dtype=float).ravel()
        pred_s = np.asarray(predicted_s, dtype=float).ravel()
        if len(emp_s) < 3 or len(emp_s) != len(pred_s):
            return False

        own_figure = ax is None
        if own_figure:
            fig.clear()
            ax = fig.add_subplot(111)
        pt_color = point_color or '#6c5ce7'
        ref_color = reference_color or _ref_line_color()
        tick_font = font_size or (10 if embedded else 8)
        ax.plot(
            [0, 1], [0, 1],
            linestyle='--', color=ref_color, linewidth=2.0, alpha=0.9,
            zorder=2, label='Reference (y = x)',
        )
        ax.plot(
            emp_s, pred_s, 'o', color=pt_color, markersize=4, alpha=0.75,
            zorder=3, linestyle='none', label='Data',
        )
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_aspect('auto')
        ax.set_xlabel('Empirical survival S(t) — Kaplan–Meier', fontsize=tick_font)
        ax.set_ylabel('Mean predicted survival — AFT', fontsize=tick_font)
        subset_label = subset.replace('_', ' ').title()
        ax.set_title(f'AFT probability P–P plot ({subset_label})', fontsize=tick_font + 1)
        ax.tick_params(labelsize=tick_font)
        ax.legend(loc='lower right', fontsize=max(6, tick_font - 1))
        ax.grid(False)
        if own_figure:
            if embedded:
                try:
                    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.11, top=0.90)
                except Exception:
                    pass
            else:
                fig.tight_layout()
        apply_survival_figure_theme(fig)
        return True

    def draw_aft_probability_pp_on_figure(
        self,
        fig,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
        *,
        subset: str = 'train',
        point_color: Optional[str] = None,
        reference_color: Optional[str] = None,
        font_size: Optional[int] = None,
        embedded: bool = False,
        cache_folder: Optional[str] = None,
        cache_storage_id: Optional[str] = None,
    ) -> bool:
        pts = self._compute_aft_probability_points(aft, train_df, model_name)
        if pts is None:
            return False
        emp_s, pred_s = pts
        if cache_folder and cache_storage_id:
            self.persist_aft_probability_cache(
                cache_folder, cache_storage_id, emp_s, pred_s, subset=subset,
            )
        return self.draw_aft_probability_arrays_on_figure(
            fig, emp_s, pred_s,
            subset=subset,
            point_color=point_color,
            reference_color=reference_color,
            font_size=font_size,
            embedded=embedded,
        )

    def plot_aft_probability_pp(
        self,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
        output_folder: str,
        *,
        file_tag: Optional[str] = None,
        subset: str = 'train',
    ) -> Optional[str]:
        """Probability (P-P) plot: KM empirical S(t) vs mean fitted AFT S(t)."""
        self._ensure_dir(output_folder)
        fig = plt.figure(figsize=(8, 8))
        if not self.draw_aft_probability_pp_on_figure(
            fig, aft, train_df, model_name, subset=subset,
            cache_folder=output_folder, cache_storage_id=file_tag,
        ):
            plt.close(fig)
            return None
        filepath = os.path.join(
            output_folder, self._tagged_filename('aft_probability_pp', subset, file_tag),
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def _compute_aft_timeline_curves(
        self,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
    ) -> Optional[Dict[str, Any]]:
        from survival_metrics import align_lifelines_predictors

        X = align_lifelines_predictors(
            self._aft_covariate_frame(train_df), aft, model_name,
        )
        if len(X) < 3 or X.shape[1] == 0:
            return None

        try:
            # Median, not mean: the log-logistic mean is infinite when its shape is <= 1.
            medians = aft.predict_median(X)
            exp = (
                medians.iloc[:, 0]
                if isinstance(medians, pd.DataFrame)
                else pd.Series(np.asarray(medians, dtype=float).ravel(), index=X.index)
            )
        except Exception as exc:
            self.logger.warning('AFT predict_median failed: %s', exc)
            return None

        exp = pd.to_numeric(exp, errors='coerce').dropna()
        if len(exp) < 3:
            return None

        exp_vals = exp.values.astype(float)
        order = np.argsort(exp_vals)
        series_data = {
            'times_low': None, 'surv_low': None,
            'times_median': None, 'surv_median': None,
            'times_high': None, 'surv_high': None,
            'labels': [],
        }
        key_map = {
            25: ('times_low', 'surv_low', 'Low E[T] (25th pct)'),
            50: ('times_median', 'surv_median', 'Median E[T]'),
            75: ('times_high', 'surv_high', 'High E[T] (75th pct)'),
        }
        for pct, (t_key, s_key, tag) in key_map.items():
            pos = int(np.clip(np.round(pct / 100.0 * (len(order) - 1)), 0, len(order) - 1))
            row_i = int(order[pos])
            row = X.iloc[[row_i]]
            et = float(exp_vals[row_i])
            sf = aft.predict_survival_function(row)
            if not isinstance(sf, pd.DataFrame):
                return None
            t_idx = sf.index.values.astype(float)
            s_vals = sf.iloc[:, 0].values.astype(float)
            series_data[t_key] = t_idx
            series_data[s_key] = s_vals
            series_data['labels'].append(f'{tag} — E[T]={et:.1f}')
        if any(series_data[k] is None for k in (
            'times_low', 'surv_low', 'times_median', 'surv_median', 'times_high', 'surv_high',
        )):
            return None
        return series_data

    def draw_aft_timeline_arrays_on_figure(
        self,
        fig,
        *,
        times_low: Sequence[float],
        surv_low: Sequence[float],
        times_median: Sequence[float],
        surv_median: Sequence[float],
        times_high: Sequence[float],
        surv_high: Sequence[float],
        labels: Sequence[str],
        subset: str = 'train',
        low_color: Optional[str] = None,
        median_color: Optional[str] = None,
        high_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
        ax=None,
    ) -> bool:
        curves = (
            (times_low, surv_low, low_color or '#00b894'),
            (times_median, surv_median, median_color or '#0984e3'),
            (times_high, surv_high, high_color or '#d63031'),
        )
        label_list = list(labels) if labels is not None else []
        if len(label_list) < 3:
            label_list = ['Low E[T] (25th pct)', 'Median E[T]', 'High E[T] (75th pct)']

        own_figure = ax is None
        if own_figure:
            fig.clear()
            ax = fig.add_subplot(111)
        tick_font = font_size or (10 if embedded else 8)
        drawn = 0
        for (t_vals, s_vals, color), label in zip(curves, label_list):
            t_arr = np.asarray(t_vals, dtype=float).ravel()
            s_arr = np.asarray(s_vals, dtype=float).ravel()
            if len(t_arr) < 2 or len(t_arr) != len(s_arr):
                continue
            ax.plot(t_arr, s_arr, linewidth=2, color=color, label=str(label))
            drawn += 1
        if drawn < 1:
            return False

        ax.set_xlabel(SURVIVAL_FOLLOWUP_TIME_XLABEL, fontsize=tick_font)
        ax.set_ylabel('Survival probability', fontsize=tick_font)
        subset_label = subset.replace('_', ' ').title()
        ax.set_title(f'AFT accelerated time projections ({subset_label})', fontsize=tick_font + 1)
        ax.set_ylim(0, 1.05)
        ax.set_aspect('auto')
        ax.legend(loc=legend_loc, fontsize=tick_font)
        ax.tick_params(labelsize=tick_font)
        ax.grid(False)
        if own_figure:
            if embedded:
                try:
                    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.11, top=0.90)
                except Exception:
                    pass
            else:
                fig.tight_layout()
        apply_survival_figure_theme(fig)
        return True

    def draw_aft_accelerated_timeline_on_figure(
        self,
        fig,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
        *,
        subset: str = 'train',
        low_color: Optional[str] = None,
        median_color: Optional[str] = None,
        high_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_loc: str = 'best',
        embedded: bool = False,
        cache_folder: Optional[str] = None,
        cache_storage_id: Optional[str] = None,
    ) -> bool:
        series = self._compute_aft_timeline_curves(aft, train_df, model_name)
        if not series:
            return False
        if cache_folder and cache_storage_id:
            self.persist_aft_timeline_cache(
                cache_folder,
                cache_storage_id,
                times_low=series['times_low'],
                surv_low=series['surv_low'],
                times_median=series['times_median'],
                surv_median=series['surv_median'],
                times_high=series['times_high'],
                surv_high=series['surv_high'],
                labels=series['labels'],
                subset=subset,
            )
        return self.draw_aft_timeline_arrays_on_figure(
            fig,
            times_low=series['times_low'],
            surv_low=series['surv_low'],
            times_median=series['times_median'],
            surv_median=series['surv_median'],
            times_high=series['times_high'],
            surv_high=series['surv_high'],
            labels=series['labels'],
            subset=subset,
            low_color=low_color,
            median_color=median_color,
            high_color=high_color,
            font_size=font_size,
            legend_loc=legend_loc,
            embedded=embedded,
        )

    def plot_aft_accelerated_timeline(
        self,
        aft,
        train_df: pd.DataFrame,
        model_name: str,
        output_folder: str,
        *,
        file_tag: Optional[str] = None,
        subset: str = 'train',
    ) -> Optional[str]:
        """Accelerated timeline: survival curves for low / median / high E[T] profiles."""
        self._ensure_dir(output_folder)
        fig = plt.figure(figsize=(10, 6))
        if not self.draw_aft_accelerated_timeline_on_figure(
            fig, aft, train_df, model_name, subset=subset,
            cache_folder=output_folder, cache_storage_id=file_tag,
        ):
            plt.close(fig)
            return None
        filepath = os.path.join(
            output_folder, self._tagged_filename('aft_accelerated_timeline', subset, file_tag),
        )
        _save_figure_white(fig, filepath)
        plt.close(fig)
        return filepath

    def persist_aft_diagnostic_caches(
        self,
        aft,
        train_df: Optional[pd.DataFrame],
        model_name: str,
        output_folder: str,
        *,
        file_tag: Optional[str] = None,
        subset: str = 'train',
        fitted_pipeline=None,
        X=None,
        y=None,
    ) -> bool:
        """
        Write AFT QQ / P-P / timeline NPZ for Visualization without saving PNGs.

        Used during search when ``selected_plots`` is empty so folders stay lean
        while Visualization can still open AFT diagnostics.
        """
        if not output_folder or not file_tag:
            return False
        from survival_metrics import build_survival_training_frame, extract_aft_fitter

        subset = (subset or 'train').strip().lower() or 'train'
        if aft is None and fitted_pipeline is not None:
            aft = extract_aft_fitter(fitted_pipeline, model_name)
        if train_df is None and fitted_pipeline is not None and X is not None and y is not None:
            train_df = build_survival_training_frame(fitted_pipeline, X, y)
        if aft is None or train_df is None or getattr(train_df, 'empty', False):
            return False

        self._ensure_dir(output_folder)
        wrote = False
        pts = self._compute_aft_qq_points(aft, train_df, model_name)
        if pts is not None:
            fitted_q, empirical = pts
            if self.persist_aft_qq_cache(
                output_folder, file_tag, fitted_q, empirical, subset=subset,
            ):
                wrote = True
        pts = self._compute_aft_probability_points(aft, train_df, model_name)
        if pts is not None:
            emp_s, pred_s = pts
            if self.persist_aft_probability_cache(
                output_folder, file_tag, emp_s, pred_s, subset=subset,
            ):
                wrote = True
        series = self._compute_aft_timeline_curves(aft, train_df, model_name)
        if series:
            if self.persist_aft_timeline_cache(
                output_folder, file_tag,
                times_low=series['times_low'],
                surv_low=series['surv_low'],
                times_median=series['times_median'],
                surv_median=series['surv_median'],
                times_high=series['times_high'],
                surv_high=series['surv_high'],
                labels=series['labels'],
                subset=subset,
            ):
                wrote = True
        return wrote

    def generate_aft_diagnostic_plots(
        self,
        fitted_pipeline,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        model_name: str,
        output_folder: str,
        *,
        file_tag: Optional[str] = None,
        should_generate: Optional[Callable[[str], bool]] = None,
        aft=None,
        train_df=None,
        subset: str = 'train',
    ) -> List[str]:
        """
        Run QQ, then probability, then accelerated timeline for one fitted AFT pipeline.

        Pass ``aft`` / ``train_df`` when the caller already prepared the fitter and
        a cohort frame (Train / Test / External) so this does not rebuild them.
        PNG writing is gated by ``should_generate``; prefer
        :meth:`persist_aft_diagnostic_caches` for Visualization NPZ when PNGs are skipped.
        """
        if should_generate is None:
            should_generate = lambda _name: True

        from survival_metrics import build_survival_training_frame, extract_aft_fitter

        subset = (subset or 'train').strip().lower() or 'train'
        if aft is None:
            aft = extract_aft_fitter(fitted_pipeline, model_name)
        if train_df is None and fitted_pipeline is not None:
            train_df = build_survival_training_frame(fitted_pipeline, X_train, y_train)
        if aft is None or train_df is None or getattr(train_df, 'empty', False):
            print(
                f'[SURVIVAL] AFT diagnostic plots skipped for {model_name} '
                f'({subset}: no fitter or cohort frame).'
            )
            return []

        saved: List[str] = []
        steps = (
            ('AFT QQ Plot', self.plot_aft_qq),
            ('AFT Probability Plot', self.plot_aft_probability_pp),
            ('AFT Accelerated Timeline', self.plot_aft_accelerated_timeline),
        )
        for plot_label, plot_fn in steps:
            if not should_generate(plot_label):
                continue
            path = plot_fn(
                aft, train_df, model_name, output_folder, file_tag=file_tag, subset=subset,
            )
            if path:
                saved.append(path)
                print(f'[SURVIVAL] {plot_label} ({subset}): {path}')
        return saved

    @staticmethod
    def _grouped_bar_layout(
        n_categories: int,
        n_series: int,
    ) -> Tuple[List[float], float, Optional[Tuple[float, float]]]:
        """Bar offsets, width, and optional x-limits for readable single/few bars.

        Side-by-Side often draws one combo x one split, which would otherwise get a
        wide bar that fills the axes. Pad the x-axis so a solitary bar keeps a
        clear, proportional shape.
        """
        n = max(1, int(n_categories))
        ns = max(1, int(n_series))
        if ns == 1:
            offsets = [0.0]
            if n == 1:
                return offsets, 0.28, (-0.9, 0.9)
            if n == 2:
                return offsets, 0.38, (-0.65, 1.65)
            return offsets, 0.55, None
        if ns == 2:
            offsets = [-0.18, 0.18]
            bar_w = 0.26 if n == 1 else 0.28
            xlim = (-0.8, 0.8) if n == 1 else None
            return offsets, bar_w, xlim
        offsets = [-0.25, 0.0, 0.25]
        bar_w = 0.18 if n == 1 else 0.22
        xlim = (-0.8, 0.8) if n == 1 else None
        return offsets, bar_w, xlim

    @staticmethod
    def _apply_horizon_xticklabels(
        ax,
        labels: Sequence[str],
        *,
        x_days: Optional[Sequence[float]] = None,
        tick_font: int = 8,
        fig=None,
        n_panels: int = 1,
    ) -> None:
        """Set horizon tick labels; thin / rotate when many points or narrow panels."""
        labels = [str(lb) for lb in labels]
        n = len(labels)
        if x_days is not None:
            ax.set_xticks(np.asarray(x_days, dtype=float))
        else:
            ax.set_xticks(np.arange(n))
        if n == 0:
            ax.set_xticklabels([])
            return

        fig_w = float(fig.get_figwidth()) if fig is not None else 10.0
        panel_w = fig_w / max(1, int(n_panels))
        crowded = n > 6 or (n > 4 and panel_w < 3.4)

        display = list(labels)
        if crowded and n >= 8:
            display = []
            for i, lb in enumerate(labels):
                keep = (
                    i == 0
                    or i == n - 1
                    or str(lb).lower().endswith('y')
                    or (i % 2 == 0)
                )
                display.append(lb if keep else '')

        fs = int(tick_font)
        if crowded:
            fs = max(5, fs - 2)
        if n >= 8 and panel_w < 2.8:
            fs = max(5, fs - 1)

        ax.set_xticklabels(display, fontsize=fs)
        if crowded or n > 5:
            rot = 50 if n >= 8 else 35
            for tick in ax.get_xticklabels():
                if not tick.get_text():
                    continue
                tick.set_rotation(rot)
                tick.set_ha('right')

    @staticmethod
    def _pipeline_combo_label(row) -> str:
        """Multi-line x-axis label (same style as classification Accuracy bar charts)."""
        try:
            from shared.results.abbreviations import is_unused_pipeline_stage_value
        except ImportError:
            def is_unused_pipeline_stage_value(value):
                text = str(value or '').strip().lower()
                return (not text) or text in ('n/a', 'nan', 'none', 'unknown') or 'not used' in text
        lines: List[str] = []
        for key in ('Feature Selection', 'Dimensionality Reduction', 'Imputation Algorithm', 'Scaling Method'):
            raw = str(row.get(key, '') or '').strip() if hasattr(row, 'get') else ''
            if not raw or raw.lower() == 'nan' or is_unused_pipeline_stage_value(raw):
                continue
            if key == 'Imputation Algorithm' and '_' in raw:
                lines.extend(part.strip() for part in raw.split('_') if part.strip())
            else:
                lines.append(raw)
        if lines:
            return '\n'.join(lines)
        model = ''
        if hasattr(row, 'get'):
            model = str(row.get('Survival Model', '') or row.get('Model', '') or '').strip()
        return model or 'pipeline'

    @staticmethod
    def _c_index_bar_bottom_margin(labels: Sequence[str]) -> float:
        """Reserve space under grouped bars for multi-line pipeline names."""
        if not labels:
            return 0.22
        wrapped = [str(label) for label in labels]
        max_lines = max(lbl.count('\n') + 1 for lbl in wrapped)
        longest_line = max((len(part) for lbl in wrapped for part in lbl.split('\n')), default=0)
        bottom = 0.14 + max_lines * 0.048
        if longest_line > 22:
            bottom += 0.04
        if longest_line > 30:
            bottom += 0.035
        return min(max(bottom, 0.22), 0.58)

    def _generate_model_summary_plots(
        self,
        model_df: pd.DataFrame,
        model_dir: str,
        model_name: str,
    ) -> None:
        """
        Summary charts for one survival model (multiple pipeline rows).

        Writes PNGs directly under ``<model_dir>/`` (no ``summary_plots`` subfolder).
        """
        if model_name == 'Nelson-Aalen':
            return

        plots_dir = model_dir

        # Calibration metric comparisons (Mean Cal / Slope / ICI)
        for metric_key, ideal, ylabel, stem in CALIBRATION_METRIC_PLOT_SPECS:
            cal_labels: List[str] = []
            cal_train: List[float] = []
            cal_test: List[float] = []
            cal_ext: List[float] = []
            has_ext = False
            for _, row in model_df.iterrows():
                tr = self.calibration_metric_from_row(row, metric_key, 'Train')
                te = self.calibration_metric_from_row(row, metric_key, 'Test')
                ex = self.calibration_metric_from_row(row, metric_key, 'External')
                if not (np.isfinite(tr) or np.isfinite(te) or np.isfinite(ex)):
                    continue
                cal_labels.append(self._pipeline_combo_label(row))
                cal_train.append(tr if np.isfinite(tr) else 0.0)
                cal_test.append(te if np.isfinite(te) else 0.0)
                if np.isfinite(ex):
                    has_ext = True
                    cal_ext.append(float(ex))
                else:
                    cal_ext.append(0.0)

            if not cal_labels:
                continue

            fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(cal_labels)), 5.2))
            n = len(cal_labels)
            x = np.arange(n)
            if has_ext:
                bar_w, gap = 0.22, 0.25
                ax.bar(
                    x - gap, cal_train, bar_w, label='Train',
                    color=C_INDEX_TRAIN_COLOR, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                )
                ax.bar(
                    x, cal_test, bar_w, label='Test',
                    color=C_INDEX_TEST_COLOR, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                )
                ax.bar(
                    x + gap, cal_ext, bar_w, label='External',
                    color=CAL_METRIC_EXTERNAL_COLOR, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                )
                finite_all = cal_train + cal_test + cal_ext
            else:
                bar_w, gap = 0.28, 0.22
                ax.bar(
                    x - gap, cal_train, bar_w, label='Train',
                    color=C_INDEX_TRAIN_COLOR, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                )
                ax.bar(
                    x + gap, cal_test, bar_w, label='Test',
                    color=C_INDEX_TEST_COLOR, edgecolor=_bar_edge_color(), linewidth=1.1, alpha=0.92,
                )
                finite_all = cal_train + cal_test

            ax.axhline(ideal, color=_ref_line_color(), linestyle='--', linewidth=1.1, alpha=0.7,
                       label=f'Ideal ({ideal:g})')
            ax.set_xticks(x)
            ax.set_xticklabels(cal_labels, rotation=0, ha='center', fontsize=7)
            ax.set_ylabel(ylabel)
            ax.set_title(f'{model_name} — {ylabel}')
            ax.yaxis.grid(True, linestyle='--', alpha=0.25)
            ax.set_axisbelow(True)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            if finite_all:
                lo = min(min(finite_all), ideal)
                hi = max(max(finite_all), ideal)
                pad = max(0.05, 0.12 * (hi - lo if hi > lo else 1.0))
                ax.set_ylim(lo - pad, hi + pad)
            ax.legend(loc='upper right', fontsize=8)
            bottom = self._c_index_bar_bottom_margin(cal_labels)
            fig.subplots_adjust(bottom=bottom, top=0.88)
            out_path = os.path.join(plots_dir, f'{stem}_train_test_comparison.png')
            _save_figure_white(fig, out_path)
            plt.close(fig)
            print(f'[SURVIVAL] Summary plot saved: {out_path}')

        cum_col = next(
            (c for c in ('Cumulative hazard | Test', 'Cumulative Hazard Test') if c in model_df.columns),
            None,
        )
        if cum_col:
            sub = model_df.dropna(subset=[cum_col]).copy()
            if not sub.empty:
                labels = [self._pipeline_combo_label(r) for _, r in sub.iterrows()]
                values = [float(r[cum_col]) for _, r in sub.iterrows()]
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.bar(range(len(labels)), values, color='#00b894', alpha=0.85)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=8)
                ax.set_ylabel('Cumulative hazard at last event (test)')
                ax.set_title(f'{model_name} — cumulative hazard (test)')
                bottom = self._c_index_bar_bottom_margin(labels)
                fig.subplots_adjust(bottom=bottom, top=0.88)
                _save_figure_white(
                    fig,
                    os.path.join(plots_dir, 'cumulative_hazard_test.png'),
                )
                plt.close(fig)

    def generate_combined_metrics_plots(self, output_folder: str) -> None:
        """Build per-model summary charts from Final_Results.csv (under each model folder)."""
        csv_path = os.path.join(output_folder, 'Final_Results.csv')
        if not os.path.exists(csv_path):
            self.logger.warning('Final_Results.csv not found for survival plots.')
            return

        df = pd.read_csv(csv_path)
        if df.empty:
            return

        model_col = 'Survival Model' if 'Survival Model' in df.columns else None
        if model_col is None:
            return

        skip_summary = {'Kaplan-Meier', 'Nelson-Aalen'}
        for model_name in df[model_col].dropna().astype(str).unique():
            if model_name in skip_summary:
                continue
            model_df = df[df[model_col].astype(str) == model_name].copy()
            if model_df.empty:
                continue
            model_dir = os.path.join(output_folder, str(model_name))
            self._generate_model_summary_plots(model_df, model_dir, model_name)
