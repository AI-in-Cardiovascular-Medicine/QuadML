# -*- coding: utf-8 -*-
"""
Live matplotlib rendering of regression diagnostic plots for VisualizationGUI.

``RegressionPlots`` styles and renders residual and prediction-error
diagnostics from caller-supplied ``y_true``/``y_pred``; it does not train
models or compute metrics. Categories: ``residuals_vs_predicted``,
``residual_distribution_hist``, ``residual_distribution_qq`` and
``prediction_error_distribution``, for Train, Test and/or External, alone,
overlaid in pairs or all three on one axes. Also saves PNGs and caches arrays
for live redraw. Styling follows the GUI theme (``PlottingConfig``,
``gui_theme``). Entry points: the ``draw_diagnostic_*_on_figure`` methods and
the ``plot_*`` PNG exporters.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import logging
from typing import Optional, Union, Dict, Tuple
import sys

# Add parent directory to path to import PlottingConfig
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.plots.plotting import PlottingConfig

_NORMALTEST_MIN_N = 8


def _normaltest_p_text(residuals) -> str:
    """D'Agostino normality p-value as text; 'n.a.' when the test is undefined."""
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size < _NORMALTEST_MIN_N:
        return f'n.a. (n<{_NORMALTEST_MIN_N})'
    if np.std(residuals) == 0:
        return 'n.a. (constant)'
    try:
        p_value = float(stats.normaltest(residuals)[1])
    except Exception:
        return 'n.a.'
    return f'{p_value:.4f}' if np.isfinite(p_value) else 'n.a.'


class RegressionPlots:
    """Class containing all regression-specific plotting functions"""

    _DIAGNOSTIC_TITLE_FONT_SIZE = 10
    _DIAGNOSTIC_TITLE_PAD = 8
    
    def __init__(self):
        """Initialize RegressionPlots class with configuration and logging"""
        self.config = PlottingConfig()
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        self.refresh_plot_theme()
        
        # Add handler if not already present
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def refresh_plot_theme(self) -> None:
        """Sync matplotlib styling with the current GUI light/dark theme."""
        from shared.gui.gui_theme import matplotlib_theme_tokens
        t = matplotlib_theme_tokens()
        self.config.background_color = t['axes']
        self.config.default_colors['text'] = t['text']
        self.config.default_colors['grid'] = t['grid']
        self.config.default_colors['background'] = t['figure']
        self.config.style_config.update({
            'figure.facecolor': t['figure'],
            'axes.facecolor': t['axes'],
            'axes.edgecolor': t['spine'],
            'xtick.color': t['tick'],
            'ytick.color': t['tick'],
            'text.color': t['text'],
            'grid.color': t['grid'],
            'legend.facecolor': t['legend_face'],
            'legend.edgecolor': t['legend_edge'],
        })
    
    def _validate_regression_inputs(self, y_true, y_pred, output_folder, subset='train'):
        """Validate regression plotting inputs"""
        errors = []
        
        # Check y_true
        if y_true is None:
            errors.append("y_true cannot be None")
        elif not isinstance(y_true, (pd.Series, np.ndarray, list)):
            errors.append("y_true must be pandas Series, numpy array, or list")
        elif len(y_true) == 0:
            errors.append("y_true cannot be empty")
        
        # Check y_pred
        if y_pred is None:
            errors.append("y_pred cannot be None")
        elif not isinstance(y_pred, (pd.Series, np.ndarray, list)):
            errors.append("y_pred must be pandas Series, numpy array, or list")
        elif len(y_pred) == 0:
            errors.append("y_pred cannot be empty")
        
        # Check lengths match
        if y_true is not None and y_pred is not None:
            if len(y_true) != len(y_pred):
                errors.append(f"y_true and y_pred must have same length (got {len(y_true)} and {len(y_pred)})")
        
        # Check output folder
        if not output_folder:
            errors.append("Output folder must be specified")
        elif not os.path.exists(output_folder):
            try:
                os.makedirs(output_folder, exist_ok=True)
            except Exception as e:
                errors.append(f"Cannot create output folder: {e}")
        
        # Check subset
        if subset not in self.config.valid_subsets:
            errors.append(f"Invalid subset '{subset}'. Must be one of: {self.config.valid_subsets}")
        
        if errors:
            raise ValueError(f"Regression plotting validation errors: {'; '.join(errors)}")
        
        return True
    
    def _create_base_plot(self, figsize=None, dpi=None, title="", xlabel="", ylabel="", style='modern'):
        """
        Create a themed matplotlib figure and axes for regression PNG exports.

        Uses ``PlottingConfig`` size/DPI defaults when omitted, applies the
        current GUI background and text colors, hides the top/right spines,
        disables the grid, and optionally sets title and axis labels.
        Returns ``(fig, ax)`` for callers that then draw diagnostics and save.
        """
        if figsize is None:
            figsize = self.config.default_figsize
        if dpi is None:
            dpi = self.config.default_dpi
            
        # Create figure with enhanced styling
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor=self.config.background_color)
        
        # Apply modern styling
        ax.set_facecolor(self.config.background_color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(self.config.default_colors['text'])
        ax.spines['bottom'].set_color(self.config.default_colors['text'])
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        
        ax.grid(False)
        
        # Enhanced typography
        if title:
            ax.set_title(title, fontsize=self.config.font_settings['title_size'], 
                        fontweight=self.config.font_settings['weight'],
                        color=self.config.default_colors['text'], pad=20)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=self.config.font_settings['label_size'],
                         color=self.config.default_colors['text'], fontweight='normal')
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=self.config.font_settings['label_size'],
                         color=self.config.default_colors['text'], fontweight='normal')
        
        # Enhanced tick styling
        ax.tick_params(axis='both', colors=self.config.default_colors['text'], 
                      labelsize=self.config.font_settings['tick_size'])
        
        return fig, ax
    
    def _save_plot(self, output_folder, filename, dpi=None):
        """Standardized plot saving with error handling"""
        if dpi is None:
            dpi = self.config.default_dpi
            
        try:
            output_path = os.path.join(output_folder, filename)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=self.config.background_color)
            plt.close()
            self.logger.info(f"Plot saved: {output_path}")
            return output_path
        except Exception as e:
            self.logger.error(f"Error saving plot '{filename}': {e}")
            plt.close()
            return None
    
    @staticmethod
    def _darken_hex_color(hex_color: str, factor: float = 0.75) -> str:
        color = hex_color.lstrip('#')
        if len(color) != 6:
            return '#c0392b'
        r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
        r = max(0, min(255, int(r * factor)))
        g = max(0, min(255, int(g * factor)))
        b = max(0, min(255, int(b * factor)))
        return f'#{r:02x}{g:02x}{b:02x}'

    _QQ_NORMAL_REFERENCE_LABEL = 'Normal reference'

    def _qq_reference_line_color(self) -> str:
        """Theme-aware color for the fitted-normal Q-Q reference line."""
        from shared.gui.gui_theme import matplotlib_theme_tokens
        t = matplotlib_theme_tokens()
        if str(t.get('figure', '')).lower() != '#ffffff':
            return t['tick']
        return '#636e72'

    @staticmethod
    def _qq_probplot(residuals):
        """Theoretical N(0,1) quantiles, ordered residuals, and OLS fit vs those quantiles."""
        residuals = np.asarray(residuals, dtype=float).ravel()
        (osm, osr), (slope, intercept, _r) = stats.probplot(residuals, dist='norm')
        return osm, osr, float(slope), float(intercept)

    def _draw_qq_normal_fit(
        self,
        ax,
        osm,
        slope: float,
        intercept: float,
        *,
        color: Optional[str] = None,
        linestyle: str = '-',
        label: Optional[str] = None,
    ) -> None:
        """Draw the reference line e = μ + σ z (SciPy probplot fit). This is the normality reference, not y = x."""
        osm = np.asarray(osm, dtype=float)
        if osm.size == 0:
            return
        fit_x = np.array([float(np.min(osm)), float(np.max(osm))])
        ax.plot(
            fit_x,
            slope * fit_x + intercept,
            color=color or self._qq_reference_line_color(),
            linewidth=2,
            linestyle=linestyle,
            label=self._QQ_NORMAL_REFERENCE_LABEL if label is None else label,
        )

    def _render_residuals_vs_predicted_axes(
        self,
        ax,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        dot_color: str = '#e74c3c',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Draw residuals vs predicted scatter on an existing axes."""
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        residuals = y_true - y_pred
        sizes = self._diagnostic_font_sizes(font_size)

        self._prepare_axes(
            ax,
            title=f'Residuals vs Predicted ({subset.title()})',
            xlabel='Predicted Values',
            ylabel='Residuals (True - Predicted)',
            font_size=font_size,
        )

        edge_color = self._darken_hex_color(dot_color)
        ax.scatter(
            y_pred, residuals, alpha=0.6, s=20,
            color=dot_color, edgecolors=edge_color, linewidths=0.2,
        )
        ax.axhline(y=0, color='black', linestyle='--', linewidth=2, alpha=0.8, label='Zero Residual')

        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        metrics_text = f'Mean Residual: {mean_residual:.4f}\nStd Residual: {std_residual:.4f}'
        ax.text(
            0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    @staticmethod
    def _diagnostic_font_sizes(font_size: Optional[int] = None) -> Dict[str, int]:
        if font_size is None:
            return {'label': 11, 'title': 10, 'legend': 6, 'tick': 10, 'annotation': 11}
        return {
            'label': font_size + 4,
            'title': font_size + 3,
            'legend': max(font_size, 6),
            'tick': font_size,
            'annotation': font_size + 4,
        }

    @staticmethod
    def _legend_loc(legend_position: Optional[str], *, default: str = 'upper right') -> str:
        if not legend_position:
            return default
        return {
            'Top Right': 'upper right',
            'Top Left': 'upper left',
            'Bottom Right': 'lower right',
            'Bottom Left': 'lower left',
            'Best': 'best',
        }.get(legend_position, default)

    def _prepare_axes(
        self,
        ax,
        *,
        title: str,
        xlabel: str,
        ylabel: str,
        font_size: Optional[int] = None,
    ) -> None:
        sizes = self._diagnostic_font_sizes(font_size)
        ax.set_facecolor(self.config.background_color)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        for spine in ('left', 'bottom'):
            ax.spines[spine].set_color(self.config.default_colors['text'])
            ax.spines[spine].set_linewidth(1.2)
        ax.grid(False)
        ax.set_title(
            title,
            fontsize=sizes['title'],
            fontweight='normal',
            color=self.config.default_colors['text'],
            pad=self._DIAGNOSTIC_TITLE_PAD,
        )
        ax.set_xlabel(
            xlabel,
            fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_ylabel(
            ylabel,
            fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.tick_params(
            axis='both',
            colors=self.config.default_colors['text'],
            labelsize=sizes['tick'],
        )

    def _regression_plot_cache_path(self, output_folder: str, safe_name: str) -> str:
        return os.path.join(output_folder, f'{safe_name}_plot_cache.npz')

    def save_diagnostic_plot_cache(
        self,
        output_folder: str,
        regressor_name: str,
        subset: str,
        y_true,
        y_pred,
    ) -> Optional[str]:
        """
        Persist y_true/y_pred once per subset for live Visualization redraw.

        All diagnostic PNG types share the same arrays, so callers should invoke
        this once per subset (not once per plot type).
        """
        safe_name = (regressor_name or '').replace(' ', '_')
        return self._save_diagnostic_arrays(
            output_folder, safe_name, subset, y_true, y_pred,
        )

    def _save_diagnostic_arrays(
        self,
        output_folder: str,
        safe_name: str,
        subset: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Optional[str]:
        """Merge one subset into ``{safe_name}_plot_cache.npz``; skip no-op rewrites."""
        if not output_folder:
            return None
        os.makedirs(output_folder, exist_ok=True)
        path = self._regression_plot_cache_path(output_folder, safe_name)
        y_true_arr = np.asarray(y_true, dtype=float).flatten()
        y_pred_arr = np.asarray(y_pred, dtype=float).flatten()
        true_key = f'{subset}::y_true'
        pred_key = f'{subset}::y_pred'

        merged: Dict[str, np.ndarray] = {}
        if os.path.isfile(path):
            try:
                with np.load(path, allow_pickle=True) as existing:
                    merged = {key: existing[key] for key in existing.files}
            except Exception:
                merged = {}

        if (
            true_key in merged
            and pred_key in merged
            and np.array_equal(np.asarray(merged[true_key]), y_true_arr)
            and np.array_equal(np.asarray(merged[pred_key]), y_pred_arr)
        ):
            return path

        merged[true_key] = y_true_arr
        merged[pred_key] = y_pred_arr
        np.savez(path, **merged)
        return path

    def draw_residuals_vs_predicted_on_figure(
        self,
        fig,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        dot_color: str = '#e74c3c',
        subplot_index: int = 1,
        subplot_count: int = 1,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Render residuals vs predicted on an existing matplotlib figure."""
        ax = fig.add_subplot(1, subplot_count, subplot_index) if subplot_count > 1 else fig.add_subplot(111)
        self._render_residuals_vs_predicted_axes(
            ax, y_true, y_pred, subset, dot_color=dot_color,
            font_size=font_size, legend_position=legend_position,
        )

    @staticmethod
    def _lowess_trend(x: np.ndarray, y: np.ndarray, frac: float = 0.65):
        """LOWESS-smoothed ``(x, y)`` trend, or ``(None, None)`` if it can't be computed."""
        x = np.asarray(x, dtype=float).flatten()
        y = np.asarray(y, dtype=float).flatten()
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        if x.size < 4:
            return None, None
        frac = float(min(1.0, max(frac, 4.0 / x.size)))
        try:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = np.asarray(lowess(y, x, frac=frac, it=0, return_sorted=True), dtype=float)
            if smoothed.ndim != 2 or smoothed.shape[0] < 2:
                return None, None
            return smoothed[:, 0], smoothed[:, 1]
        except Exception:
            return None, None

    def _render_actual_vs_predicted_axes(
        self,
        ax,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        dot_color: str = '#2ecc71',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Draw actual vs predicted scatter with a 45° reference line on an existing axes."""
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'True vs Predicted ({subset.title()})',
            xlabel='Predicted Values',
            ylabel='True Values',
            font_size=font_size,
        )
        edge_color = self._darken_hex_color(dot_color)
        ax.scatter(
            y_pred, y_true, alpha=0.6, s=20,
            color=dot_color, edgecolors=edge_color, linewidths=0.2,
        )
        lo = float(min(np.min(y_true), np.min(y_pred)))
        hi = float(max(np.max(y_true), np.max(y_pred)))
        pad = (hi - lo) * 0.04 if hi > lo else max(abs(hi), 1.0) * 0.05
        ax.plot(
            [lo - pad, hi + pad], [lo - pad, hi + pad],
            color='black', linestyle='--', linewidth=2, alpha=0.8, label='Perfect Fit (y = x)',
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        r2 = r2_score(y_true, y_pred)
        corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if y_true.size > 1 else float('nan')
        metrics_text = f'R²: {r2:.4f}\nPearson r: {corr:.4f}'
        ax.text(
            0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='lower right'),
            fontsize=sizes['legend'],
        )

    def _render_actual_vs_predicted_both(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test, y_pred_test,
        *,
        train_color: str,
        test_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """Overlay actual vs predicted for two splits on one axes."""
        y_true_train = np.array(y_true_train).flatten()
        y_pred_train = np.array(y_pred_train).flatten()
        y_true_test = np.array(y_true_test).flatten()
        y_pred_test = np.array(y_pred_test).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'True vs Predicted ({label_a} & {label_b})',
            xlabel='Predicted Values',
            ylabel='True Values',
            font_size=font_size,
        )
        dot_kw = dict(alpha=0.55, s=20, linewidths=0.2)
        ax.scatter(y_pred_train, y_true_train, color=train_color,
                   edgecolors=self._darken_hex_color(train_color), label=label_a, **dot_kw)
        ax.scatter(y_pred_test, y_true_test, color=test_color,
                   edgecolors=self._darken_hex_color(test_color), label=label_b, **dot_kw)
        lo = float(min(y_true_train.min(), y_pred_train.min(), y_true_test.min(), y_pred_test.min()))
        hi = float(max(y_true_train.max(), y_pred_train.max(), y_true_test.max(), y_pred_test.max()))
        pad = (hi - lo) * 0.04 if hi > lo else max(abs(hi), 1.0) * 0.05
        ax.plot(
            [lo - pad, hi + pad], [lo - pad, hi + pad],
            color='black', linestyle='--', linewidth=2, alpha=0.8, label='Perfect Fit (y = x)',
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        metrics_text = (
            f'{label_a} — R²: {r2_score(y_true_train, y_pred_train):.4f}\n'
            f'{label_b} — R²: {r2_score(y_true_test, y_pred_test):.4f}'
        )
        ax.text(
            0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='lower right'),
            fontsize=sizes['legend'],
        )

    def _render_actual_vs_predicted_triple(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test, y_pred_test,
        y_true_ext, y_pred_ext,
        *,
        train_color: str,
        test_color: str,
        ext_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Overlay actual vs predicted for Train, Test, and External on one axes."""
        y_true_train = np.array(y_true_train).flatten()
        y_pred_train = np.array(y_pred_train).flatten()
        y_true_test = np.array(y_true_test).flatten()
        y_pred_test = np.array(y_pred_test).flatten()
        y_true_ext = np.array(y_true_ext).flatten()
        y_pred_ext = np.array(y_pred_ext).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title='True vs Predicted (Train & Test & External)',
            xlabel='Predicted Values',
            ylabel='True Values',
            font_size=font_size,
        )
        dot_kw = dict(alpha=0.5, s=20, linewidths=0.2)
        ax.scatter(y_pred_train, y_true_train, color=train_color,
                   edgecolors=self._darken_hex_color(train_color), label='Train', **dot_kw)
        ax.scatter(y_pred_test, y_true_test, color=test_color,
                   edgecolors=self._darken_hex_color(test_color), label='Test', **dot_kw)
        ax.scatter(y_pred_ext, y_true_ext, color=ext_color,
                   edgecolors=self._darken_hex_color(ext_color), label='External', **dot_kw)
        lo = float(min(
            y_true_train.min(), y_pred_train.min(), y_true_test.min(), y_pred_test.min(),
            y_true_ext.min(), y_pred_ext.min(),
        ))
        hi = float(max(
            y_true_train.max(), y_pred_train.max(), y_true_test.max(), y_pred_test.max(),
            y_true_ext.max(), y_pred_ext.max(),
        ))
        pad = (hi - lo) * 0.04 if hi > lo else max(abs(hi), 1.0) * 0.05
        ax.plot(
            [lo - pad, hi + pad], [lo - pad, hi + pad],
            color='black', linestyle='--', linewidth=2, alpha=0.8, label='Perfect Fit (y = x)',
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        metrics_text = (
            f'Train — R²: {r2_score(y_true_train, y_pred_train):.4f}\n'
            f'Test  — R²: {r2_score(y_true_test, y_pred_test):.4f}\n'
            f'Ext   — R²: {r2_score(y_true_ext, y_pred_ext):.4f}'
        )
        ax.text(
            0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='lower right'),
            fontsize=sizes['legend'],
        )

    def _scale_location_values(self, y_true: np.ndarray, y_pred: np.ndarray):
        """``(y_pred, sqrt(|standardized residuals|))`` for one split."""
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        residuals = y_true - y_pred
        std = float(np.std(residuals))
        standardized = residuals / std if std > 0 else np.zeros_like(residuals)
        return y_pred, np.sqrt(np.abs(standardized))

    def _render_scale_location_axes(
        self,
        ax,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        dot_color: str = '#f39c12',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Draw √|standardized residuals| vs predicted, with a LOWESS trend, on an existing axes."""
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Scale-Location ({subset.title()})',
            xlabel='Predicted Values',
            ylabel='√|Standardized Residuals|',
            font_size=font_size,
        )
        x_vals, scale_loc = self._scale_location_values(y_true, y_pred)
        ax.scatter(
            x_vals, scale_loc, alpha=0.6, s=20,
            color=dot_color, edgecolors=self._darken_hex_color(dot_color), linewidths=0.2,
        )
        lx, ly = self._lowess_trend(x_vals, scale_loc)
        if lx is not None:
            ax.plot(
                lx, ly, color=self._darken_hex_color(dot_color, factor=0.55),
                linewidth=2.2, label='LOWESS trend',
            )
            ax.legend(
                loc=self._legend_loc(legend_position, default='upper right'),
                fontsize=sizes['legend'],
            )

    def _render_scale_location_both(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test, y_pred_test,
        *,
        train_color: str,
        test_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """Overlay scale-location for two splits on one axes."""
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Scale-Location ({label_a} & {label_b})',
            xlabel='Predicted Values',
            ylabel='√|Standardized Residuals|',
            font_size=font_size,
        )
        x_a, y_a = self._scale_location_values(y_true_train, y_pred_train)
        x_b, y_b = self._scale_location_values(y_true_test, y_pred_test)
        dot_kw = dict(alpha=0.55, s=20, linewidths=0.2)
        ax.scatter(x_a, y_a, color=train_color, edgecolors=self._darken_hex_color(train_color), label=label_a, **dot_kw)
        ax.scatter(x_b, y_b, color=test_color, edgecolors=self._darken_hex_color(test_color), label=label_b, **dot_kw)
        lx_a, ly_a = self._lowess_trend(x_a, y_a)
        if lx_a is not None:
            ax.plot(lx_a, ly_a, color=self._darken_hex_color(train_color, factor=0.55), linewidth=2.2, label=f'{label_a} LOWESS')
        lx_b, ly_b = self._lowess_trend(x_b, y_b)
        if lx_b is not None:
            ax.plot(lx_b, ly_b, color=self._darken_hex_color(test_color, factor=0.55), linewidth=2.2, label=f'{label_b} LOWESS')
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    def _render_scale_location_triple(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test, y_pred_test,
        y_true_ext, y_pred_ext,
        *,
        train_color: str,
        test_color: str,
        ext_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Overlay scale-location for Train, Test, and External on one axes."""
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title='Scale-Location (Train & Test & External)',
            xlabel='Predicted Values',
            ylabel='√|Standardized Residuals|',
            font_size=font_size,
        )
        x_tr, y_tr = self._scale_location_values(y_true_train, y_pred_train)
        x_te, y_te = self._scale_location_values(y_true_test, y_pred_test)
        x_ex, y_ex = self._scale_location_values(y_true_ext, y_pred_ext)
        dot_kw = dict(alpha=0.5, s=20, linewidths=0.2)
        ax.scatter(x_tr, y_tr, color=train_color, edgecolors=self._darken_hex_color(train_color), label='Train', **dot_kw)
        ax.scatter(x_te, y_te, color=test_color, edgecolors=self._darken_hex_color(test_color), label='Test', **dot_kw)
        ax.scatter(x_ex, y_ex, color=ext_color, edgecolors=self._darken_hex_color(ext_color), label='External', **dot_kw)
        for x_vals, y_vals, color, label in (
            (x_tr, y_tr, train_color, 'Train LOWESS'),
            (x_te, y_te, test_color, 'Test LOWESS'),
            (x_ex, y_ex, ext_color, 'External LOWESS'),
        ):
            lx, ly = self._lowess_trend(x_vals, y_vals)
            if lx is not None:
                ax.plot(lx, ly, color=self._darken_hex_color(color, factor=0.55), linewidth=2.2, label=label)
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    def _render_residuals_vs_feature_axes(
        self,
        ax,
        feature_values: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        feature_name: str,
        subset: str = 'train',
        *,
        dot_color: str = '#8e44ad',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Draw residuals against one feature, with a LOWESS trend, on an existing axes."""
        feature_values = np.asarray(feature_values, dtype=float).flatten()
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        residuals = y_true - y_pred
        finite = np.isfinite(feature_values) & np.isfinite(residuals)
        feature_values = feature_values[finite]
        residuals = residuals[finite]
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Residuals vs {feature_name} ({subset.title()})',
            xlabel=feature_name,
            ylabel='Residuals (True - Predicted)',
            font_size=font_size,
        )
        if feature_values.size == 0:
            ax.text(
                0.5, 0.5, f'No numeric values for "{feature_name}" in {subset.title()}.',
                ha='center', va='center', transform=ax.transAxes, fontsize=sizes['annotation'],
            )
            return
        ax.scatter(
            feature_values, residuals, alpha=0.6, s=20,
            color=dot_color, edgecolors=self._darken_hex_color(dot_color), linewidths=0.2,
        )
        ax.axhline(y=0, color='black', linestyle='--', linewidth=2, alpha=0.8, label='Zero Residual')
        lx, ly = self._lowess_trend(feature_values, residuals)
        if lx is not None:
            ax.plot(
                lx, ly, color=self._darken_hex_color(dot_color, factor=0.55),
                linewidth=2.2, label='LOWESS trend',
            )
        mean_residual = float(np.mean(residuals))
        std_residual = float(np.std(residuals))
        corr = float(np.corrcoef(feature_values, residuals)[0, 1]) if feature_values.size > 1 else float('nan')
        metrics_text = (
            f'Mean Residual: {mean_residual:.4f}\nStd Residual: {std_residual:.4f}\n'
            f'Corr with feature: {corr:.4f}'
        )
        ax.text(
            0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    def _render_residual_histogram_axes(
        self,
        ax,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        bar_color: str = '#3498db',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        residuals = y_true - y_pred
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Residual Distribution (Histogram) ({subset.title()})',
            xlabel='Residuals',
            ylabel='Frequency',
            font_size=font_size,
        )
        edge_color = self._darken_hex_color(bar_color)
        n, bins, _patches = ax.hist(
            residuals, bins=30, color=bar_color, edgecolor=edge_color,
            alpha=0.7, linewidth=1.2,
        )
        mu, sigma = np.mean(residuals), np.std(residuals)
        if sigma > 0:
            x = np.linspace(residuals.min(), residuals.max(), 100)
            normal_curve = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
            normal_curve = normal_curve * len(residuals) * (bins[1] - bins[0])
            ax.plot(x, normal_curve, 'r-', linewidth=2, label='Normal Distribution')
        ax.axvline(x=mu, color='green', linestyle='--', linewidth=2, alpha=0.8, label='Mean')
        metrics_text = (
            f'Mean: {mu:.4f}\nStd: {sigma:.4f}\n'
            f'Normality Test p-value: {_normaltest_p_text(residuals)}'
        )
        ax.text(
            0.95, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper left'),
            fontsize=sizes['legend'],
        )

    def _render_residual_qq_axes(
        self,
        ax,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        point_color: str = '#3498db',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        residuals = y_true - y_pred
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Q-Q Plot of Residuals ({subset.title()})',
            xlabel='Theoretical Quantiles',
            ylabel='Sample Quantiles',
            font_size=font_size,
        )
        osm, osr, slope, intercept = self._qq_probplot(residuals)
        edge_color = self._darken_hex_color(point_color)
        ax.scatter(
            osm, osr, color=point_color, edgecolors=edge_color,
            s=20, alpha=0.7, linewidths=0.2, label='_nolegend_',
        )
        self._draw_qq_normal_fit(ax, osm, slope, intercept)
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    def _render_prediction_error_axes(
        self,
        ax,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        bar_color: str = '#9b59b6',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        abs_errors = np.abs(y_true - y_pred)
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Absolute Error Distribution ({subset.title()})',
            xlabel='Absolute Error |True - Predicted|',
            ylabel='Frequency',
            font_size=font_size,
        )
        edge_color = self._darken_hex_color(bar_color)
        ax.hist(
            abs_errors, bins=30, color=bar_color, edgecolor=edge_color,
            alpha=0.7, linewidth=1.2,
        )
        mean_error = np.mean(abs_errors)
        median_error = np.median(abs_errors)
        std_error = np.std(abs_errors)
        ax.axvline(x=mean_error, color='red', linestyle='--', linewidth=2, alpha=0.8, label='Mean')
        ax.axvline(x=median_error, color='green', linestyle='--', linewidth=2, alpha=0.8, label='Median')
        metrics_text = (
            f'Mean Error: {mean_error:.4f}\n'
            f'Median Error: {median_error:.4f}\n'
            f'Std Error: {std_error:.4f}'
        )
        ax.text(
            0.95, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        legend_loc = self._legend_loc(legend_position, default='upper right')
        legend_kwargs = {'loc': legend_loc, 'fontsize': sizes['legend']}
        if legend_loc == 'upper right' and legend_position in (None, 'Top Right'):
            legend_kwargs['bbox_to_anchor'] = (0.98, 0.68)
        ax.legend(**legend_kwargs)

    def draw_diagnostic_on_figure(
        self,
        fig,
        category: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subset: str = 'train',
        *,
        plot_color: str = '#3498db',
        subplot_index: int = 1,
        subplot_count: int = 1,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """
        Draw one regression diagnostic for a single split onto ``fig``.

        ``category`` picks the renderer. With ``subplot_count`` > 1 the panel
        goes at ``subplot_index`` in a 1 x N row, else it fills the figure.
        Unknown categories show a message on the axes instead of raising.
        """
        ax = fig.add_subplot(1, subplot_count, subplot_index) if subplot_count > 1 else fig.add_subplot(111)
        category = (category or '').strip().lower()
        style_kwargs = {'font_size': font_size, 'legend_position': legend_position}
        if category == 'residuals_vs_predicted':
            self._render_residuals_vs_predicted_axes(
                ax, y_true, y_pred, subset, dot_color=plot_color, **style_kwargs,
            )
        elif category == 'residual_distribution_hist':
            self._render_residual_histogram_axes(
                ax, y_true, y_pred, subset, bar_color=plot_color, **style_kwargs,
            )
        elif category == 'residual_distribution_qq':
            self._render_residual_qq_axes(
                ax, y_true, y_pred, subset, point_color=plot_color, **style_kwargs,
            )
        elif category == 'prediction_error_distribution':
            self._render_prediction_error_axes(
                ax, y_true, y_pred, subset, bar_color=plot_color, **style_kwargs,
            )
        elif category == 'actual_vs_predicted':
            self._render_actual_vs_predicted_axes(
                ax, y_true, y_pred, subset, dot_color=plot_color, **style_kwargs,
            )
        elif category == 'scale_location':
            self._render_scale_location_axes(
                ax, y_true, y_pred, subset, dot_color=plot_color, **style_kwargs,
            )
        else:
            ax.text(0.5, 0.5, f'Unknown plot category: {category}', ha='center', va='center', transform=ax.transAxes)

    def _render_residuals_vs_predicted_both(
        self,
        ax,
        y_true_train: np.ndarray,
        y_pred_train: np.ndarray,
        y_true_test: np.ndarray,
        y_pred_test: np.ndarray,
        *,
        train_color: str,
        test_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """
        Overlay residuals (actual minus predicted) vs predicted for two splits.

        Adds a zero-residual line and per-split mean and std. ``label_a`` /
        ``label_b`` name the series (e.g. Train & Test, or Test & External).
        """
        y_true_train = np.array(y_true_train).flatten()
        y_pred_train = np.array(y_pred_train).flatten()
        y_true_test = np.array(y_true_test).flatten()
        y_pred_test = np.array(y_pred_test).flatten()
        res_train = y_true_train - y_pred_train
        res_test = y_true_test - y_pred_test

        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Residuals vs Predicted ({label_a} & {label_b})',
            xlabel='Predicted Values',
            ylabel='Residuals (True - Predicted)',
            font_size=font_size,
        )
        ax.scatter(
            y_pred_train, res_train, alpha=0.55, s=20,
            color=train_color, edgecolors=self._darken_hex_color(train_color),
            linewidths=0.2, label=label_a,
        )
        ax.scatter(
            y_pred_test, res_test, alpha=0.55, s=20,
            color=test_color, edgecolors=self._darken_hex_color(test_color),
            linewidths=0.2, label=label_b,
        )
        ax.axhline(y=0, color='black', linestyle='--', linewidth=2, alpha=0.8, label='Zero Residual')
        metrics_text = (
            f'{label_a} — Mean: {np.mean(res_train):.4f}, Std: {np.std(res_train):.4f}\n'
            f'{label_b} — Mean: {np.mean(res_test):.4f}, Std: {np.std(res_test):.4f}'
        )
        ax.text(
            0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    def _render_residual_histogram_both(
        self,
        ax,
        y_true_train: np.ndarray,
        y_pred_train: np.ndarray,
        y_true_test: np.ndarray,
        y_pred_test: np.ndarray,
        *,
        train_color: str,
        test_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """
        Overlay residual histograms for two splits on one axes.

        Computes residuals (actual − predicted) for each split, shares a
        common binning across both, draws mean lines, and annotates mean,
        std, and normality-test p-values per split. ``label_a`` / ``label_b``
        name the series; colors and legend placement come from the keyword args.
        """
        res_train = np.array(y_true_train).flatten() - np.array(y_pred_train).flatten()
        res_test = np.array(y_true_test).flatten() - np.array(y_pred_test).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Residual Distribution (Histogram) ({label_a} & {label_b})',
            xlabel='Residuals',
            ylabel='Frequency',
            font_size=font_size,
        )
        bins = np.histogram_bin_edges(np.concatenate([res_train, res_test]), bins=30)
        ax.hist(
            res_train, bins=bins, alpha=0.55, color=train_color,
            edgecolor=self._darken_hex_color(train_color), linewidth=1.0, label=label_a,
        )
        ax.hist(
            res_test, bins=bins, alpha=0.55, color=test_color,
            edgecolor=self._darken_hex_color(test_color), linewidth=1.0, label=label_b,
        )
        mu_tr, sigma_tr = np.mean(res_train), np.std(res_train)
        mu_te, sigma_te = np.mean(res_test), np.std(res_test)
        ax.axvline(x=mu_tr, color=train_color, linestyle='--', linewidth=2, alpha=0.9, label=f'{label_a} Mean')
        ax.axvline(x=mu_te, color=test_color, linestyle='--', linewidth=2, alpha=0.9, label=f'{label_b} Mean')
        p_tr = _normaltest_p_text(res_train)
        p_te = _normaltest_p_text(res_test)
        metrics_text = (
            f'{label_a} — Mean: {mu_tr:.4f}, Std: {sigma_tr:.4f}, p: {p_tr}\n'
            f'{label_b} — Mean: {mu_te:.4f}, Std: {sigma_te:.4f}, p: {p_te}'
        )
        ax.text(
            0.95, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper left'),
            fontsize=sizes['legend'],
        )

    def _render_residual_qq_both(
        self,
        ax,
        y_true_train: np.ndarray,
        y_pred_train: np.ndarray,
        y_true_test: np.ndarray,
        y_pred_test: np.ndarray,
        *,
        train_color: str,
        test_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """
        Overlay residual Q-Q plots for two splits on one axes.

        Compares residual quantiles to a normal distribution for each split
        (via ``stats.probplot``), scatters both series, and draws each split's
        fitted-normal line (μ + σ z). ``label_a`` / ``label_b`` name the
        series; colors and legend placement come from the keyword args.
        """
        res_train = np.array(y_true_train).flatten() - np.array(y_pred_train).flatten()
        res_test = np.array(y_true_test).flatten() - np.array(y_pred_test).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Q-Q Plot of Residuals ({label_a} & {label_b})',
            xlabel='Theoretical Quantiles',
            ylabel='Sample Quantiles',
            font_size=font_size,
        )
        osm_tr, osr_tr, slope_tr, intercept_tr = self._qq_probplot(res_train)
        osm_te, osr_te, slope_te, intercept_te = self._qq_probplot(res_test)
        ax.scatter(
            osm_tr, osr_tr, color=train_color, edgecolors=self._darken_hex_color(train_color),
            s=20, alpha=0.65, linewidths=0.2, label=label_a,
        )
        ax.scatter(
            osm_te, osr_te, color=test_color, edgecolors=self._darken_hex_color(test_color),
            s=20, alpha=0.65, linewidths=0.2, label=label_b,
        )
        self._draw_qq_normal_fit(
            ax, osm_tr, slope_tr, intercept_tr,
            color=train_color, linestyle='--',
        )
        self._draw_qq_normal_fit(
            ax, osm_te, slope_te, intercept_te,
            color=test_color, linestyle='--', label='_nolegend_',
        )
        ax.legend(
            loc=self._legend_loc(legend_position, default='upper right'),
            fontsize=sizes['legend'],
        )

    def _render_prediction_error_both(
        self,
        ax,
        y_true_train: np.ndarray,
        y_pred_train: np.ndarray,
        y_true_test: np.ndarray,
        y_pred_test: np.ndarray,
        *,
        train_color: str,
        test_color: str,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """
        Overlay absolute prediction-error histograms for two splits on one axes.

        Uses |actual − predicted| per split, shares a common binning, draws
        mean lines, and annotates mean, median, and std of absolute error for
        each series. ``label_a`` / ``label_b`` name the splits; colors and
        legend placement come from the keyword args.
        """
        err_train = np.abs(np.array(y_true_train).flatten() - np.array(y_pred_train).flatten())
        err_test = np.abs(np.array(y_true_test).flatten() - np.array(y_pred_test).flatten())
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title=f'Absolute Error Distribution ({label_a} & {label_b})',
            xlabel='Absolute Error |True - Predicted|',
            ylabel='Frequency',
            font_size=font_size,
        )
        bins = np.histogram_bin_edges(np.concatenate([err_train, err_test]), bins=30)
        ax.hist(
            err_train, bins=bins, alpha=0.55, color=train_color,
            edgecolor=self._darken_hex_color(train_color), linewidth=1.0, label=label_a,
        )
        ax.hist(
            err_test, bins=bins, alpha=0.55, color=test_color,
            edgecolor=self._darken_hex_color(test_color), linewidth=1.0, label=label_b,
        )
        mean_tr, median_tr, std_tr = np.mean(err_train), np.median(err_train), np.std(err_train)
        mean_te, median_te, std_te = np.mean(err_test), np.median(err_test), np.std(err_test)
        ax.axvline(x=mean_tr, color=train_color, linestyle='--', linewidth=2, alpha=0.9, label=f'{label_a} Mean')
        ax.axvline(x=mean_te, color=test_color, linestyle='--', linewidth=2, alpha=0.9, label=f'{label_b} Mean')
        metrics_text = (
            f'{label_a} — Mean: {mean_tr:.4f}, Median: {median_tr:.4f}, Std: {std_tr:.4f}\n'
            f'{label_b} — Mean: {mean_te:.4f}, Median: {median_te:.4f}, Std: {std_te:.4f}'
        )
        ax.text(
            0.95, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=sizes['annotation'], verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        )
        legend_loc = self._legend_loc(legend_position, default='upper right')
        legend_kwargs = {'loc': legend_loc, 'fontsize': sizes['legend']}
        if legend_loc == 'upper right' and legend_position in (None, 'Top Right'):
            legend_kwargs['bbox_to_anchor'] = (0.98, 0.62)
        ax.legend(**legend_kwargs)

    def _render_residuals_vs_predicted_triple(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test,  y_pred_test,
        y_true_ext,   y_pred_ext,
        *,
        train_color: str,
        test_color:  str,
        ext_color:   str,
        font_size:   Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        res_train = np.array(y_true_train).flatten() - np.array(y_pred_train).flatten()
        res_test  = np.array(y_true_test).flatten()  - np.array(y_pred_test).flatten()
        res_ext   = np.array(y_true_ext).flatten()   - np.array(y_pred_ext).flatten()
        y_pred_train = np.array(y_pred_train).flatten()
        y_pred_test  = np.array(y_pred_test).flatten()
        y_pred_ext   = np.array(y_pred_ext).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title='Residuals vs Predicted (Train & Test & External)',
            xlabel='Predicted Values',
            ylabel='Residuals (True - Predicted)',
            font_size=font_size,
        )
        dot_kw = dict(alpha=0.5, s=20, linewidths=0.2)
        ax.scatter(y_pred_train, res_train, color=train_color,
                   edgecolors=self._darken_hex_color(train_color), label='Train', **dot_kw)
        ax.scatter(y_pred_test,  res_test,  color=test_color,
                   edgecolors=self._darken_hex_color(test_color),  label='Test',  **dot_kw)
        ax.scatter(y_pred_ext,   res_ext,   color=ext_color,
                   edgecolors=self._darken_hex_color(ext_color),   label='External', **dot_kw)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=2, alpha=0.8, label='Zero Residual')
        metrics_text = (
            f'Train — Mean: {np.mean(res_train):.4f}, Std: {np.std(res_train):.4f}\n'
            f'Test  — Mean: {np.mean(res_test):.4f}, Std: {np.std(res_test):.4f}\n'
            f'Ext   — Mean: {np.mean(res_ext):.4f}, Std: {np.std(res_ext):.4f}'
        )
        ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
                fontsize=sizes['annotation'], verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.legend(loc=self._legend_loc(legend_position, default='upper right'),
                  fontsize=sizes['legend'])

    def _render_residual_histogram_triple(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test,  y_pred_test,
        y_true_ext,   y_pred_ext,
        *,
        train_color: str,
        test_color:  str,
        ext_color:   str,
        font_size:   Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        res_train = np.array(y_true_train).flatten() - np.array(y_pred_train).flatten()
        res_test  = np.array(y_true_test).flatten()  - np.array(y_pred_test).flatten()
        res_ext   = np.array(y_true_ext).flatten()   - np.array(y_pred_ext).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title='Residual Distribution (Histogram) (Train & Test & External)',
            xlabel='Residuals',
            ylabel='Frequency',
            font_size=font_size,
        )
        bins = np.histogram_bin_edges(np.concatenate([res_train, res_test, res_ext]), bins=30)
        ax.hist(res_train, bins=bins, alpha=0.45, color=train_color,
                edgecolor=self._darken_hex_color(train_color), linewidth=1.0, label='Train')
        ax.hist(res_test,  bins=bins, alpha=0.45, color=test_color,
                edgecolor=self._darken_hex_color(test_color),  linewidth=1.0, label='Test')
        ax.hist(res_ext,   bins=bins, alpha=0.45, color=ext_color,
                edgecolor=self._darken_hex_color(ext_color),   linewidth=1.0, label='External')
        mu_tr, sigma_tr = np.mean(res_train), np.std(res_train)
        mu_te, sigma_te = np.mean(res_test),  np.std(res_test)
        mu_ex, sigma_ex = np.mean(res_ext),   np.std(res_ext)
        ax.axvline(x=mu_tr, color=train_color, linestyle='--', linewidth=2, alpha=0.9, label='Train Mean')
        ax.axvline(x=mu_te, color=test_color,  linestyle='--', linewidth=2, alpha=0.9, label='Test Mean')
        ax.axvline(x=mu_ex, color=ext_color,   linestyle='--', linewidth=2, alpha=0.9, label='External Mean')
        p_tr = _normaltest_p_text(res_train)
        p_te = _normaltest_p_text(res_test)
        p_ex = _normaltest_p_text(res_ext)
        metrics_text = (
            f'Train — Mean: {mu_tr:.4f}, Std: {sigma_tr:.4f}, p: {p_tr}\n'
            f'Test  — Mean: {mu_te:.4f}, Std: {sigma_te:.4f}, p: {p_te}\n'
            f'Ext   — Mean: {mu_ex:.4f}, Std: {sigma_ex:.4f}, p: {p_ex}'
        )
        ax.text(0.95, 0.95, metrics_text, transform=ax.transAxes,
                fontsize=sizes['annotation'], verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.legend(loc=self._legend_loc(legend_position, default='upper left'),
                  fontsize=sizes['legend'])

    def _render_residual_qq_triple(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test,  y_pred_test,
        y_true_ext,   y_pred_ext,
        *,
        train_color: str,
        test_color:  str,
        ext_color:   str,
        font_size:   Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        res_train = np.array(y_true_train).flatten() - np.array(y_pred_train).flatten()
        res_test  = np.array(y_true_test).flatten()  - np.array(y_pred_test).flatten()
        res_ext   = np.array(y_true_ext).flatten()   - np.array(y_pred_ext).flatten()
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title='Q-Q Plot of Residuals (Train & Test & External)',
            xlabel='Theoretical Quantiles',
            ylabel='Sample Quantiles',
            font_size=font_size,
        )
        osm_tr, osr_tr, slope_tr, intercept_tr = self._qq_probplot(res_train)
        osm_te, osr_te, slope_te, intercept_te = self._qq_probplot(res_test)
        osm_ex, osr_ex, slope_ex, intercept_ex = self._qq_probplot(res_ext)
        dot_kw = dict(s=20, alpha=0.6, linewidths=0.2)
        ax.scatter(osm_tr, osr_tr, color=train_color,
                   edgecolors=self._darken_hex_color(train_color), label='Train', **dot_kw)
        ax.scatter(osm_te, osr_te, color=test_color,
                   edgecolors=self._darken_hex_color(test_color),  label='Test',  **dot_kw)
        ax.scatter(osm_ex, osr_ex, color=ext_color,
                   edgecolors=self._darken_hex_color(ext_color),   label='External', **dot_kw)
        self._draw_qq_normal_fit(
            ax, osm_tr, slope_tr, intercept_tr,
            color=train_color, linestyle='--',
        )
        self._draw_qq_normal_fit(
            ax, osm_te, slope_te, intercept_te,
            color=test_color, linestyle='--', label='_nolegend_',
        )
        self._draw_qq_normal_fit(
            ax, osm_ex, slope_ex, intercept_ex,
            color=ext_color, linestyle='--', label='_nolegend_',
        )
        ax.legend(loc=self._legend_loc(legend_position, default='upper right'),
                  fontsize=sizes['legend'])

    def _render_prediction_error_triple(
        self,
        ax,
        y_true_train, y_pred_train,
        y_true_test,  y_pred_test,
        y_true_ext,   y_pred_ext,
        *,
        train_color: str,
        test_color:  str,
        ext_color:   str,
        font_size:   Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        err_train = np.abs(np.array(y_true_train).flatten() - np.array(y_pred_train).flatten())
        err_test  = np.abs(np.array(y_true_test).flatten()  - np.array(y_pred_test).flatten())
        err_ext   = np.abs(np.array(y_true_ext).flatten()   - np.array(y_pred_ext).flatten())
        sizes = self._diagnostic_font_sizes(font_size)
        self._prepare_axes(
            ax,
            title='Absolute Error Distribution (Train & Test & External)',
            xlabel='Absolute Error |True - Predicted|',
            ylabel='Frequency',
            font_size=font_size,
        )
        bins = np.histogram_bin_edges(np.concatenate([err_train, err_test, err_ext]), bins=30)
        ax.hist(err_train, bins=bins, alpha=0.45, color=train_color,
                edgecolor=self._darken_hex_color(train_color), linewidth=1.0, label='Train')
        ax.hist(err_test,  bins=bins, alpha=0.45, color=test_color,
                edgecolor=self._darken_hex_color(test_color),  linewidth=1.0, label='Test')
        ax.hist(err_ext,   bins=bins, alpha=0.45, color=ext_color,
                edgecolor=self._darken_hex_color(ext_color),   linewidth=1.0, label='External')
        mean_tr, median_tr, std_tr = np.mean(err_train), np.median(err_train), np.std(err_train)
        mean_te, median_te, std_te = np.mean(err_test),  np.median(err_test),  np.std(err_test)
        mean_ex, median_ex, std_ex = np.mean(err_ext),   np.median(err_ext),   np.std(err_ext)
        ax.axvline(x=mean_tr, color=train_color, linestyle='--', linewidth=2, alpha=0.9, label='Train Mean')
        ax.axvline(x=mean_te, color=test_color,  linestyle='--', linewidth=2, alpha=0.9, label='Test Mean')
        ax.axvline(x=mean_ex, color=ext_color,   linestyle='--', linewidth=2, alpha=0.9, label='External Mean')
        metrics_text = (
            f'Train — Mean: {mean_tr:.4f}, Median: {median_tr:.4f}, Std: {std_tr:.4f}\n'
            f'Test  — Mean: {mean_te:.4f}, Median: {median_te:.4f}, Std: {std_te:.4f}\n'
            f'Ext   — Mean: {mean_ex:.4f}, Median: {median_ex:.4f}, Std: {std_ex:.4f}'
        )
        ax.text(0.95, 0.95, metrics_text, transform=ax.transAxes,
                fontsize=sizes['annotation'], verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.legend(loc=self._legend_loc(legend_position, default='upper right'),
                  fontsize=sizes['legend'])

    def draw_diagnostic_triple_on_figure(
        self,
        fig,
        category:     str,
        y_true_train, y_pred_train,
        y_true_test,  y_pred_test,
        y_true_ext,   y_pred_ext,
        *,
        train_color: str = '#36A2EB',
        test_color:  str = '#FF6384',
        ext_color:   str = '#16a085',
        font_size:   Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """Overlay Train, Test, and External on one axes."""
        ax = fig.add_subplot(111)
        category = (category or '').strip().lower()
        triple_kw = dict(
            train_color=train_color,
            test_color=test_color,
            ext_color=ext_color,
            font_size=font_size,
            legend_position=legend_position,
        )
        args = (ax, y_true_train, y_pred_train, y_true_test, y_pred_test, y_true_ext, y_pred_ext)
        if category == 'residuals_vs_predicted':
            self._render_residuals_vs_predicted_triple(*args, **triple_kw)
        elif category == 'residual_distribution_hist':
            self._render_residual_histogram_triple(*args, **triple_kw)
        elif category == 'residual_distribution_qq':
            self._render_residual_qq_triple(*args, **triple_kw)
        elif category == 'prediction_error_distribution':
            self._render_prediction_error_triple(*args, **triple_kw)
        elif category == 'actual_vs_predicted':
            self._render_actual_vs_predicted_triple(*args, **triple_kw)
        elif category == 'scale_location':
            self._render_scale_location_triple(*args, **triple_kw)
        else:
            ax.text(0.5, 0.5, f'Unknown plot category: {category}',
                    ha='center', va='center', transform=ax.transAxes)

    def draw_diagnostic_both_on_figure(
        self,
        fig,
        category: str,
        y_true_train: np.ndarray,
        y_pred_train: np.ndarray,
        y_true_test: np.ndarray,
        y_pred_test: np.ndarray,
        *,
        train_color: str = '#36A2EB',
        test_color: str = '#FF6384',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        label_a: str = 'Train',
        label_b: str = 'Test',
    ) -> None:
        """Overlay two splits on one axes (e.g. Train & Test, or Test & External)."""
        ax = fig.add_subplot(111)
        category = (category or '').strip().lower()
        style_kwargs = {
            'font_size': font_size,
            'legend_position': legend_position,
            'label_a': label_a,
            'label_b': label_b,
        }
        if category == 'residuals_vs_predicted':
            self._render_residuals_vs_predicted_both(
                ax, y_true_train, y_pred_train, y_true_test, y_pred_test,
                train_color=train_color, test_color=test_color, **style_kwargs,
            )
        elif category == 'residual_distribution_hist':
            self._render_residual_histogram_both(
                ax, y_true_train, y_pred_train, y_true_test, y_pred_test,
                train_color=train_color, test_color=test_color, **style_kwargs,
            )
        elif category == 'residual_distribution_qq':
            self._render_residual_qq_both(
                ax, y_true_train, y_pred_train, y_true_test, y_pred_test,
                train_color=train_color, test_color=test_color, **style_kwargs,
            )
        elif category == 'prediction_error_distribution':
            self._render_prediction_error_both(
                ax, y_true_train, y_pred_train, y_true_test, y_pred_test,
                train_color=train_color, test_color=test_color, **style_kwargs,
            )
        elif category == 'actual_vs_predicted':
            self._render_actual_vs_predicted_both(
                ax, y_true_train, y_pred_train, y_true_test, y_pred_test,
                train_color=train_color, test_color=test_color, **style_kwargs,
            )
        elif category == 'scale_location':
            self._render_scale_location_both(
                ax, y_true_train, y_pred_train, y_true_test, y_pred_test,
                train_color=train_color, test_color=test_color, **style_kwargs,
            )
        else:
            ax.text(
                0.5, 0.5, f'Unknown plot category: {category}',
                ha='center', va='center', transform=ax.transAxes,
            )

    def plot_residuals_vs_predicted(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     regressor_name: str, output_folder: str,
                                     subset: str = 'train') -> Optional[str]:
        """
        Plot residuals vs predicted values and save the plot.

        ``subset`` is train, test or external. Returns the saved file path, or
        None on failure.
        """
        try:
            self._validate_regression_inputs(y_true, y_pred, output_folder, subset)
            y_true = np.array(y_true).flatten()
            y_pred = np.array(y_pred).flatten()

            fig, ax = self._create_base_plot(
                figsize=(12, 10),
                title='',
                xlabel='',
                ylabel='',
            )
            self._render_residuals_vs_predicted_axes(ax, y_true, y_pred, subset)

            safe_name = regressor_name.replace(' ', '_')
            filename = f'residuals_vs_predicted_{safe_name}_{subset}.png'
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating residuals vs predicted plot: {e}")
            return None
    
    def plot_residual_distribution(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   regressor_name: str, output_folder: str,
                                   subset: str = 'train', plot_type: str = 'histogram') -> Optional[str]:
        """
        Plot the residual distribution (``plot_type`` 'histogram' or 'qq') and
        save it.

        ``subset`` is train, test or external. Returns the saved file path, or
        None on failure.
        """
        try:
            self._validate_regression_inputs(y_true, y_pred, output_folder, subset)
            
            y_true = np.array(y_true).flatten()
            y_pred = np.array(y_pred).flatten()
            safe_name = regressor_name.replace(' ', '_')
            fig, ax = self._create_base_plot(figsize=(12, 8), title='', xlabel='', ylabel='')

            if plot_type == 'histogram':
                self._render_residual_histogram_axes(ax, y_true, y_pred, subset)
                filename = f'residual_distribution_hist_{safe_name}_{subset}.png'
            elif plot_type == 'qq':
                self._render_residual_qq_axes(ax, y_true, y_pred, subset)
                filename = f'residual_distribution_qq_{safe_name}_{subset}.png'
            else:
                raise ValueError(f"Invalid plot_type: {plot_type}. Must be 'histogram' or 'qq'")

            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating residual distribution plot: {e}")
            return None
    
    def plot_prediction_error_distribution(self, y_true: np.ndarray, y_pred: np.ndarray,
                                           regressor_name: str, output_folder: str,
                                           subset: str = 'train') -> Optional[str]:
        """
        Plot the distribution of absolute prediction errors and save it.

        ``subset`` is train, test or external. Returns the saved file path, or
        None on failure.
        """
        try:
            self._validate_regression_inputs(y_true, y_pred, output_folder, subset)
            
            y_true = np.array(y_true).flatten()
            y_pred = np.array(y_pred).flatten()
            
            fig, ax = self._create_base_plot(figsize=(12, 8), title='', xlabel='', ylabel='')
            self._render_prediction_error_axes(ax, y_true, y_pred, subset)

            safe_name = regressor_name.replace(' ', '_')
            filename = f'prediction_error_distribution_{safe_name}_{subset}.png'
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating prediction error distribution plot: {e}")
            return None

