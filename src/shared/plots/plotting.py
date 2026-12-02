# -*- coding: utf-8 -*-
"""
Classification matplotlib plots saved during search and shown in Visualization.

Uses the Agg backend; files are saved at 300 DPI and shown at 100 DPI.
PlottingConfig holds palettes and fonts; Plotting draws ROC/PR curves,
confusion matrices, gains/lift, score separation, feature importance, metric
heatmaps and a few data plots. Curve arrays can be buffered into a per-pipeline
.npz cache and written once per combination, so the search does not rewrite
the cache after every plot. regression_plots reuses PlottingConfig.
"""
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, accuracy_score, auc
from matplotlib.colors import LinearSegmentedColormap
import logging
from typing import Optional, Union, Dict, List, Tuple

from shared.results.abbreviations import format_export_stem_display

PLOT_BACKGROUND_WHITE = '#FFFFFF'
DEFAULT_PLOT_DPI = 300       # Saved figures (results folder, exports)
DISPLAY_PLOT_DPI = 100       # On-screen GUI charts (matplotlib Qt canvas)
SAVED_HEATMAP_MIN_FIG_WIDTH = 9.0
SAVED_HEATMAP_MIN_FIG_HEIGHT = 8.0
SAVED_HEATMAP_MAX_FIG_WIDTH = 20.0
SAVED_HEATMAP_MAX_FIG_HEIGHT = 16.0


def _confusion_matrix_axis_labels(class_names, n_classes: int) -> List[str]:
    """Axis labels for confusion matrices using dataset class names when available."""
    names = list(class_names or [])
    if len(names) >= n_classes:
        return [str(names[i]) for i in range(n_classes)]
    return [f'Class {i}' for i in range(n_classes)]


def ensure_white_figure_background(fig=None) -> None:
    """Force figure and all axes (including colorbars) to a pure white background."""
    if fig is None:
        fig = plt.gcf()
    fig.patch.set_facecolor(PLOT_BACKGROUND_WHITE)
    for ax in fig.get_axes():
        ax.set_facecolor(PLOT_BACKGROUND_WHITE)
        patch = getattr(ax, 'patch', None)
        if patch is not None:
            patch.set_facecolor(PLOT_BACKGROUND_WHITE)


def pr_curve_prevalence(precision, recall) -> float:
    """Positive-class prevalence from a sklearn PR curve: the precision when every
    sample is called positive (lowest precision among points with recall 1)."""
    prec = np.asarray(precision, dtype=float).ravel()
    rec = np.asarray(recall, dtype=float).ravel()
    if prec.size == 0 or prec.size != rec.size:
        return float('nan')
    at_full = np.isfinite(prec) & (rec >= 1.0 - 1e-9)
    return float(np.min(prec[at_full])) if np.any(at_full) else float('nan')


def draw_pr_no_skill_lines(ax, curves, linewidth: float = 1.2) -> None:
    """No-skill reference for PR plots: horizontal line at precision = prevalence.

    ``curves`` is a sequence of ``(precision, recall, color, name)``. One grey line
    when all curves share the prevalence, otherwise one dashed line per curve in its
    colour (named in the legend for up to three curves).
    """
    prevalences = []
    for precision, recall, color, name in curves:
        p = pr_curve_prevalence(precision, recall)
        if np.isfinite(p):
            prevalences.append((p, color, name))
    if not prevalences:
        return
    if len({round(p, 3) for p, _, _ in prevalences}) == 1:
        p = prevalences[0][0]
        ax.axhline(
            p, color='#8a8a8a', linestyle='--', linewidth=linewidth, alpha=0.75,
            label=f'No skill (prevalence = {p:.2f})', zorder=1,
        )
        return
    labelled = len(prevalences) <= 3
    for p, color, name in prevalences:
        ax.axhline(
            p, color=color, linestyle='--', linewidth=linewidth, alpha=0.6, zorder=1,
            label=f'No skill, {name} ({p:.2f})' if labelled and name else '_nolegend_',
        )


class PlottingConfig:
    """Configuration class for plotting parameters with modern styling"""
    
    def __init__(self):
        # Enhanced figure settings
        self.default_figsize = (12, 8)
        self.default_dpi = DEFAULT_PLOT_DPI
        self.background_color = '#FFFFFF'
        self.grid_alpha = 0.3
        
        # Modern color palettes - Updated with lighter colors
        self.default_colors = {
            'roc': '#87CEEB',  # Light sky blue (lighter than coral red)
            'pr': '#98FB98',   # Light green (lighter than turquoise)
            'confusion': 'Blues',  # Light blue colormap (lighter than RdYlBu_r)
            'heatmap': 'YlOrRd',  # Light yellow-orange-red colormap (lighter than viridis)
            'feature_importance': '#DDA0DD',  # Light plum (lighter than purple)
            'optimal_threshold': '#FFB6C1',  # Light pink (lighter than orange)
            'grid': '#E0E0E0',  # Light gray
            'text': '#2D3436',  # Dark gray
            'background': '#FFFFFF'  # White
        }
        
        # Professional color schemes - Updated with lighter colors
        self.color_palettes = {
            'modern': ['#87CEEB', '#98FB98', '#DDA0DD', '#FFB6C1', '#F0E68C', '#E6E6FA'],
            'professional': ['#B0E0E6', '#F0F8FF', '#F5F5DC', '#FFE4E1', '#E6E6FA', '#F0FFF0'],
            'pastel': ['#FFB3BA', '#BAFFC9', '#BAE1FF', '#FFFFBA', '#FFB3F7', '#B3FFBA'],
            'light': ['#E6F3FF', '#F0FFF0', '#FFF0F5', '#F0F8FF', '#FFF8DC', '#F5F5F5']
        }
        
        # Typography settings
        self.font_settings = {
            'family': 'DejaVu Sans',  # Clean, readable font
            'title_size': 16,
            'label_size': 12,
            'tick_size': 10,
            'legend_size': 11,
            'weight': 'bold'
        }
        
        # Plot-specific settings
        self.max_features_bitmap = 15
        self.top_n_features = 20
        self.valid_subsets = ['train', 'test', 'validation', 'eval', 'external']
        
        # Style configurations
        self.style_config = {
            'figure.facecolor': self.background_color,
            'axes.facecolor': self.background_color,
            'axes.edgecolor': '#CCCCCC',
            'axes.linewidth': 1.2,
            'axes.grid': False,
            'grid.alpha': self.grid_alpha,
            'grid.color': self.default_colors['grid'],
            'grid.linestyle': '--',
            'grid.linewidth': 0.8,
            'xtick.color': self.default_colors['text'],
            'ytick.color': self.default_colors['text'],
            'text.color': self.default_colors['text'],
            'font.family': self.font_settings['family'],
            'font.size': self.font_settings['label_size'],
            'legend.frameon': True,
            'legend.facecolor': self.background_color,
            'legend.edgecolor': '#CCCCCC',
            'legend.framealpha': 0.9,
            'legend.shadow': True,
            'savefig.facecolor': self.background_color,
            'savefig.edgecolor': 'none',
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1
        }
        
        self._apply_style()

    def savefig_kwargs(self, **overrides):
        """Keyword arguments for saving figures with a white background."""
        kwargs = {
            'bbox_inches': 'tight',
            'facecolor': self.background_color,
            'edgecolor': 'none',
            'dpi': self.default_dpi,
        }
        kwargs.update(overrides)
        return kwargs
    
    def _apply_style(self):
        """Apply the configured style to matplotlib"""
        try:
            import matplotlib.pyplot as plt
            plt.rcParams.update(self.style_config)
        except Exception as e:
            print(f"Warning: Could not apply style configuration: {e}")
    
    def get_color_palette(self, palette_name='modern'):
        """Get a specific color palette"""
        return self.color_palettes.get(palette_name, self.color_palettes['modern'])
    
    def get_plot_colors(self, plot_type='default'):
        """Get colors for specific plot types"""
        color_mapping = {
            'roc': self.default_colors['roc'],
            'precision_recall': self.default_colors['pr'],
            'confusion_matrix': self.default_colors['confusion'],
            'heatmap': self.default_colors['heatmap'],
            'feature_importance': self.default_colors['feature_importance'],
            'optimal_threshold': self.default_colors['optimal_threshold']
        }
        return color_mapping.get(plot_type, self.default_colors['roc'])


# Apply white matplotlib defaults when this module is imported.
_DEFAULT_PLOT_CONFIG = PlottingConfig()


"""Different plots and figures of metrics like ROC, AUC, Confusion Matrix"""
class Plotting:

    _PIPELINE_PLOT_TITLE_FONT_SIZE = 10
    _PIPELINE_PLOT_TITLE_PAD = 8
    _CURVE_LINEWIDTH = 1.8
    _CURVE_FILL_ALPHA = 0.10
    _REFERENCE_LINEWIDTH = 1.2
    _OPTIMAL_MARKER_SIZE = 72

    def __init__(self):
        """Initialize Plotting class with configuration and logging"""
        self.config = PlottingConfig()
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        # Add handler if not already present
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Buffered plot-cache writes: collect fields, then write each path once on flush.
        self._plot_cache_batch_active = False
        self._plot_cache_batch: Dict[str, Dict[str, np.ndarray]] = {}

    def _pipeline_subset_title(self, subset: str) -> str:
        """Short, light title for per-pipeline saved plots (pipeline id is in the dialog)."""
        return subset.capitalize()

    @staticmethod
    def _classification_safe_plot_key(clf: str) -> str:
        return (clf or '').replace(' ', '_')

    @staticmethod
    def _windows_safe_path(path: str) -> str:
        """Enable long Windows paths when the full save path would exceed MAX_PATH."""
        abs_path = os.path.abspath(path)
        if os.name == 'nt' and len(abs_path) >= 240 and not abs_path.startswith('\\\\?\\'):
            return '\\\\?\\' + abs_path
        return abs_path

    @staticmethod
    def _pipeline_plot_filename(
        clf: str,
        stem: str,
        subset: str,
        output_folder: str = '',
    ) -> str:
        """Build a PNG filename; shorten only when the full path would be too long on Windows."""
        filename = f"{clf}_{stem}_{subset}.png"
        if not output_folder:
            return filename
        full_path = os.path.join(output_folder, filename)
        if os.name != 'nt' or len(os.path.abspath(full_path)) < 240:
            return filename
        digest = hashlib.md5((clf or '').encode('utf-8')).hexdigest()[:12]
        prefix = Plotting._classification_safe_plot_key(clf)[:72]
        return f"{prefix}_{digest}_{stem}_{subset}.png"

    @staticmethod
    def _classification_plot_cache_path(output_folder: str, clf: str) -> str:
        safe = Plotting._classification_safe_plot_key(clf)
        return os.path.join(output_folder, f'{safe}_plot_cache.npz')

    @staticmethod
    def _plot_cache_field_key(subset: str, category: str, name: str) -> str:
        return f'{subset}::{category}::{name}'

    def begin_classification_plot_cache_batch(self) -> None:
        """Start buffering classification plot-cache fields (one disk write per path on flush)."""
        self._plot_cache_batch_active = True
        self._plot_cache_batch = {}

    def flush_classification_plot_cache_batch(self) -> None:
        """Write all buffered classification plot-cache fields (one load+save per cache path)."""
        if not self._plot_cache_batch_active:
            return
        try:
            for path, pending in self._plot_cache_batch.items():
                if not pending:
                    continue
                try:
                    merged = self._load_classification_plot_cache(path)
                    merged.update(pending)
                    self._write_classification_plot_cache(path, merged)
                    self.logger.info(f'Flushed classification plot cache: {path}')
                except Exception as exc:
                    self.logger.warning(f'Could not flush plot cache {path}: {exc}')
        finally:
            self._plot_cache_batch_active = False
            self._plot_cache_batch = {}

    def classification_plot_cache_batch(self):
        """Context manager: buffer NPZ updates during a combo, flush once at the end."""
        from contextlib import contextmanager

        @contextmanager
        def _batch():
            self.begin_classification_plot_cache_batch()
            try:
                yield self
            finally:
                self.flush_classification_plot_cache_batch()

        return _batch()

    def _load_classification_plot_cache(self, path: str) -> Dict[str, np.ndarray]:
        """Load an existing classification plot-cache NPZ into a mutable dict."""
        merged: Dict[str, np.ndarray] = {}
        if not path or not os.path.isfile(path):
            return merged
        try:
            with np.load(path, allow_pickle=True) as existing:
                merged = {
                    key: np.array(existing[key], copy=True)
                    for key in existing.files
                }
        except Exception as exc:
            self.logger.warning(f'Could not read plot cache {path}: {exc}')
        return merged

    def _write_classification_plot_cache(
        self,
        path: str,
        arrays: Dict[str, np.ndarray],
    ) -> None:
        """Overwrite ``path`` with the given field map (caller merges as needed)."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        np.savez(path, **arrays)

    def _save_classification_plot_arrays(
        self,
        output_folder: str,
        category: str,
        clf: str,
        subset: str,
        **arrays,
    ) -> None:
        """
        Merge curve/CM arrays into one per-pipeline plot cache (.npz).

        When a batch is active (see ``begin_classification_plot_cache_batch``), fields are
        buffered in memory and written once on flush, which avoids a load/merge/save
        for every plot type and subset in a combination.
        """
        try:
            path = self._classification_plot_cache_path(output_folder, clf)
            updates: Dict[str, np.ndarray] = {}
            for name, value in arrays.items():
                field_key = self._plot_cache_field_key(subset, category, name)
                updates[field_key] = (
                    value if isinstance(value, np.ndarray) else np.asarray(value)
                )
            if not updates:
                return

            if self._plot_cache_batch_active:
                bucket = self._plot_cache_batch.setdefault(path, {})
                bucket.update(updates)
                return

            merged = self._load_classification_plot_cache(path)
            merged.update(updates)
            self._write_classification_plot_cache(path, merged)
            self.logger.info(f'Updated classification plot cache: {path}')
        except Exception as exc:
            self.logger.warning(f'Could not save classification plot arrays for {clf}: {exc}')

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        hex_color = (hex_color or '#000000').lstrip('#')
        if len(hex_color) == 3:
            hex_color = ''.join(ch * 2 for ch in hex_color)
        return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))

    @classmethod
    def blend_hex(cls, color: str, other: str, ratio: float) -> str:
        """Blend two hex colors; ratio is the fraction of `color`."""
        ratio = max(0.0, min(1.0, float(ratio)))
        r1, g1, b1 = cls._hex_to_rgb(color)
        r2, g2, b2 = cls._hex_to_rgb(other)
        r = int(round(r1 * ratio + r2 * (1.0 - ratio)))
        g = int(round(g1 * ratio + g2 * (1.0 - ratio)))
        b = int(round(b1 * ratio + b2 * (1.0 - ratio)))
        return f'#{r:02x}{g:02x}{b:02x}'

    @classmethod
    def confusion_colormap(cls, accent: Optional[str] = None) -> LinearSegmentedColormap:
        """Sequential CM colormap with a tinted floor (avoids large white cells)."""
        if accent:
            stops = [
                cls.blend_hex(accent, '#ffffff', 0.18),
                cls.blend_hex(accent, '#ffffff', 0.48),
                accent,
            ]
        else:
            stops = ['#d4e8f4', '#8ec0dc', '#3d85ad', '#1f4f73']
        return LinearSegmentedColormap.from_list('classification_cm', stops, N=256)

    def _validate_plotting_inputs(self, data, output_folder, subset='train'):
        """Validate common plotting inputs"""
        errors = []
        
        # Check data
        if data is None:
            errors.append("Data cannot be None")
        elif not isinstance(data, (pd.DataFrame, np.ndarray)):
            errors.append("Data must be pandas DataFrame or numpy array")
        elif len(data) == 0:
            errors.append("Data cannot be empty")
        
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
            raise ValueError(f"Plotting validation errors: {'; '.join(errors)}")
        
        return True

    def _create_base_plot(self, figsize=None, dpi=None, title="", xlabel="", ylabel="", style='modern'):
        """Create a standardized base plot with modern styling and professional appearance"""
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
        
        return ax

    def _save_plot(self, output_folder, filename, dpi=None):
        """Standardized plot saving with error handling"""
        if dpi is None:
            dpi = self.config.default_dpi
            
        try:
            output_path = self._windows_safe_path(os.path.join(output_folder, filename))
            ensure_white_figure_background()
            save_kwargs = self.config.savefig_kwargs()
            if dpi is not None:
                save_kwargs['dpi'] = dpi
            plt.savefig(output_path, **save_kwargs)
            plt.close()
            self.logger.info(f"Plot saved: {output_path}")
            print(f"[PLOT] Saved: {output_path}")
            return output_path
        except Exception as e:
            self.logger.error(f"Error saving plot '{filename}': {e}")
            print(f"[PLOT] Failed to save '{filename}' in {output_folder}: {e}")
            plt.close()
            return None

    """AUC-ROC curve of each combination"""
    def plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, clf: str, 
                       output_folder: str, optimal_thresh_index: Optional[int] = None, 
                       subset: str = 'train',
                       threshold_marker_label: Optional[str] = None) -> Optional[str]:
        """Plot a ROC curve (binary classification only).

        Args:
            optimal_thresh_index: Index of the threshold marker on the curve
            threshold_marker_label: Marker legend text; defaults to Optimal
                Threshold on Train and Decision threshold p_t from Train on
                Test/External.

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs - ROC curves are only for binary classification
            if fpr is None or tpr is None:
                self.logger.info(f"FPR or TPR data is None for {clf} - skipping ROC plot (binary classification only)")
                return None
                
            if len(fpr) != len(tpr):
                self.logger.error(f"FPR and TPR arrays have different lengths for {clf}")
                return None
                
            if optimal_thresh_index is not None:
                if optimal_thresh_index < 0 or optimal_thresh_index >= len(fpr):
                    self.logger.warning(f"Invalid optimal_thresh_index {optimal_thresh_index} for {clf}")
                    optimal_thresh_index = None
            
            # Create enhanced plot
            fig, ax = plt.subplots(figsize=(12, 10), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            
            # Remove top and right spines for modern look
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color(self.config.default_colors['text'])
            ax.spines['bottom'].set_color(self.config.default_colors['text'])
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            
            ax.grid(False)
            
            auc_score = metrics.auc(fpr, tpr)
            
            roc_color = self.config.default_colors['roc']
            ax.plot(
                fpr, tpr, color=roc_color,
                linewidth=self._CURVE_LINEWIDTH,
                label=f'ROC Curve (AUC = {auc_score:.3f})',
                alpha=0.95, zorder=3,
            )
            ax.plot(
                [0, 1], [0, 1], color='#8a8a8a', linestyle='--',
                linewidth=self._REFERENCE_LINEWIDTH,
                alpha=0.75, label='Random Classifier', zorder=1,
            )
            if optimal_thresh_index is not None:
                subset_key = str(subset or 'train').strip().lower()
                if threshold_marker_label:
                    marker_label = threshold_marker_label
                elif subset_key in ('test', 'external'):
                    marker_label = 'Decision threshold p_t (from Train)'
                else:
                    marker_label = 'Optimal Threshold'
                ax.scatter(
                    fpr[optimal_thresh_index], tpr[optimal_thresh_index],
                    color=self.config.default_colors['optimal_threshold'],
                    marker='o', s=self._OPTIMAL_MARKER_SIZE, alpha=0.9,
                    label=marker_label, zorder=4,
                    edgecolors='white', linewidth=1.2,
                )
            
            # Enhanced labels and title
            ax.set_xlabel('False Positive Rate', fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_title(
                self._pipeline_subset_title(subset),
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            
            # Enhanced legend
            legend = ax.legend(loc='lower right', fontsize=12, frameon=True,
                             facecolor=self.config.background_color, 
                             edgecolor='#CCCCCC', framealpha=0.9)
            legend.get_frame().set_linewidth(1.2)
            
            # Enhanced tick styling
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], 
                          labelsize=12, width=1.2, length=6)
            
            # Set limits with padding
            ax.set_xlim([-0.02, 1.02])
            ax.set_ylim([-0.02, 1.02])
            
            # Add subtle background pattern
            ax.set_axisbelow(True)
            
            plt.tight_layout()
            
            self._save_classification_plot_arrays(
                output_folder, 'roc_curve', clf, subset,
                fpr=np.asarray(fpr, dtype=float),
                tpr=np.asarray(tpr, dtype=float),
                auc=np.array([float(auc_score)]),
            )
            filename = self._pipeline_plot_filename(clf, 'roc_curve', subset, output_folder)
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating ROC curve for {clf}: {e}")
            return None

    def plot_multiclass_roc_ovr(
        self,
        fpr_ovr: List,
        tpr_ovr: List,
        auc_ovr: List,
        macro_auc: Optional[float],
        class_names: List,
        clf: str,
        output_folder: str,
        subset: str = 'train',
    ) -> Optional[str]:
        """One-vs-rest ROC curves for multi-class classification."""
        try:
            if not fpr_ovr or not tpr_ovr:
                self.logger.info(f"No OvR ROC data for {clf} — skipping")
                return None

            fig, ax = plt.subplots(figsize=(12, 10), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            for spine in ('left', 'bottom'):
                ax.spines[spine].set_color(self.config.default_colors['text'])
                ax.spines[spine].set_linewidth(1.2)
            ax.grid(False)

            colors = plt.cm.tab10.colors
            n_classes = len(fpr_ovr)
            for i in range(n_classes):
                if i >= len(tpr_ovr) or fpr_ovr[i] is None or tpr_ovr[i] is None:
                    continue
                fpr_i = np.asarray(fpr_ovr[i], dtype=float).flatten()
                tpr_i = np.asarray(tpr_ovr[i], dtype=float).flatten()
                if fpr_i.size == 0 or tpr_i.size == 0:
                    continue
                label = (
                    f'{class_names[i]} (AUC = {auc_ovr[i]:.3f})'
                    if auc_ovr and i < len(auc_ovr) and auc_ovr[i] is not None
                    and i < len(class_names)
                    else (
                        f'Class {i} (AUC = {auc_ovr[i]:.3f})'
                        if auc_ovr and i < len(auc_ovr) and auc_ovr[i] is not None
                        else (class_names[i] if i < len(class_names) else f'Class {i}')
                    )
                )
                ax.plot(
                    fpr_i, tpr_i, color=colors[i % len(colors)],
                    linewidth=self._CURVE_LINEWIDTH, label=label, alpha=0.92, zorder=3,
                )

            ax.plot(
                [0, 1], [0, 1], color='#8a8a8a', linestyle='--',
                linewidth=self._REFERENCE_LINEWIDTH, alpha=0.75, zorder=1,
            )
            ax.set_xlabel('False Positive Rate', fontsize=14,
                          color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=14,
                          color=self.config.default_colors['text'], fontweight='normal')
            title = self._pipeline_subset_title(subset)
            if macro_auc is not None:
                try:
                    title += f'\nMacro AUC = {float(macro_auc):.3f}'
                except (TypeError, ValueError):
                    pass
            ax.set_title(
                title,
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            ax.legend(loc='lower right', fontsize=10, frameon=True,
                      facecolor=self.config.background_color, edgecolor='#CCCCCC', framealpha=0.9)
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], labelsize=12)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            plt.tight_layout()

            safe_fpr = [np.asarray(x, dtype=float) if x is not None else np.array([]) for x in fpr_ovr]
            safe_tpr = [np.asarray(x, dtype=float) if x is not None else np.array([]) for x in tpr_ovr]
            safe_auc = np.asarray(
                [float(a) if a is not None else np.nan for a in (auc_ovr or [])],
                dtype=float,
            )
            self._save_classification_plot_arrays(
                output_folder, 'roc_curve_ovr', clf, subset,
                fpr_ovr=np.array(safe_fpr, dtype=object),
                tpr_ovr=np.array(safe_tpr, dtype=object),
                auc_ovr=safe_auc,
                macro_auc=np.array([float(macro_auc) if macro_auc is not None else np.nan]),
                class_names=np.array(list(class_names or []), dtype=object),
            )
            filename = self._pipeline_plot_filename(clf, 'roc_curve', subset, output_folder)
            return self._save_plot(output_folder, filename)
        except Exception as e:
            self.logger.error(f"Error creating multi-class ROC for {clf}: {e}")
            return None

    def plot_multiclass_pr_ovr(
        self,
        precision_ovr: List,
        recall_ovr: List,
        ap_ovr: List,
        macro_ap: Optional[float],
        class_names: List,
        clf: str,
        output_folder: str,
        subset: str = 'train',
    ) -> Optional[str]:
        """One-vs-rest Precision-Recall curves for multi-class classification."""
        try:
            if not precision_ovr or not recall_ovr:
                self.logger.info(f"No OvR PR data for {clf} — skipping")
                return None

            fig, ax = plt.subplots(figsize=(12, 10), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            for spine in ('left', 'bottom'):
                ax.spines[spine].set_color(self.config.default_colors['text'])
                ax.spines[spine].set_linewidth(1.2)
            ax.grid(False)

            colors = plt.cm.tab10.colors
            n_classes = len(precision_ovr)
            no_skill = []
            for i in range(n_classes):
                if i >= len(recall_ovr) or precision_ovr[i] is None or recall_ovr[i] is None:
                    continue
                prec_i = np.asarray(precision_ovr[i], dtype=float).flatten()
                rec_i = np.asarray(recall_ovr[i], dtype=float).flatten()
                if prec_i.size == 0 or rec_i.size == 0:
                    continue
                name = class_names[i] if i < len(class_names) else f'Class {i}'
                if ap_ovr and i < len(ap_ovr) and ap_ovr[i] is not None:
                    try:
                        label = f'{name} (AP = {float(ap_ovr[i]):.3f})'
                    except (TypeError, ValueError):
                        label = str(name)
                else:
                    label = str(name)
                ax.plot(
                    rec_i, prec_i, color=colors[i % len(colors)],
                    linewidth=self._CURVE_LINEWIDTH, label=label, alpha=0.92, zorder=3,
                )
                no_skill.append((prec_i, rec_i, colors[i % len(colors)], str(name)))

            draw_pr_no_skill_lines(ax, no_skill, self._REFERENCE_LINEWIDTH)
            ax.set_xlabel('Recall (Sensitivity)', fontsize=14,
                          color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel('Precision (PPV)', fontsize=14,
                          color=self.config.default_colors['text'], fontweight='normal')
            title = self._pipeline_subset_title(subset)
            if macro_ap is not None:
                try:
                    title += f'\nMacro AP = {float(macro_ap):.3f}'
                except (TypeError, ValueError):
                    pass
            ax.set_title(
                title,
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            ax.legend(loc='lower left', fontsize=10, frameon=True,
                      facecolor=self.config.background_color, edgecolor='#CCCCCC', framealpha=0.9)
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], labelsize=12)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            plt.tight_layout()

            safe_p = [np.asarray(x, dtype=float) if x is not None else np.array([]) for x in precision_ovr]
            safe_r = [np.asarray(x, dtype=float) if x is not None else np.array([]) for x in recall_ovr]
            safe_ap = np.asarray(
                [float(a) if a is not None else np.nan for a in (ap_ovr or [])],
                dtype=float,
            )
            self._save_classification_plot_arrays(
                output_folder, 'precision_recall_ovr', clf, subset,
                precision_ovr=np.array(safe_p, dtype=object),
                recall_ovr=np.array(safe_r, dtype=object),
                ap_ovr=safe_ap,
                macro_ap=np.array([float(macro_ap) if macro_ap is not None else np.nan]),
                class_names=np.array(list(class_names or []), dtype=object),
            )
            filename = self._pipeline_plot_filename(clf, 'precision_recall', subset, output_folder)
            return self._save_plot(output_folder, filename)
        except Exception as e:
            self.logger.error(f"Error creating multi-class PR for {clf}: {e}")
            return None

    """Precision-Recall plot of each combination"""
    def plot_precision_recall(self, precision: np.ndarray, recall: np.ndarray, clf: str, 
                             output_folder: str, subset: str = 'train') -> Optional[str]:
        """Plot a Precision-Recall curve (binary classification only).

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs - Precision-Recall curves are only for binary classification
            if precision is None or recall is None:
                self.logger.info(f"Precision or Recall data is None for {clf} - skipping PR plot (binary classification only)")
                return None
                
            if len(precision) != len(recall):
                self.logger.error(f"Precision and Recall arrays have different lengths for {clf}")
                return None
            
            # Create enhanced plot
            fig, ax = plt.subplots(figsize=(12, 10), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            
            # Remove top and right spines for modern look
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color(self.config.default_colors['text'])
            ax.spines['bottom'].set_color(self.config.default_colors['text'])
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            
            ax.grid(False)
            
            pr_color = self.config.default_colors['pr']
            ax.plot(
                recall, precision, color=pr_color,
                linewidth=self._CURVE_LINEWIDTH,
                label='Precision (PPV)–Recall (Sensitivity) Curve', alpha=0.95, zorder=3,
            )
            draw_pr_no_skill_lines(ax, [(precision, recall, pr_color, '')], self._REFERENCE_LINEWIDTH)
            
            # Enhanced labels and title
            ax.set_xlabel("Recall (Sensitivity)", fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel("Precision (PPV)", fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_title(
                self._pipeline_subset_title(subset),
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            
            # Enhanced legend
            legend = ax.legend(loc='lower left', fontsize=12, frameon=True,
                             facecolor=self.config.background_color, 
                             edgecolor='#CCCCCC', framealpha=0.9)
            legend.get_frame().set_linewidth(1.2)
            
            # Enhanced tick styling
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], 
                          labelsize=12, width=1.2, length=6)
            
            # Set limits with padding
            ax.set_xlim([-0.02, 1.02])
            ax.set_ylim([-0.02, 1.02])
            
            # Add subtle background pattern
            ax.set_axisbelow(True)
            
            plt.tight_layout()
            
            self._save_classification_plot_arrays(
                output_folder, 'precision_recall', clf, subset,
                precision=np.asarray(precision, dtype=float),
                recall=np.asarray(recall, dtype=float),
            )
            filename = self._pipeline_plot_filename(clf, 'precision_recall', subset, output_folder)
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating Precision-Recall curve for {clf}: {e}")
            return None

    """Confusion matrix of result of each combination"""
    def plot_confusion_matrix(self, cm: np.ndarray, clf: str, output_folder: str, 
                             subset: str = 'train', class_names=None) -> Optional[str]:
        """Plot a confusion matrix (2x2 for binary or NxN for multiclass).

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if cm is None:
                self.logger.error(f"Confusion matrix is None for {clf}")
                return None
            
            # Determine if binary or multi-class
            is_binary = cm.shape == (2, 2)
            n_classes = cm.shape[0]
            
            # Calculate percentages of each output    
            cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            # Handle division by zero
            cm_percent = np.nan_to_num(cm_percent, nan=0.0)

            # Create enhanced labels with better formatting
            labels = []
            for i, (value, percent) in enumerate(zip(cm.flatten(), cm_percent.flatten())):
                label = f'{int(value)}\n({percent:.1%})'
                labels.append(label)
            
            labels = np.array(labels).reshape(cm.shape[0], cm.shape[1])
            
            # Create enhanced plot - adjust size based on number of classes
            figsize = (10, 8) if is_binary else (max(10, n_classes * 1.2), max(8, n_classes * 1.2))
            fig, ax = plt.subplots(figsize=figsize, dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            
            # Remove all spines for clean look
            for spine in ax.spines.values():
                spine.set_visible(False)
            
            # Create class labels from dataset names (binary or multi-class)
            class_labels = _confusion_matrix_axis_labels(class_names, n_classes)
            
            cm_cmap = self.confusion_colormap()
            vmax = float(cm.max()) if cm.size else 1.0
            if vmax <= 0:
                vmax = 1.0
            heatmap = sns.heatmap(
                cm, annot=labels, fmt='',
                cmap=cm_cmap,
                vmin=0, vmax=vmax,
                xticklabels=class_labels,
                yticklabels=class_labels,
                linewidths=1.2, linecolor='#eef2f6',
                annot_kws={
                    'fontsize': max(9, 12 - n_classes // 3),
                    'fontstyle': 'normal',
                    'weight': 'normal',
                    'family': 'DejaVu Sans',
                },
                cbar_kws={'shrink': 0.78, 'aspect': 28},
            )
            thresh = vmax / 2.0
            for idx, text in enumerate(heatmap.texts):
                row, col = divmod(idx, cm.shape[1])
                value = cm[row, col]
                text.set_color('white' if value > thresh else '#1f2933')
                text.set_weight('normal')
            
            # Enhanced labels and title
            ax.set_xlabel("Predicted Label", fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal', labelpad=15)
            ax.set_ylabel("Actual Label", fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal', labelpad=15)
            
            ax.set_title(
                self._pipeline_subset_title(subset),
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            
            # Enhanced tick styling
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], 
                          labelsize=12, width=0, length=0)
            
            # Grid disabled
            ax.grid(False)
            
            plt.tight_layout()
            
            self._save_classification_plot_arrays(
                output_folder, 'confusion_matrix', clf, subset,
                cm=np.asarray(cm, dtype=float),
            )
            filename = self._pipeline_plot_filename(clf, 'confusion_matrix', subset, output_folder)
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating confusion matrix for {clf}: {e}")
            return None

    def plot_cumulative_gains_lift(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        clf: str,
        output_folder: str,
        subset: str = 'train',
        pos_label=None,
    ) -> Optional[str]:
        """Plot cumulative gains and lift charts (binary classification only)."""
        try:
            if y_true is None or y_scores is None:
                self.logger.info(f"Cumulative gains/lift skipped for {clf}: missing binary arrays")
                return None

            y_true = np.asarray(y_true)
            y_scores = np.asarray(y_scores, dtype=float)
            if y_true.shape[0] != y_scores.shape[0] or y_true.shape[0] == 0:
                self.logger.warning(f"Cumulative gains/lift skipped for {clf}: mismatched array shapes")
                return None

            unique_classes = np.unique(y_true)
            if unique_classes.size != 2:
                self.logger.info(f"Cumulative gains/lift skipped for {clf}: not binary labels")
                return None
            if pos_label is None:
                pos_label = unique_classes[1]
            y_bin = (y_true == pos_label).astype(int)

            order = np.argsort(-y_scores)
            y_sorted = y_bin[order]
            total_samples = y_sorted.size
            total_positives = float(np.sum(y_sorted))
            if total_positives <= 0:
                self.logger.info(f"Cumulative gains/lift skipped for {clf}: no positive class present")
                return None

            sample_pct = np.arange(1, total_samples + 1, dtype=float) / float(total_samples)
            cum_tp = np.cumsum(y_sorted, dtype=float)
            gains = cum_tp / total_positives
            baseline = sample_pct.copy()

            with np.errstate(divide='ignore', invalid='ignore'):
                lift = np.divide(gains, sample_pct, out=np.zeros_like(gains), where=sample_pct > 0)

            fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            for ax in axes:
                ax.set_facecolor(self.config.background_color)
                for spine in ('top', 'right'):
                    ax.spines[spine].set_visible(False)
                ax.grid(False)
                ax.tick_params(axis='both', colors=self.config.default_colors['text'], labelsize=11)

            gains_color = self.config.default_colors.get('roc', '#1f77b4')
            lift_color = self.config.default_colors.get('pr', '#2ca02c')

            axes[0].plot(sample_pct, gains, color=gains_color, linewidth=self._CURVE_LINEWIDTH, label='Model')
            axes[0].plot(sample_pct, baseline, color='#8a8a8a', linestyle='--', linewidth=self._REFERENCE_LINEWIDTH, label='Baseline')
            axes[0].fill_between(sample_pct, baseline, gains, where=gains >= baseline, color=gains_color, alpha=0.08)
            axes[0].set_xlim(0.0, 1.0)
            axes[0].set_ylim(0.0, 1.02)
            axes[0].set_xlabel('Fraction of Samples', fontsize=12, color=self.config.default_colors['text'])
            axes[0].set_ylabel('Fraction of Positives Captured', fontsize=12, color=self.config.default_colors['text'])
            axes[0].set_title('Cumulative Gains', fontsize=13, color=self.config.default_colors['text'])
            axes[0].legend(loc='lower right', frameon=True, fontsize=10)

            axes[1].plot(sample_pct, lift, color=lift_color, linewidth=self._CURVE_LINEWIDTH, label='Model Lift')
            axes[1].axhline(1.0, color='#8a8a8a', linestyle='--', linewidth=self._REFERENCE_LINEWIDTH, label='Baseline')
            axes[1].set_xlim(0.0, 1.0)
            max_lift = float(np.nanmax(lift)) if np.isfinite(np.nanmax(lift)) else 1.0
            axes[1].set_ylim(0.0, max(1.05, max_lift * 1.05))
            axes[1].set_xlabel('Fraction of Samples', fontsize=12, color=self.config.default_colors['text'])
            axes[1].set_ylabel('Lift', fontsize=12, color=self.config.default_colors['text'])
            axes[1].set_title('Lift Chart', fontsize=13, color=self.config.default_colors['text'])
            axes[1].legend(loc='upper right', frameon=True, fontsize=10)

            fig.suptitle(
                f'Cumulative Gains & Lift ({subset.capitalize()})',
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                color=self.config.default_colors['text'],
                y=1.02,
            )
            plt.tight_layout()

            self._save_classification_plot_arrays(
                output_folder,
                'cumulative_gains_lift',
                clf,
                subset,
                sample_pct=np.asarray(sample_pct, dtype=float),
                gains=np.asarray(gains, dtype=float),
                baseline=np.asarray(baseline, dtype=float),
                lift=np.asarray(lift, dtype=float),
            )
            filename = self._pipeline_plot_filename(clf, 'cumulative_gains_lift', subset, output_folder)
            return self._save_plot(output_folder, filename)
        except Exception as e:
            self.logger.error(f"Error creating cumulative gains/lift chart for {clf}: {e}")
            return None

    def plot_separation_distribution(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        clf: str,
        output_folder: str,
        subset: str = 'train',
    ) -> Optional[str]:
        """Plot class probability distributions ("separation plot") for binary classification."""
        try:
            if y_true is None or y_scores is None:
                self.logger.info(f"Separation plot skipped for {clf}: missing binary arrays")
                return None

            y_true = np.asarray(y_true)
            y_scores = np.asarray(y_scores, dtype=float).flatten()
            if y_true.shape[0] != y_scores.shape[0] or y_true.shape[0] == 0:
                self.logger.warning(f"Separation plot skipped for {clf}: mismatched array shapes")
                return None

            unique_classes = np.unique(y_true)
            if unique_classes.size != 2:
                self.logger.info(f"Separation plot skipped for {clf}: not binary labels")
                return None

            neg_mask = (y_true == unique_classes[0])
            pos_mask = (y_true == unique_classes[1])
            neg_scores = y_scores[neg_mask]
            pos_scores = y_scores[pos_mask]
            if neg_scores.size == 0 or pos_scores.size == 0:
                self.logger.info(f"Separation plot skipped for {clf}: one class has no samples")
                return None

            bins = np.linspace(0.0, 1.0, 21)
            fig, ax = plt.subplots(figsize=(12, 8), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)

            neg_color = self.config.default_colors.get('roc', '#1f77b4')
            pos_color = self.config.default_colors.get('pr', '#2ca02c')
            ax.hist(
                neg_scores,
                bins=bins,
                density=True,
                alpha=0.45,
                color=neg_color,
                edgecolor='white',
                linewidth=0.8,
                label=f'Class {unique_classes[0]}',
            )
            ax.hist(
                pos_scores,
                bins=bins,
                density=True,
                alpha=0.45,
                color=pos_color,
                edgecolor='white',
                linewidth=0.8,
                label=f'Class {unique_classes[1]}',
            )

            try:
                q1 = float(np.nanquantile(y_scores, 0.25))
                q2 = float(np.nanquantile(y_scores, 0.50))
                q3 = float(np.nanquantile(y_scores, 0.75))
                for q, lbl in ((q1, 'Q1'), (q2, 'Median'), (q3, 'Q3')):
                    ax.axvline(q, color='#7f8c8d', linestyle='--', linewidth=1.0, alpha=0.7)
                    ax.text(q, ax.get_ylim()[1] * 0.98, lbl, ha='right', va='top', fontsize=8, color='#7f8c8d')
            except Exception:
                pass

            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel('Predicted Probability (Positive Class)', fontsize=12, color=self.config.default_colors['text'])
            ax.set_ylabel('Density', fontsize=12, color=self.config.default_colors['text'])
            ax.set_title(
                f'Class Probability Distributions ({subset.capitalize()})',
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], labelsize=11)
            ax.grid(False)
            ax.legend(loc='upper center', ncol=2, fontsize=10, frameon=True, framealpha=0.9)
            plt.tight_layout()

            self._save_classification_plot_arrays(
                output_folder,
                'separation_plot',
                clf,
                subset,
                y_true=np.asarray(y_true, dtype=float),
                y_scores=np.asarray(y_scores, dtype=float),
                class_values=np.asarray(unique_classes, dtype=float),
                bins=np.asarray(bins, dtype=float),
            )
            filename = self._pipeline_plot_filename(clf, 'separation_plot', subset, output_folder)
            return self._save_plot(output_folder, filename)
        except Exception as e:
            self.logger.error(f"Error creating separation plot for {clf}: {e}")
            return None


    """Combined plot of all AUC-ROC curves for a specific classifier"""
    def roc_curve_combined(self, clf_name: str, roc_data: Dict, output_folder: str, 
                           subset: str = 'train') -> Optional[str]:
        """Plot combined ROC curves.

        Args:
            roc_data: Dict of ROC data (fpr, tpr, auc_score)

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if not roc_data:
                self.logger.error(f"No ROC data provided for {clf_name}")
                return None
                
            if not clf_name:
                self.logger.error("Classifier name is empty")
                return None
            
            # Create enhanced plot
            fig, ax = plt.subplots(figsize=(14, 12), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            
            # Remove top and right spines for modern look
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color(self.config.default_colors['text'])
            ax.spines['bottom'].set_color(self.config.default_colors['text'])
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            
            ax.grid(False)
            
            # Get color palette for multiple curves
            colors = self.config.get_color_palette('modern')
            
            # Plot each ROC curve with different colors
            # Filter out None values (binary classification only)
            valid_curves = []
            for i, (clf, roc_tuple) in enumerate(roc_data.items()):
                if clf_name in clf:
                    if len(roc_tuple) >= 3:
                        fpr, tpr, auc_score = roc_tuple[0], roc_tuple[1], roc_tuple[2]
                        # Skip if fpr or tpr is None (binary classification only)
                        if fpr is not None and tpr is not None:
                            color = colors[len(valid_curves) % len(colors)]
                            legend_label = format_export_stem_display(clf, mode='classification')
                            ax.plot(
                                fpr, tpr, color=color,
                                linewidth=self._CURVE_LINEWIDTH, alpha=0.92,
                                label=f'{legend_label} (AUC = {auc_score:.3f})', zorder=3,
                            )
                            valid_curves.append(clf)
            
            # If no valid curves, return None (binary classification only)
            if not valid_curves:
                self.logger.info(f"No valid ROC curves found for {clf_name} - binary classification only")
                plt.close()
                return None

            ax.plot(
                [0, 1], [0, 1], color='#8a8a8a', linestyle='--',
                linewidth=self._REFERENCE_LINEWIDTH,
                alpha=0.75, label='Random Classifier', zorder=1,
            )
            ax.set_xlabel('False Positive Rate', fontsize=14,
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=14,
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_title(
                f'Combined ROC Curves ({subset.capitalize()})',
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            
            # Enhanced legend
            legend = ax.legend(loc='lower right', fontsize=11, frameon=True,
                             facecolor=self.config.background_color, 
                             edgecolor='#CCCCCC', framealpha=0.9, ncol=1)
            legend.get_frame().set_linewidth(1.2)
            
            # Enhanced tick styling
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], 
                          labelsize=12, width=1.2, length=6)
            
            # Set limits with padding
            ax.set_xlim([-0.02, 1.02])
            ax.set_ylim([-0.02, 1.02])
            
            # Add subtle background pattern
            ax.set_axisbelow(True)
            
            plt.tight_layout()
            
            # Save plot
            filename = f'{clf_name}_combined_auc_roc_curve_{subset}.png'
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating combined ROC curves for {clf_name}: {e}")
            return None

    """Combined plot of all Precision-Recall curves for a specific classifier"""
    def precision_recall_combined(self, clf_name: str, precision_recall_data: Dict, output_folder: str, 
                                 subset: str = 'train') -> Optional[str]:
        """Plot combined Precision-Recall curves for a specific classifier.

        Args:
            precision_recall_data: Dict of PR data (precision, recall)

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if not precision_recall_data:
                self.logger.error(f"No Precision-Recall data provided for {clf_name}")
                return None
                
            if not clf_name:
                self.logger.error("Classifier name is empty")
                return None
            
            fig, ax = plt.subplots(figsize=(14, 12), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)

            valid_curves = []
            no_skill = []
            colors = self.config.get_color_palette('modern')
            for clf, pr_tuple in precision_recall_data.items():
                if clf_name in clf:
                    if len(pr_tuple) >= 2:
                        precision, recall = pr_tuple[0], pr_tuple[1]
                        if precision is not None and recall is not None:
                            color = colors[len(valid_curves) % len(colors)]
                            legend_label = format_export_stem_display(clf, mode='classification')
                            ax.plot(
                                recall, precision, color=color,
                                linewidth=self._CURVE_LINEWIDTH, alpha=0.92,
                                label=legend_label, zorder=3,
                            )
                            valid_curves.append(clf)
                            no_skill.append((precision, recall, color, legend_label))

            if not valid_curves:
                self.logger.info(f"No valid Precision-Recall curves found for {clf_name} - binary classification only")
                plt.close(fig)
                return None

            draw_pr_no_skill_lines(ax, no_skill, self._REFERENCE_LINEWIDTH)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel('Recall (Sensitivity)', fontsize=14,
                          color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel('Precision (PPV)', fontsize=14,
                          color=self.config.default_colors['text'], fontweight='normal')
            ax.set_title(
                f'Precision (PPV)–Recall (Sensitivity) Curves ({subset.capitalize()})',
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
                color=self.config.default_colors['text'],
                pad=self._PIPELINE_PLOT_TITLE_PAD,
            )
            ax.legend(loc='lower left', fontsize=11, frameon=True,
                      facecolor=self.config.background_color, edgecolor='#CCCCCC', framealpha=0.9)
            ax.grid(False)
            plt.tight_layout()
            
            # Save plot
            filename = f'{clf_name}_precision_recall_{subset}.png'
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating combined Precision-Recall curves for {clf_name}: {e}")
            return None

    @staticmethod
    def metric_heatmap_cmap(metric: str) -> str:
        metric_lower = str(metric or '').lower()
        if 'accuracy' in metric_lower:
            return 'Blues'
        if 'f1' in metric_lower:
            return 'BuGn'
        if 'mcc' in metric_lower:
            return 'Purples'
        if 'recall' in metric_lower:
            return 'YlGnBu'
        if 'precision' in metric_lower:
            return 'OrRd'
        if 'sensitivity' in metric_lower:
            return 'YlOrRd'
        if 'specificity' in metric_lower:
            return 'Greens'
        if 'npv' in metric_lower or 'negative predictive' in metric_lower:
            return 'PuBu'
        if 'roc-auc' in metric_lower or 'roc_auc' in metric_lower:
            return 'Oranges'
        if 'mae' in metric_lower:
            return 'Reds'
        if 'rmse' in metric_lower or 'mse' in metric_lower:
            return 'Purples'
        if 'r²' in metric_lower or 'r2' in metric_lower:
            return 'Greens'
        if 'mape' in metric_lower:
            return 'Oranges'
        return 'Blues'

    @classmethod
    def metric_heatmap_colormap(cls, metric: str, accent: Optional[str] = None, *, use_gui_theme: bool = True):
        """Sequential heatmap colormap; an optional accent tints cells from low to high."""
        if accent:
            blend_base = '#ffffff'
            if use_gui_theme:
                from shared.gui.gui_theme import is_dark_mode, matplotlib_theme_tokens
                if is_dark_mode():
                    blend_base = matplotlib_theme_tokens()['axes']
            stops = [
                cls.blend_hex(accent, blend_base, 0.15),
                cls.blend_hex(accent, blend_base, 0.45),
                accent,
            ]
            return LinearSegmentedColormap.from_list('metric_heatmap', stops, N=256)
        return cls.metric_heatmap_cmap(metric)

    @staticmethod
    def _contrast_heatmap_text_color(rgba) -> str:
        """Pick dark or light annotation text for a heatmap cell background."""
        from matplotlib.colors import to_rgb
        r, g, b = to_rgb(rgba)[:3]
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        return '#ECEFF1' if luminance < 0.55 else '#1A303A'

    @staticmethod
    def _apply_heatmap_annotation_contrast(heatmap, pivot_data: pd.DataFrame, *, show_values: bool) -> None:
        """Ensure value labels stay readable on both light and dark heatmap cells."""
        if not show_values or pivot_data is None or pivot_data.empty:
            return
        collection = heatmap.collections[0]
        cmap = collection.cmap
        norm = collection.norm
        texts = list(heatmap.texts)
        if not texts:
            return
        text_idx = 0
        for value in pivot_data.values.flatten():
            if text_idx >= len(texts):
                break
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            try:
                cell_rgba = cmap(norm(float(value)))
            except (TypeError, ValueError):
                text_idx += 1
                continue
            texts[text_idx].set_color(Plotting._contrast_heatmap_text_color(cell_rgba))
            texts[text_idx].set_weight('bold')
            text_idx += 1

    @staticmethod
    def prepare_metric_heatmap_pivot(
        data: pd.DataFrame,
        metric: str,
        *,
        mode: str = 'classification',
    ) -> Optional[pd.DataFrame]:
        if data is None or data.empty:
            return None
        if metric not in data.columns:
            resolved = None
            if isinstance(metric, str) and metric.startswith('Sensitivity'):
                resolved = 'Recall' + metric[len('Sensitivity'):]
            elif isinstance(metric, str) and metric.startswith('Recall'):
                resolved = 'Sensitivity' + metric[len('Recall'):]
            if resolved and resolved in data.columns:
                metric = resolved
            else:
                return None
        try:
            from shared.results.abbreviations import (
                PIPELINE_MODE_MODEL_COLUMNS,
                format_pipeline_component_display,
                normalize_results_mode,
            )
        except ImportError:
            format_pipeline_component_display = None
            normalize_results_mode = lambda value=None: value or 'classification'
            PIPELINE_MODE_MODEL_COLUMNS = {
                'classification': 'Classifier',
                'regression': 'Regressor',
            }

        mode_key = normalize_results_mode(mode)
        if mode_key == 'regression' and 'Regressor' in data.columns:
            model_col = 'Regressor'
        elif 'Classifier' in data.columns:
            model_col = PIPELINE_MODE_MODEL_COLUMNS.get(mode_key, 'Classifier')
        else:
            return None
        required = (model_col, 'Scaling Method', 'Feature Selection')
        if not all(col in data.columns for col in required):
            return None

        frame = data.copy()

        def _abbrev_label(value, column: str) -> str:
            if format_pipeline_component_display is None:
                return str(value)
            return format_pipeline_component_display(value, column=column, mode=mode_key)

        frame['combination'] = (
            frame[model_col].map(lambda v: _abbrev_label(v, model_col))
            + ' \\ '
            + frame['Scaling Method'].map(lambda v: _abbrev_label(v, 'Scaling Method'))
        )
        frame['_feature_abbr'] = frame['Feature Selection'].map(
            lambda v: _abbrev_label(v, 'Feature Selection'),
        )
        pivot_data = frame.pivot_table(
            index='combination', columns='_feature_abbr', values=metric, dropna=False,
        )
        if isinstance(pivot_data.columns, pd.MultiIndex):
            pivot_data.columns = pivot_data.columns.get_level_values(1)
        if pivot_data.empty:
            return None
        return pivot_data

    @staticmethod
    def prepare_metric_heatmap_pivot_by_axes(
        data: pd.DataFrame,
        metric: str,
        *,
        row_dim: Optional[str],
        col_dim: Optional[str],
        fixed: Optional[Dict[str, str]] = None,
        mode: str = 'classification',
    ) -> Optional[pd.DataFrame]:
        """Pivot with caller-chosen row/column pipeline dimensions.

        Unlike ``prepare_metric_heatmap_pivot`` (Classifier+Scaling rows, Feature
        Selection columns), any dimension can be row_dim or col_dim; other varying
        dimensions are fixed via ``fixed`` (``{column: display_value}``).
        ``col_dim=None`` gives a single unlabeled column, for when only row_dim
        varies (constant dimensions are shown in a caption).
        """
        if data is None or data.empty or not row_dim:
            return None
        if metric not in data.columns:
            resolved = None
            if isinstance(metric, str) and metric.startswith('Sensitivity'):
                resolved = 'Recall' + metric[len('Sensitivity'):]
            elif isinstance(metric, str) and metric.startswith('Recall'):
                resolved = 'Sensitivity' + metric[len('Recall'):]
            if resolved and resolved in data.columns:
                metric = resolved
            else:
                return None
        if row_dim not in data.columns or (col_dim and col_dim not in data.columns):
            return None

        try:
            from shared.results.abbreviations import format_pipeline_component_display
        except ImportError:
            def format_pipeline_component_display(value, column=None, mode=None):
                return str(value)

        def _display(value, column: str) -> str:
            return format_pipeline_component_display(value, column=column, mode=mode)

        frame = data.copy()
        for dim, target_value in (fixed or {}).items():
            if dim not in frame.columns or dim in (row_dim, col_dim):
                continue
            frame = frame[frame[dim].map(lambda v, d=dim: _display(v, d)) == target_value]
            if frame.empty:
                return None

        frame['_row_label'] = frame[row_dim].map(lambda v: _display(v, row_dim))
        frame['_col_label'] = (
            frame[col_dim].map(lambda v: _display(v, col_dim)) if col_dim else ''
        )
        pivot_data = frame.pivot_table(
            index='_row_label', columns='_col_label', values=metric, dropna=False,
        )
        if isinstance(pivot_data.columns, pd.MultiIndex):
            pivot_data.columns = pivot_data.columns.get_level_values(1)
        if pivot_data.empty:
            return None
        return pivot_data

    @staticmethod
    def prepare_all_metrics_heatmap_pivot(
        data: pd.DataFrame,
        metric_columns: List[Tuple[str, str]],
        *,
        row_dims: List[str],
        fixed: Optional[Dict[str, str]] = None,
        mode: str = 'classification',
    ) -> Optional[pd.DataFrame]:
        """Pivot with one metric per column and rows grouped by ``row_dims``.

        ``metric_columns`` is ``[(csv_column, display_label), ...]``; columns
        missing from ``data`` are skipped. Rows combine into ``"A - B"``
        labels when ``row_dims`` has more than one entry; every other
        varying dimension is filtered to one value via ``fixed``.
        """
        if data is None or data.empty or not row_dims:
            return None
        if any(dim not in data.columns for dim in row_dims):
            return None

        try:
            from shared.results.abbreviations import format_pipeline_component_display
        except ImportError:
            def format_pipeline_component_display(value, column=None, mode=None):
                return str(value)

        def _display(value, column: str) -> str:
            return format_pipeline_component_display(value, column=column, mode=mode)

        frame = data.copy()
        for dim, target_value in (fixed or {}).items():
            if dim not in frame.columns or dim in row_dims:
                continue
            frame = frame[frame[dim].map(lambda v, d=dim: _display(v, d)) == target_value]
            if frame.empty:
                return None

        frame['_row_label'] = frame[row_dims[0]].map(lambda v: _display(v, row_dims[0]))
        for dim in row_dims[1:]:
            frame['_row_label'] = (
                frame['_row_label'] + ' - ' + frame[dim].map(lambda v, d=dim: _display(v, d))
            )

        columns = {
            label: frame.groupby('_row_label')[csv_column].mean()
            for csv_column, label in metric_columns
            if csv_column in frame.columns
        }
        if not columns:
            return None
        pivot_data = pd.DataFrame(columns)
        pivot_data = pivot_data.reindex(
            columns=[label for _c, label in metric_columns if label in pivot_data.columns],
        )
        if pivot_data.empty:
            return None
        return pivot_data

    @staticmethod
    def heatmap_panel_title(metric: str) -> str:
        """Panel title as '{metric} - {split}' for train/test/external heatmap splits."""
        metric = str(metric or '').strip()
        for label in ('Train', 'Test', 'External'):
            suffix = f' {label}'
            if metric.endswith(suffix):
                base = metric[: -len(suffix)].strip()
                return f'{base} - {label}' if base else label
        return metric

    @staticmethod
    def format_metric_percent_label(value, *, show_sign: bool = True) -> str:
        """Format a 0-1 or 0-100 metric as a percentage, '%' sign optional."""
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return ''
        if np.isnan(numeric):
            return ''
        percent = numeric * 100.0 if abs(numeric) <= 1.0 else numeric
        rounded = round(percent)
        sign = '%' if show_sign else ''
        if abs(percent - rounded) < 0.05:
            return f'{int(rounded)}{sign}'
        return f'{percent:.1f}{sign}'

    @staticmethod
    def format_metric_numeric_label(value, *, decimals: int = 2) -> str:
        """Format a numeric metric for heatmap/bar display."""
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return ''
        if np.isnan(numeric):
            return ''
        return f'{numeric:.{decimals}f}'

    @staticmethod
    def _saved_metric_heatmap_value_format(metric: str) -> str:
        metric_lower = str(metric or '').lower()
        if any(token in metric_lower for token in ('mae', 'rmse', 'mse', 'mape', 'r2', 'r²', 'c-index')):
            return 'numeric'
        return 'percent'

    @staticmethod
    def _saved_metric_heatmap_figsize(pivot_data: pd.DataFrame) -> tuple[float, float]:
        """Scale saved heatmap canvas to grid size so labels stay readable."""
        nrows = max(1, int(pivot_data.shape[0]))
        ncols = max(1, int(pivot_data.shape[1]))
        cell_w = 0.85
        cell_h = 0.50
        margin_left = 2.4
        margin_right = 1.4
        margin_top = 1.8
        margin_bottom = 0.7
        width = min(
            SAVED_HEATMAP_MAX_FIG_WIDTH,
            max(SAVED_HEATMAP_MIN_FIG_WIDTH, ncols * cell_w + margin_left + margin_right),
        )
        height = min(
            SAVED_HEATMAP_MAX_FIG_HEIGHT,
            max(SAVED_HEATMAP_MIN_FIG_HEIGHT, nrows * cell_h + margin_top + margin_bottom),
        )
        return (width, height)

    @staticmethod
    def _saved_metric_heatmap_font_sizes(
        nrows: int,
        ncols: int,
        *,
        value_format: str = 'percent',
    ) -> dict:
        """Typography for pipeline output heatmaps (slightly larger than the old 7pt default)."""
        span = max(int(nrows), int(ncols), 1)
        if span <= 2:
            cell, title, label = 10, 11, 10
        elif span <= 4:
            cell, title, label = 9, 10, 9
        elif span <= 6:
            cell, title, label = 9, 10, 9
        elif span <= 10:
            cell, title, label = 8, 9, 8
        elif span <= 14:
            cell, title, label = 8, 9, 8
        else:
            cell, title, label = 7, 8, 7
        if value_format == 'numeric':
            cell = max(7, cell - 1)
        return {'cell': cell, 'title': title, 'label': label}

    @staticmethod
    def render_metric_heatmap_on_axes(
        ax,
        pivot_data: pd.DataFrame,
        metric: str,
        *,
        accent_color: Optional[str] = None,
        font_size: Optional[int] = None,
        title_font_size: Optional[int] = None,
        label_font_size: Optional[int] = None,
        show_values: bool = True,
        value_format: str = 'percent',
        mode: str = 'classification',
        use_gui_theme: bool = True,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        square: bool = True,
        show_percent_sign: bool = True,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        color_data: Optional[pd.DataFrame] = None,
        show_colorbar: bool = True,
    ):
        """Draw one metric heatmap panel; returns its colorbar (truthy) or ``None``/``False``.

        For a single panel, re-center the returned colorbar with ``ax`` after
        ``fig.tight_layout()``, since tight_layout recomputes every axes position.

        ``vmin``/``vmax`` fix the color scale (e.g. the metric's true min/max across
        every pipeline and page) so colors stay comparable across panels/pages.
        Without them seaborn's auto range is symmetrized around the mean via
        ``center``, which compresses contrast among high values when the page
        minimum is low.

        ``color_data`` (same shape) drives cell colors instead of ``pivot_data``,
        e.g. per-column normalized values for metrics on different scales;
        ``pivot_data`` still supplies the annotations. ``show_colorbar=False`` skips
        the colorbar (meaningless with per-column normalization) and returns
        ``True`` on success.
        """
        if pivot_data is None or pivot_data.empty:
            return False
        if color_data is None:
            color_data = pivot_data
        font_size = font_size if font_size is not None else 7
        title_fs = title_font_size if title_font_size is not None else font_size
        label_fs = label_font_size if label_font_size is not None else font_size
        cmap = Plotting.metric_heatmap_colormap(
            metric, accent=accent_color, use_gui_theme=use_gui_theme,
        )
        if use_gui_theme:
            from shared.gui.gui_theme import matplotlib_theme_tokens
            t = matplotlib_theme_tokens()
            text_color = t['text']
            bg_color = t['axes']
            line_color = t['spine']
        else:
            text_color = '#2D3436'
            bg_color = PLOT_BACKGROUND_WHITE
            line_color = '#eef2f6'
        ax.set_facecolor(bg_color)
        for spine in ax.spines.values():
            spine.set_visible(False)
        has_fixed_range = vmin is not None and vmax is not None and vmax > vmin
        center = (
            None if has_fixed_range
            else (float(np.nanmean(color_data.values)) if color_data.size else None)
        )
        annot_data = None
        if show_values:
            if value_format == 'numeric':
                annot_data = pivot_data.applymap(
                    lambda value: Plotting.format_metric_numeric_label(value)
                    if pd.notna(value) else '',
                )
            else:
                annot_data = pivot_data.applymap(
                    lambda value: Plotting.format_metric_percent_label(
                        value, show_sign=show_percent_sign,
                    )
                    if pd.notna(value) else '',
                )
        heatmap = sns.heatmap(
            color_data,
            annot=annot_data if show_values else False,
            cmap=cmap,
            ax=ax,
            cbar=show_colorbar,
            center=center,
            vmin=vmin if has_fixed_range else None,
            vmax=vmax if has_fixed_range else None,
            square=square,
            linewidths=0.8,
            linecolor=line_color,
            fmt='',
            annot_kws={
                'fontsize': font_size,
                'fontstyle': 'normal',
                'weight': 'bold',
                'family': 'DejaVu Sans',
            },
            cbar_kws={'shrink': 0.78, 'aspect': 28, 'pad': 0.02} if show_colorbar else None,
        )
        Plotting._apply_heatmap_annotation_contrast(
            heatmap, color_data, show_values=show_values,
        )
        cbar = heatmap.collections[0].colorbar if show_colorbar else None
        if cbar is not None:
            cbar.ax.set_facecolor(bg_color)
            cbar.outline.set_edgecolor(line_color)
            cbar.ax.tick_params(labelsize=font_size, colors=text_color, width=0, length=0)
        ax.set_title(
            title if title is not None else Plotting.heatmap_panel_title(metric),
            fontsize=title_fs,
            fontweight='bold',
            color=text_color,
            pad=8,
        )
        ax.set_xlabel(
            xlabel or 'Feature Selection Method', fontsize=label_fs,
            color=text_color, fontweight='bold', labelpad=8,
        )
        resolved_ylabel = ylabel or (
            'Regressor & Scaler' if mode == 'regression' else 'Classifier & Scaler'
        )
        ax.set_ylabel(
            resolved_ylabel, fontsize=label_fs,
            color=text_color, fontweight='bold', labelpad=8,
        )
        ax.tick_params(axis='both', colors=text_color, labelsize=font_size, width=0, length=0)
        plt.setp(ax.get_xticklabels(), rotation=90, ha='center', va='top', color=text_color)
        plt.setp(ax.get_yticklabels(), rotation=0, ha='right', fontsize=font_size, color=text_color)
        if use_gui_theme:
            from shared.gui.gui_theme import apply_matplotlib_figure_theme
            apply_matplotlib_figure_theme(ax.figure)
        else:
            ensure_white_figure_background(ax.figure)
        return cbar if show_colorbar else True

    def heatmap_of_results_each_metric(data: pd.DataFrame, metric: str, output_folder: str) -> Optional[str]:
        """Create heatmap of results with modern styling and professional appearance."""
        try:
            pivot_data = Plotting.prepare_metric_heatmap_pivot(data, metric)
            if pivot_data is None:
                print(f"Error: No data available for metric '{metric}'")
                return None
            value_format = Plotting._saved_metric_heatmap_value_format(metric)
            mode = 'regression' if 'Regressor' in data.columns else 'classification'
            fonts = Plotting._saved_metric_heatmap_font_sizes(
                pivot_data.shape[0], pivot_data.shape[1], value_format=value_format,
            )
            figsize = Plotting._saved_metric_heatmap_figsize(pivot_data)
            fig, ax = plt.subplots(
                figsize=figsize, dpi=DEFAULT_PLOT_DPI, facecolor=PLOT_BACKGROUND_WHITE,
            )
            finite_values = pivot_data.values[~np.isnan(pivot_data.values.astype(float))]
            vmin, vmax = (
                (float(finite_values.min()), float(finite_values.max()))
                if finite_values.size else (None, None)
            )
            if not Plotting.render_metric_heatmap_on_axes(
                ax,
                pivot_data,
                metric,
                use_gui_theme=False,
                font_size=fonts['cell'],
                title_font_size=fonts['title'],
                label_font_size=fonts['label'],
                value_format=value_format,
                mode=mode,
                vmin=vmin,
                vmax=vmax,
            ):
                plt.close(fig)
                return None
            plt.tight_layout(pad=1.2, rect=(0, 0, 1, 0.98))
            filename = f"All Results of {metric}.png"
            output_path = Plotting._windows_safe_path(os.path.join(output_folder, filename))
            ensure_white_figure_background(fig)
            plt.savefig(output_path, **_DEFAULT_PLOT_CONFIG.savefig_kwargs(dpi=DEFAULT_PLOT_DPI))
            plt.close(fig)
            print(f"Enhanced heatmap saved: {output_path}")
            return output_path
        except Exception as e:
            print(f"Error creating heatmap for metric '{metric}': {e}")
            return None


    """Box plot of selected features"""
    def plot_selected_features_boxplot(self, selected_features_data, clf, output_folder, subset='train'):
        plt.figure(figsize=(18, 16), facecolor=PLOT_BACKGROUND_WHITE)
        
        # Create box plot of selected features
        sns.boxplot(data=selected_features_data)
        plt.title(f'Box Plot of Selected Features - {clf}')
        plt.xlabel('Features')
        plt.ylabel('Values')
        plt.xticks(rotation=90)
        plt.tight_layout()
        ensure_white_figure_background()
        plt.savefig(
            os.path.join(output_folder, f"{clf}_selected_features_boxplot_{subset}.png"),
            dpi=DEFAULT_PLOT_DPI,
            **_DEFAULT_PLOT_CONFIG.savefig_kwargs(),
        )
        plt.close()


    """Combined ROC curves for all combinations of one classifier"""
    def plot_combined_roc_by_classifier(self, results_dict, output_folder, subset='train'):
        """Plot ROC curves for all combinations of a specific classifier"""
        classifiers = set()
        for key in results_dict.keys():
            # Extract classifier name from key (assuming format: "Classifier_FeatureSelection_Scaling_Imputation")
            parts = key.split('_')
            if len(parts) >= 1:
                classifiers.add(parts[0])
        
        for classifier in classifiers:
            plt.figure(figsize=(12, 10), dpi=DEFAULT_PLOT_DPI, facecolor=PLOT_BACKGROUND_WHITE)
            
            valid_curves = 0
            for key, result in results_dict.items():
                if key.startswith(classifier) and 'fpr' in result and 'tpr' in result and 'roc_auc' in result:
                    # Check if FPR/TPR are None (binary classification only)
                    fpr = result['fpr']
                    tpr = result['tpr']
                    if fpr is not None and tpr is not None:
                        plt.plot(fpr, tpr, lw=1, 
                                label=f'{key} (AUC = {result["roc_auc"]:.2f})')
                        valid_curves += 1
            
            # If no valid curves, skip this classifier (binary classification only)
            if valid_curves == 0:
                plt.close()
                continue
            
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.0])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate (Sensitivity)')
            plt.title(
                f'ROC Curves ({subset.capitalize()})',
                fontsize=self._PIPELINE_PLOT_TITLE_FONT_SIZE,
                fontweight='normal',
            )
            plt.legend(loc='lower right', fontsize=8)
            plt.grid(False)
            ensure_white_figure_background()
            plt.savefig(
                os.path.join(output_folder, f'{classifier}_all_combinations_roc_{subset}.png'),
                **_DEFAULT_PLOT_CONFIG.savefig_kwargs(),
            )
            plt.close()

    """Combined confusion matrices for all combinations of one classifier"""
    def plot_combined_confusion_matrices(self, results_dict, output_folder, subset='train'):
        """Plot confusion matrices for all combinations of a specific classifier"""
        classifiers = set()
        for key in results_dict.keys():
            parts = key.split('_')
            if len(parts) >= 1:
                classifiers.add(parts[0])
        
        for classifier in classifiers:
            # Count combinations for this classifier
            combinations = [key for key in results_dict.keys() if key.startswith(classifier)]
            n_combinations = len(combinations)
            
            if n_combinations == 0:
                continue
                
            # Calculate grid dimensions
            cols = min(3, n_combinations)
            rows = (n_combinations + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), facecolor=PLOT_BACKGROUND_WHITE)
            if rows == 1:
                axes = [axes] if cols == 1 else axes
            else:
                axes = axes.flatten()
            
            for i, key in enumerate(combinations):
                if i >= len(axes):
                    break
                    
                result = results_dict[key]
                if 'confusion_matrix' in result:
                    cm = np.array(result['confusion_matrix'])
                    
                    # Determine if binary or multi-class
                    n_classes = cm.shape[0]
                    class_labels = _confusion_matrix_axis_labels(
                        result.get('class_names'), n_classes,
                    )
                    
                    # Calculate percentages
                    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
                    # Handle division by zero
                    cm_percent = np.nan_to_num(cm_percent, nan=0.0)
                    
                    labels = [f'{int(value)}\n({percent:.1%})' for value, percent in zip(cm.flatten(), cm_percent.flatten())]
                    labels = np.array(labels).reshape(cm.shape[0], cm.shape[1])
                    
                    # Adjust font size based on number of classes
                    font_size = max(8, 12 - n_classes//3)
                    
                    sns.heatmap(cm, annot=labels, fmt='', cmap='Oranges', 
                              xticklabels=class_labels, yticklabels=class_labels,
                              ax=axes[i], cbar=False,
                              annot_kws={"fontsize": font_size, 'fontstyle': 'normal', "weight": "bold"})
                    axes[i].set_title(f'{key}', fontsize=10)
                    axes[i].set_xlabel('Predicted')
                    axes[i].set_ylabel('Actual')
            
            # Hide empty subplots
            for i in range(len(combinations), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            ensure_white_figure_background(fig)
            plt.savefig(
                os.path.join(output_folder, f'{classifier}_all_combinations_confusion_matrices_{subset}.png'),
                dpi=DEFAULT_PLOT_DPI,
                **_DEFAULT_PLOT_CONFIG.savefig_kwargs(),
            )
            plt.close()

    """Feature importance plot for tree-based classifiers"""
    def plot_feature_importance(self, feature_importance: np.ndarray, feature_names: List[str], 
                               clf: str, output_folder: str, subset: str = 'train', 
                               top_n: Optional[int] = None) -> Optional[str]:
        """Plot feature importance.

        Args:
            top_n: Number of top features to display (default: config value)

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if feature_importance is None:
                self.logger.error(f"No feature importance data for {clf}")
                return None
                
            if len(feature_importance) == 0:
                self.logger.error(f"Empty feature importance array for {clf}")
                return None
                
            if feature_names is None or len(feature_names) != len(feature_importance):
                self.logger.warning(f"Feature names mismatch for {clf}. Using default names.")
                feature_names = [f"Feature_{i}" for i in range(len(feature_importance))]
            
            # Use config default if not specified
            if top_n is None:
                top_n = self.config.top_n_features
                
            if top_n > len(feature_importance):
                self.logger.warning(f"top_n ({top_n}) exceeds number of features ({len(feature_importance)}). Using all features.")
                top_n = len(feature_importance)
            
            # Get top N features
            indices = np.argsort(feature_importance)[::-1][:top_n]
            top_features = [feature_names[i] for i in indices]
            top_importance = feature_importance[indices]
            
            # Create enhanced plot
            fig, ax = plt.subplots(figsize=(14, 10), dpi=DEFAULT_PLOT_DPI, facecolor=self.config.background_color)
            ax.set_facecolor(self.config.background_color)
            
            # Remove top and right spines for modern look
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color(self.config.default_colors['text'])
            ax.spines['bottom'].set_color(self.config.default_colors['text'])
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            
            ax.grid(False)
            
            # Create horizontal bar plot with gradient effect
            bars = ax.barh(range(len(top_features)), top_importance, 
                          color=self.config.default_colors['feature_importance'], 
                          alpha=0.8, edgecolor='white', linewidth=1)
            
            # Add gradient effect to bars
            for i, bar in enumerate(bars):
                bar.set_alpha(0.7 + (i * 0.3 / len(bars)))
            
            # Enhanced labels and title
            ax.set_xlabel('Feature Importance Score', fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_ylabel('Features', fontsize=14, 
                         color=self.config.default_colors['text'], fontweight='normal')
            ax.set_title(f'Top {top_n} Feature Importance - {clf} ({subset.capitalize()})', 
                        fontsize=16, fontweight='bold', 
                        color=self.config.default_colors['text'], pad=20)
            
            # Set y-axis labels
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features, fontsize=11, color=self.config.default_colors['text'])
            
            # Enhanced tick styling
            ax.tick_params(axis='both', colors=self.config.default_colors['text'], 
                          labelsize=12, width=1.2, length=6)
            
            # Add value labels on bars
            for i, (bar, value) in enumerate(zip(bars, top_importance)):
                ax.text(bar.get_width() + max(top_importance) * 0.01, 
                       bar.get_y() + bar.get_height()/2, 
                       f'{value:.3f}', 
                       ha='left', va='center', fontsize=10, 
                       color=self.config.default_colors['text'], fontweight='normal')
            
            # Set limits with padding
            ax.set_xlim([0, max(top_importance) * 1.1])
            
            plt.tight_layout()
            
            # Save plot
            filename = f"{clf}_feature_importance_{subset}.png"
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating feature importance plot for {clf}: {e}")
            return None

    """Performance comparison across different combinations"""
    def plot_performance_comparison(self, results_dict, metrics=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'], 
                                  output_folder='', subset='train'):
        """Plot performance comparison across different combinations"""
        # Prepare data
        plot_data = []
        for key, result in results_dict.items():
            for metric in metrics:
                if metric in result:
                    plot_data.append({
                        'Combination': key,
                        'Metric': metric,
                        'Value': result[metric]
                    })
        
        if not plot_data:
            return
            
        df = pd.DataFrame(plot_data)
        
        # Create subplots for each metric
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 8), facecolor=PLOT_BACKGROUND_WHITE)
        if n_metrics == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            metric_data = df[df['Metric'] == metric]
            if not metric_data.empty:
                sns.barplot(data=metric_data, x='Combination', y='Value', ax=axes[i])
                axes[i].set_title(f'{metric.upper()} Comparison')
                axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=45, ha='right')
                axes[i].set_ylabel(metric.upper())
        
        plt.tight_layout()
        ensure_white_figure_background(fig)
        plt.savefig(
            os.path.join(output_folder, f'performance_comparison_{subset}.png'),
            dpi=DEFAULT_PLOT_DPI,
            **_DEFAULT_PLOT_CONFIG.savefig_kwargs(),
        )
        plt.close()

    """Bitmap plot"""
    def bitmap(self, data: pd.DataFrame, clf: str, clf_name: str, output_folder: str, 
               subset: str = 'train', max_features: Optional[int] = None) -> Optional[str]:
        """Create a bitmap plot of a data subset.

        Args:
            clf_name: Classifier display name
            max_features: Maximum number of features to display (default: config value)

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if data is None or data.empty:
                self.logger.error(f"Data is None or empty for {clf}")
                return None
            
            # Use config default if not specified
            if max_features is None:
                max_features = self.config.max_features_bitmap
            
            # Use min to avoid index errors
            n_features = min(max_features, data.shape[1])
            data_subset = data.iloc[:, 0:n_features]
            
            if data_subset.shape[0] != data_subset.shape[1]:
                self.logger.warning(f"The subset is not square ({data_subset.shape}). Adjusting to the largest possible square subset.")
                min_dim = min(data_subset.shape)
                data_subset = data_subset.iloc[:min_dim, :min_dim]
            
            # Create plot
            plt.figure(figsize=(24, 20), dpi=DEFAULT_PLOT_DPI, facecolor=PLOT_BACKGROUND_WHITE)
            sns.heatmap(data_subset, cmap='Blues', cbar=True, annot=True, 
                       linewidths=0.45, linecolor='black', center=True,
                       annot_kws={"fontsize": 13, 'fontstyle': 'normal', 'color': 'black', 
                                 "weight": "bold", "family": "serif"})
            plt.title(f'Bitmap Plot')
            plt.xticks(rotation=90)
            plt.yticks(rotation=0)
            
            # Save plot
            filename = f"{clf_name}_{clf}_bitmap_plot_{subset}.png"
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating bitmap plot for {clf}: {e}")
            return None

    """Histogram plot"""
    def histoplot(self, data: pd.DataFrame, clf: str, clf_name: str, output_folder: str, 
                  subset: str = 'train') -> Optional[str]:
        """Create a histogram plot of features.

        Args:
            clf_name: Classifier display name

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if data is None or data.empty:
                self.logger.error(f"Data is None or empty for {clf}")
                return None
                
            # Drop the target column (self.target_column) when present
            target_column = getattr(self, 'target_column', 'class')  # Default to 'class' when not set
            if target_column not in data.columns:
                self.logger.warning(f"No '{target_column}' column found in data for {clf}. Using all columns.")
                x = data
            else:
                x = data.drop(columns=[target_column])
            
            if x.empty:
                self.logger.error(f"No features to plot for {clf}")
                return None
            
            # Create plot
            plt.figure(figsize=(18, 16), dpi=DEFAULT_PLOT_DPI, facecolor=PLOT_BACKGROUND_WHITE)
            sns.histplot(data=x) 
            plt.title("Histogram plot")
            plt.tight_layout()
            plt.xticks(rotation=90)
            plt.yticks(rotation=0)
            
            # Save plot
            filename = f"{clf_name}_{clf}_hist_plot_{subset}.png"
            return self._save_plot(output_folder, filename)
            
        except Exception as e:
            self.logger.error(f"Error creating histogram plot for {clf}: {e}")
            return None


        """Heatmap of a metric like Accuracy"""
    def heatmap_of_results_of_metric(data: pd.DataFrame, metric: str, output_folder: str) -> Optional[str]:
        """Create a heatmap of results for one metric.

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if data is None or data.empty:
                print("Error: Data is None or empty")
                return None
                
            if metric not in data.columns:
                print(f"Error: Metric '{metric}' not found in data columns: {list(data.columns)}")
                return None
            
            # Create pivot table
            pivot_data = data.pivot_table(index='Classifier', columns='Feature Selection', values=metric)
            
            if isinstance(pivot_data.columns, pd.MultiIndex):
                pivot_data.columns = pivot_data.columns.get_level_values(1)
            
            # Check if pivot data is empty
            if pivot_data.empty:
                print(f"Error: No data available for metric '{metric}'")
                return None
            
            # Create plot
            plt.figure(figsize=(12, 8), dpi=DEFAULT_PLOT_DPI, facecolor=PLOT_BACKGROUND_WHITE)
            sns.heatmap(pivot_data, annot=True, cmap='Wistia', cbar=True, center=.5, 
                       linecolor='white', linewidths=.5, fmt='.2f', 
                       annot_kws={"fontsize": 13, 'fontstyle': 'normal', 'color': 'black', 
                                 "weight": "bold", "family": "serif"})
            plt.title(f'{metric}', fontsize=20)
            plt.xlabel('Feature Selector', fontsize=15)
            plt.ylabel('Classifier', fontsize=15)
            plt.xticks(rotation=10, fontsize=13)
            plt.yticks(rotation=0, fontsize=13)
            
            # Save plot
            filename = f"Heatmap of {metric}.png"
            output_path = os.path.join(output_folder, filename)
            ensure_white_figure_background()
            plt.savefig(output_path, **_DEFAULT_PLOT_CONFIG.savefig_kwargs(dpi=DEFAULT_PLOT_DPI))
            plt.close()
            
            print(f"Heatmap saved: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Error creating heatmap for metric '{metric}': {e}")
            return None


def run_plotting(input_path: str, output_folder: str, plot_type: str, plot_args: Optional[Dict] = None) -> Optional[str]:
    """
    For GUI: generate a plot and save it to ``output_folder``.

    Args:
        input_path: Input data file (csv/xlsx)
        plot_type: Plot method, e.g. 'roc_curve', 'precision_recall', 'confusion_matrix'
        plot_args: Extra arguments for the plot method

    Returns:
        Path to the saved plot or None if failed
    """
    try:
        if plot_args is None:
            plot_args = {}
            
        # Validate input file
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
            
        df = pd.read_csv(input_path)
        if df.empty:
            raise ValueError(f"Input file is empty: {input_path}")
            
        plotter = Plotting()
        
        # Map plot_type to method
        plot_methods = {
            'roc_curve': plotter.plot_roc_curve,
            'precision_recall': plotter.plot_precision_recall,
            'confusion_matrix': plotter.plot_confusion_matrix,
            'roc_curve_combined': plotter.roc_curve_combined,
            'precision_recall_combined': plotter.precision_recall_combined,
            'heatmap_of_results_each_metric': Plotting.heatmap_of_results_each_metric,
            'plot_selected_features_boxplot': plotter.plot_selected_features_boxplot,
            'plot_combined_roc_by_classifier': plotter.plot_combined_roc_by_classifier,
            'plot_combined_confusion_matrices': plotter.plot_combined_confusion_matrices,
            'plot_feature_importance': plotter.plot_feature_importance,
            'plot_performance_comparison': plotter.plot_performance_comparison,
            'bitmap': plotter.bitmap,
            'histoplot': plotter.histoplot,
            'heatmap_of_results_of_metric': Plotting.heatmap_of_results_of_metric,
        }
        
        if plot_type not in plot_methods:
            available_types = list(plot_methods.keys())
            raise ValueError(f"Unknown plot_type: {plot_type}. Available: {available_types}")
            
        method = plot_methods[plot_type]
        
        # For static/class methods, pass df as first arg if needed
        if plot_type in ['heatmap_of_results_each_metric', 'heatmap_of_results_of_metric']:
            return method(df, **plot_args, output_folder=output_folder)
        else:
            return method(df, output_folder=output_folder, **plot_args)
            
    except Exception as e:
        print(f"Error in run_plotting: {e}")
        return None
def plot_prediction_distribution(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                   clf: str, output_folder: str, subset: str = 'train') -> Optional[str]:
        """Plot the distribution of prediction probabilities.

        Returns:
            Path to saved plot file or None if failed
        """
        try:
            # Validate inputs
            if y_true is None or y_pred_proba is None:
                self.logger.error(f"y_true or y_pred_proba is None for {clf}")
                return None
                
            if len(y_true) != len(y_pred_proba):
                self.logger.error(f"y_true and y_pred_proba have different lengths for {clf}")
                return None
            
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=self.config.default_figsize, facecolor=self.config.background_color,
            )
            fig.patch.set_facecolor(self.config.background_color)
            
            # Subplot 1: Prediction probabilities histogram
            ax1.set_facecolor(self.config.default_colors['background'])
            
            # Separate probabilities by true class
            prob_class_0 = y_pred_proba[y_true == 0]
            prob_class_1 = y_pred_proba[y_true == 1]
            
            # Create histogram
            bins = np.linspace(0, 1, 21)
            ax1.hist(prob_class_0, bins=bins, alpha=0.7, label='Class 0', 
                    color=self.config.default_colors['roc'], edgecolor='black', linewidth=0.5)
            ax1.hist(prob_class_1, bins=bins, alpha=0.7, label='Class 1', 
                    color=self.config.default_colors['pr'], edgecolor='black', linewidth=0.5)
            
            ax1.set_xlabel('Prediction Probability', fontsize=self.config.font_settings['label_size'])
            ax1.set_ylabel('Frequency', fontsize=self.config.font_settings['label_size'])
            ax1.set_title('Prediction Probability Distribution', fontsize=self.config.font_settings['title_size'])
            ax1.legend(fontsize=self.config.font_settings['tick_size'])
            ax1.grid(False)
            ax1.set_xlim(0, 1)
            
            # Subplot 2: Accuracy vs Threshold
            ax2.set_facecolor(self.config.default_colors['background'])
            
            thresholds = np.linspace(0, 1, 100)
            accuracies = []
            for threshold in thresholds:
                y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                acc = accuracy_score(y_true, y_pred_thresh)
                accuracies.append(acc)
            
            ax2.plot(thresholds, accuracies, color=self.config.default_colors['roc'], 
                    linewidth=2, label='Accuracy')
            ax2.set_xlabel('Threshold', fontsize=self.config.font_settings['label_size'])
            ax2.set_ylabel('Accuracy', fontsize=self.config.font_settings['label_size'])
            ax2.set_title('Accuracy vs Threshold', fontsize=self.config.font_settings['title_size'])
            ax2.grid(False)
            ax2.set_xlim(0, 1)
            ax2.set_ylim(0, 1)
            
            # Overall title
            fig.suptitle(f'Prediction Analysis - {clf} ({subset.title()})', 
                        fontsize=self.config.font_settings['title_size'] + 2, 
                        fontweight='bold')
            
            # Adjust layout
            plt.tight_layout()
            plt.subplots_adjust(top=0.9)
            
            # Save plot
            filename = f"{clf}_prediction_distribution_{subset}.png"
            output_path = os.path.join(output_folder, filename)
            ensure_white_figure_background(fig)
            plt.savefig(output_path, **self.config.savefig_kwargs())
            plt.close()
            
            self.logger.info(f"Prediction distribution plot saved: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error creating prediction distribution plot for {clf}: {e}")
            plt.close()
            return None



