# -*- coding: utf-8 -*-
"""
Live matplotlib rendering for classification plots in VisualizationGUI.

``ClassificationPlots`` styles and draws precomputed payloads (ROC, PR,
confusion matrix, separation, gains/lift, decision curve) for Train, Test
and/or External; it does not train models or compute metrics. Binary ROC/PR
can overlay splits on one axes; the other plots use side-by-side panels.
Styling follows the GUI theme via ``PlottingConfig`` and ``gui_theme``.
Entry points: ``draw_on_figure``, ``draw_both_on_figure``, ``draw_triple_on_figure``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn import metrics

from classification.classification_visualization import confusion_matrix_axis_labels
from shared.plots.plotting import Plotting, PlottingConfig, draw_pr_no_skill_lines


class ClassificationPlots:
    _TITLE_FONT_SIZE = 10
    _TITLE_PAD = 8
    _CURVE_LINEWIDTH = Plotting._CURVE_LINEWIDTH
    _CURVE_FILL_ALPHA = Plotting._CURVE_FILL_ALPHA
    _REFERENCE_LINEWIDTH = Plotting._REFERENCE_LINEWIDTH

    def __init__(self):
        self.config = PlottingConfig()
        self.logger = logging.getLogger(__name__)
        self.refresh_plot_theme()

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

    @staticmethod
    def _subset_display_name(subset: str) -> str:
        s = (subset or 'train').strip().lower()
        return {'train': 'Train', 'test': 'Test', 'external': 'External'}.get(s, s.title())

    def _subset_title(self, subset: str) -> str:
        return f'({subset.capitalize()})'

    def _style_axes(
        self, ax, *, title: str = '', title_fontsize: Optional[int] = None,
        tick_fontsize: Optional[int] = None,
    ) -> None:
        """
        Apply shared QuadML axes styling for classification plots.

        Syncs the axes with the current GUI light/dark theme, hides the top and
        right spines, styles left/bottom spines, disables the grid, sets tick
        colors/sizes from ``PlottingConfig``, and optionally draws a title.
        Called at the end of each ``_render_*`` method so panels look consistent.
        """
        from shared.gui.gui_theme import apply_matplotlib_axes_theme, matplotlib_theme_tokens
        t = matplotlib_theme_tokens()
        apply_matplotlib_axes_theme(ax, t=t)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        for spine in ('left', 'bottom'):
            ax.spines[spine].set_color(t['spine'])
            ax.spines[spine].set_linewidth(1.2)
        ax.grid(False)
        if title:
            ax.set_title(
                title,
                fontsize=title_fontsize if title_fontsize is not None else self._TITLE_FONT_SIZE,
                fontweight='normal',
                color=t['title'],
                pad=self._TITLE_PAD,
            )
        ax.tick_params(
            axis='both',
            colors=t['tick'],
            labelsize=tick_fontsize if tick_fontsize is not None else self.config.font_settings['tick_size'],
        )

    @staticmethod
    def _curve_font_sizes(font_size: Optional[int] = None) -> Dict[str, int]:
        if font_size is None:
            return {'label': 11, 'title': 10, 'legend': 6, 'tick': 10}
        return {
            'label': font_size + 4,
            'title': font_size + 3,
            'legend': max(font_size, 6),
            'tick': font_size,
        }

    @staticmethod
    def _pr_font_sizes(font_size: Optional[int] = None) -> Dict[str, int]:
        return ClassificationPlots._curve_font_sizes(font_size)

    @staticmethod
    def _cm_font_sizes(font_size: Optional[int] = None) -> Dict[str, int]:
        if font_size is None:
            return {'label': 11, 'title': 10, 'tick': 10, 'cell_base': 11}
        return {
            'label': font_size + 4,
            'title': font_size + 3,
            'tick': font_size + 3,
            'cell_base': font_size + 4,
        }

    @staticmethod
    def _legend_loc(legend_position: Optional[str], *, default: str = 'lower right') -> str:
        if not legend_position:
            return default
        return {
            'Top Right': 'upper right',
            'Top Left': 'upper left',
            'Bottom Right': 'lower right',
            'Bottom Left': 'lower left',
            'Best': 'best',
        }.get(legend_position, default)

    @staticmethod
    def _cmap_from_color(hex_color: str) -> LinearSegmentedColormap:
        return Plotting.confusion_colormap(hex_color)

    @staticmethod
    def _class_labels(class_names, n_classes: int, *, is_binary: bool = False) -> list:
        return confusion_matrix_axis_labels(class_names, n_classes)

    def _render_confusion_matrix_axes(
        self,
        ax,
        cm: np.ndarray,
        *,
        subset: str,
        cmap_name: str | LinearSegmentedColormap = 'Blues',
        class_names: Optional[list] = None,
        font_size: Optional[int] = None,
    ) -> None:
        """
        Draw a confusion matrix heatmap on ``ax`` for one subset.

        Counts are the search-time hard labels (binary: Train-locked ``p_t``;
        multiclass: argmax). Cells show the count and the row-normalized
        percentage. ``cmap`` may be a cmap name, a ``LinearSegmentedColormap``
        or a hex color. Ticks use ``class_names`` when given; title is the subset.
        """
        cm = np.asarray(cm)
        is_binary = cm.shape == (2, 2)
        n_classes = cm.shape[0]
        sizes = self._cm_font_sizes(font_size)
        cm_percent = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]
        cm_percent = np.nan_to_num(cm_percent, nan=0.0)
        labels = []
        for value, percent in zip(cm.flatten(), cm_percent.flatten()):
            labels.append(f'{int(value)}\n({percent:.1%})')
        labels = np.array(labels).reshape(cm.shape)

        class_labels = self._class_labels(class_names, n_classes, is_binary=is_binary)

        if isinstance(cmap_name, str) and cmap_name.startswith('#'):
            cmap = self._cmap_from_color(cmap_name)
        elif isinstance(cmap_name, LinearSegmentedColormap):
            cmap = cmap_name
        elif isinstance(cmap_name, str) and cmap_name == 'Blues':
            cmap = Plotting.confusion_colormap()
        else:
            cmap = plt.get_cmap(cmap_name)

        vmax = float(cm.max()) if cm.size else 1.0
        if vmax <= 0:
            vmax = 1.0
        im = ax.imshow(cm, interpolation='nearest', cmap=cmap, aspect='auto', vmin=0, vmax=vmax)
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        thresh = vmax / 2.0
        cell_font = max(6, sizes['cell_base'] - n_classes // 2)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, labels[i, j],
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else '#1f2933',
                    fontsize=cell_font,
                    fontweight='normal',
                )
        self._style_axes(
            ax, title=self._subset_display_name(subset), title_fontsize=sizes['title'],
            tick_fontsize=sizes['tick'],
        )
        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        if is_binary:
            ax.set_xticklabels(class_labels, fontsize=sizes['tick'])
            ax.set_yticklabels(class_labels, fontsize=sizes['tick'])
            ax.set_xlabel(
                'Predicted Label', fontsize=sizes['label'],
                color=self.config.default_colors['text'],
            )
            ax.set_ylabel(
                'Actual Label', fontsize=sizes['label'],
                color=self.config.default_colors['text'],
                labelpad=8,
            )
        else:
            # Multiclass: vertical tick labels so long class names do not overlap.
            ax.set_xticklabels(
                class_labels, fontsize=sizes['tick'],
                rotation=90, ha='center', va='top',
            )
            ax.set_yticklabels(class_labels, fontsize=sizes['tick'])
            ax.set_xlabel(
                'Predicted Label', fontsize=sizes['label'],
                color=self.config.default_colors['text'],
                labelpad=6,
            )
            # Keep "Actual Label" clear of long y-tick labels and the figure edge.
            ax.tick_params(axis='y', pad=2)
            ax.set_ylabel(
                'Actual Label', fontsize=sizes['label'],
                color=self.config.default_colors['text'],
                labelpad=16,
            )
            ax.yaxis.set_label_coords(-0.20, 0.5)

    @staticmethod
    def _adjust_multiclass_confusion_matrix_layout(fig, n_classes: int) -> None:
        """Reserve left/bottom space so multiclass CM labels stay visible."""
        try:
            n = int(n_classes or 0)
        except (TypeError, ValueError):
            return
        if n <= 2:
            return
        try:
            fig.tight_layout()
        except Exception:
            pass
        # Vertical x labels need bottom room; ylabel needs left room beside colorbars.
        bottom = min(0.36, 0.16 + 0.028 * min(n, 10))
        left = 0.11
        try:
            fig.subplots_adjust(left=left, bottom=bottom, wspace=0.38, right=0.96)
        except Exception:
            pass

    @staticmethod
    def _is_effective_fill_color(fill_color: Optional[str]) -> bool:
        if not fill_color:
            return False
        color = str(fill_color).strip().lower()
        if color in ('none', 'transparent', 'white', '#fff', '#ffffff'):
            return False
        return True

    def _fill_under_curve(
        self,
        ax,
        x: np.ndarray,
        y: np.ndarray,
        *,
        fill_color: Optional[str],
        baseline: float = 0.0,
    ) -> None:
        if not self._is_effective_fill_color(fill_color):
            return
        x = np.asarray(x, dtype=float).flatten()
        y = np.asarray(y, dtype=float).flatten()
        if x.size == 0 or y.size == 0 or x.size != y.size:
            return
        order = np.argsort(x, kind='mergesort')
        x = x[order]
        y = y[order]
        ax.fill_between(
            x, y, baseline, color=fill_color, alpha=self._CURVE_FILL_ALPHA, zorder=2,
        )

    def _render_roc_axes(
        self,
        ax,
        fpr: np.ndarray,
        tpr: np.ndarray,
        *,
        subset: str,
        curve_color: str,
        auc_value: Optional[float] = None,
        linestyle: str = '-',
        fill_color: Optional[str] = None,
        font_size: Optional[int] = None,
    ) -> None:
        """
        Draw a binary ROC curve (FPR vs TPR) on ``ax`` for one subset.

        Plots the model curve with an AUC label, a dashed chance baseline
        (y = x), and an optional fill under the curve. If ``auc_value`` is
        omitted, it is computed with ``sklearn.metrics.auc``. Axes are
        limited to roughly [0, 1] and titled with the subset name.
        """
        sizes = self._curve_font_sizes(font_size)
        fpr = np.asarray(fpr, dtype=float).flatten()
        tpr = np.asarray(tpr, dtype=float).flatten()
        if auc_value is None:
            auc_value = metrics.auc(fpr, tpr)
        self._fill_under_curve(ax, fpr, tpr, fill_color=fill_color, baseline=0.0)
        ax.plot(
            fpr, tpr, color=curve_color, linewidth=self._CURVE_LINEWIDTH,
            linestyle=linestyle,
            label=f'{subset.capitalize()} (AUC = {auc_value:.3f})', alpha=0.95, zorder=3,
        )
        ax.plot(
            [0, 1], [0, 1], color='#8a8a8a', linestyle='--',
            linewidth=self._REFERENCE_LINEWIDTH, alpha=0.75, zorder=1,
        )
        ax.set_xlabel(
            'False Positive Rate', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_ylabel(
            'True Positive Rate (Sensitivity)', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=sizes['tick'])
        ax.grid(False)
        self._style_axes(ax, title=self._subset_display_name(subset), title_fontsize=sizes['title'], tick_fontsize=sizes['tick'])

    def _render_multiclass_roc_axes(
        self, ax, payload: Dict[str, Any], *, subset: str, font_size: Optional[int] = None,
        class_colors=None, class_linestyles=None,
        pale_other_curves: bool = False, active_class_index=None,
    ) -> None:
        sizes = self._curve_font_sizes(font_size)
        fpr_ovr = payload.get('fpr_ovr') or []
        tpr_ovr = payload.get('tpr_ovr') or []
        auc_ovr = payload.get('auc_ovr') or []
        class_names = payload.get('class_names') or []
        default_colors = plt.cm.tab10.colors
        focus = None
        if pale_other_curves and active_class_index is not None:
            try:
                focus = int(active_class_index)
            except (TypeError, ValueError):
                focus = None
        for i, (fpr_i, tpr_i) in enumerate(zip(fpr_ovr, tpr_ovr)):
            if fpr_i is None or tpr_i is None:
                continue
            fpr_arr = np.asarray(fpr_i, dtype=float).flatten()
            tpr_arr = np.asarray(tpr_i, dtype=float).flatten()
            if fpr_arr.size == 0 or tpr_arr.size == 0:
                continue
            label = self._class_labels(class_names, len(fpr_ovr), is_binary=False)[i]
            if i < len(auc_ovr) and auc_ovr[i] is not None:
                try:
                    label = f'{label} (AUC = {float(auc_ovr[i]):.3f})'
                except (TypeError, ValueError):
                    pass
            if class_colors and i < len(class_colors) and class_colors[i]:
                color = class_colors[i]
            else:
                color = default_colors[i % len(default_colors)]
            ls = '-'
            if class_linestyles and i < len(class_linestyles) and class_linestyles[i]:
                ls = class_linestyles[i]
            alpha = 0.92
            linewidth = self._CURVE_LINEWIDTH
            zorder = 3
            if focus is not None and i != focus:
                color = self._pale_hex_color(color)
                alpha = 0.18
                linewidth = max(1.0, float(self._CURVE_LINEWIDTH) * 0.65)
                zorder = 2
                label = '_nolegend_'
            ax.plot(
                fpr_arr, tpr_arr, color=color, linestyle=ls,
                linewidth=linewidth, label=label, alpha=alpha, zorder=zorder,
            )
        ax.plot(
            [0, 1], [0, 1], color='#8a8a8a', linestyle='--',
            linewidth=self._REFERENCE_LINEWIDTH, alpha=0.75, zorder=1,
        )
        ax.set_xlabel(
            'False Positive Rate', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_ylabel(
            'True Positive Rate (Sensitivity)', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=sizes['tick'])
        ax.grid(False)
        title = self._subset_display_name(subset)
        macro_auc = payload.get('macro_auc')
        if macro_auc is not None:
            try:
                title += f'\nMacro AUC = {float(macro_auc):.3f}'
            except (TypeError, ValueError):
                pass
        self._style_axes(ax, title=title, title_fontsize=sizes['title'], tick_fontsize=sizes['tick'])

    @staticmethod
    def _pale_hex_color(color, amount: float = 0.78) -> str:
        """Blend a curve color toward white for Pale other curves."""
        text = str(color or '').strip()
        if text.startswith('#') and len(text) >= 7:
            r = int(text[1:3], 16)
            g = int(text[3:5], 16)
            b = int(text[5:7], 16)
        elif isinstance(color, (tuple, list)) and len(color) >= 3:
            r, g, b = color[:3]
            if max(float(r), float(g), float(b)) <= 1.0:
                r, g, b = int(round(float(r) * 255)), int(round(float(g) * 255)), int(round(float(b) * 255))
            else:
                r, g, b = int(r), int(g), int(b)
        else:
            return '#c8c8c8'
        amount = min(0.95, max(0.0, float(amount)))
        r = int(r + (255 - r) * amount)
        g = int(g + (255 - g) * amount)
        b = int(b + (255 - b) * amount)
        return f'#{r:02x}{g:02x}{b:02x}'

    def _render_multiclass_pr_axes(
        self, ax, payload: Dict[str, Any], *, subset: str, font_size: Optional[int] = None,
        class_colors=None, class_linestyles=None,
        pale_other_curves: bool = False, active_class_index=None,
    ) -> None:
        sizes = self._pr_font_sizes(font_size)
        precision_ovr = payload.get('precision_ovr') or []
        recall_ovr = payload.get('recall_ovr') or []
        ap_ovr = payload.get('ap_ovr') or []
        class_names = payload.get('class_names') or []
        default_colors = plt.cm.tab10.colors
        focus = None
        if pale_other_curves and active_class_index is not None:
            try:
                focus = int(active_class_index)
            except (TypeError, ValueError):
                focus = None
        no_skill = []
        for i, (prec_i, rec_i) in enumerate(zip(precision_ovr, recall_ovr)):
            if prec_i is None or rec_i is None:
                continue
            prec_arr = np.asarray(prec_i, dtype=float).flatten()
            rec_arr = np.asarray(rec_i, dtype=float).flatten()
            if prec_arr.size == 0 or rec_arr.size == 0:
                continue
            label = self._class_labels(class_names, len(precision_ovr), is_binary=False)[i]
            class_name = label
            if i < len(ap_ovr) and ap_ovr[i] is not None:
                try:
                    label = f'{label} (AP = {float(ap_ovr[i]):.3f})'
                except (TypeError, ValueError):
                    pass
            if class_colors and i < len(class_colors) and class_colors[i]:
                color = class_colors[i]
            else:
                color = default_colors[i % len(default_colors)]
            ls = '-'
            if class_linestyles and i < len(class_linestyles) and class_linestyles[i]:
                ls = class_linestyles[i]
            alpha = 0.92
            linewidth = self._CURVE_LINEWIDTH
            zorder = 3
            if focus is not None and i != focus:
                color = self._pale_hex_color(color)
                alpha = 0.18
                linewidth = max(1.0, float(self._CURVE_LINEWIDTH) * 0.65)
                zorder = 2
                label = '_nolegend_'
            ax.plot(
                rec_arr, prec_arr, color=color, linestyle=ls,
                linewidth=linewidth, label=label, alpha=alpha, zorder=zorder,
            )
            if focus is None or i == focus:
                no_skill.append((prec_arr, rec_arr, color, class_name))
        draw_pr_no_skill_lines(ax, no_skill, self._REFERENCE_LINEWIDTH)
        ax.set_xlabel(
            'Recall (Sensitivity)', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_ylabel(
            'Precision (PPV)', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=sizes['tick'])
        ax.grid(False)
        title = self._subset_display_name(subset)
        macro_ap = payload.get('macro_ap')
        if macro_ap is not None:
            try:
                title += f'\nMacro AP = {float(macro_ap):.3f}'
            except (TypeError, ValueError):
                pass
        self._style_axes(ax, title=title, title_fontsize=sizes['title'], tick_fontsize=sizes['tick'])

    def _render_per_class_metrics_axes(self, ax, payload: Dict[str, Any], *, subset: str) -> None:
        precision = payload.get('precision') or []
        recall = payload.get('recall') or []
        f1 = payload.get('f1') or []
        n_classes = len(f1)
        if n_classes == 0:
            return
        labels = self._class_labels(payload.get('class_names'), n_classes, is_binary=False)
        x = np.arange(n_classes)
        width = 0.24
        bar_kw = dict(edgecolor='white', linewidth=0.6, alpha=0.92)
        ax.bar(x - width, precision, width, label='Precision (PPV)', color='#fd7e14', **bar_kw)
        ax.bar(x, recall, width, label='Recall (Sensitivity)', color='#17a2b8', **bar_kw)
        ax.bar(x + width, f1, width, label='F1', color='#20c997', **bar_kw)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=6)
        ax.set_ylabel('Score', fontsize=11, color=self.config.default_colors['text'])
        ax.set_ylim(0, 1.05)
        title = f'{self._subset_title(subset)} — Precision (PPV)–Recall (Sensitivity) F1-Score'
        mp, mr, mf = payload.get('macro_precision'), payload.get('macro_recall'), payload.get('macro_f1')
        if any(v is not None for v in (mp, mr, mf)):
            parts = []
            if mp is not None:
                parts.append(f'Macro P={mp:.3f}')
            if mr is not None:
                parts.append(f'R={mr:.3f}')
            if mf is not None:
                parts.append(f'F1={mf:.3f}')
            title += '\n' + ', '.join(parts)
        self._style_axes(ax, title=title)
        ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

    def _render_pr_axes(
        self,
        ax,
        precision: np.ndarray,
        recall: np.ndarray,
        *,
        subset: str,
        curve_color: str,
        linestyle: str = '-',
        fill_color: Optional[str] = None,
        font_size: Optional[int] = None,
    ) -> None:
        sizes = self._pr_font_sizes(font_size)
        precision = np.asarray(precision, dtype=float).flatten()
        recall = np.asarray(recall, dtype=float).flatten()
        self._fill_under_curve(ax, recall, precision, fill_color=fill_color, baseline=0.0)
        ax.plot(
            recall, precision, color=curve_color, linewidth=self._CURVE_LINEWIDTH,
            linestyle=linestyle,
            label=f'{subset.capitalize()}', alpha=0.95, zorder=3,
        )
        draw_pr_no_skill_lines(
            ax, [(precision, recall, curve_color, subset.capitalize())], self._REFERENCE_LINEWIDTH,
        )
        ax.set_xlabel(
            'Recall (Sensitivity)', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_ylabel(
            'Precision (PPV)', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=sizes['tick'])
        ax.grid(False)
        self._style_axes(ax, title=self._subset_display_name(subset), title_fontsize=sizes['title'], tick_fontsize=sizes['tick'])

    def _render_separation_axes(
        self,
        ax,
        payload: Dict[str, Any],
        *,
        subset: str,
        neg_color: str = '#1f77b4',
        pos_color: str = '#2ca02c',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        sizes = self._curve_font_sizes(font_size)
        y_true = np.asarray(payload['y_true'], dtype=float).flatten()
        y_scores = np.asarray(payload['y_scores'], dtype=float).flatten()
        if y_true.size == 0 or y_scores.size == 0 or y_true.size != y_scores.size:
            return

        class_values = payload.get('class_values')
        if class_values is not None:
            unique_classes = np.asarray(class_values, dtype=float).flatten()
        else:
            unique_classes = np.unique(y_true)
        if unique_classes.size != 2:
            return

        neg_mask = y_true == unique_classes[0]
        pos_mask = y_true == unique_classes[1]
        neg_scores = y_scores[neg_mask]
        pos_scores = y_scores[pos_mask]
        if neg_scores.size == 0 or pos_scores.size == 0:
            return

        bins = payload.get('bins')
        if bins is not None:
            bins = np.asarray(bins, dtype=float).flatten()
        else:
            bins = np.linspace(0.0, 1.0, 21)

        def _code_name(value):
            return f'Class {int(value) if value == int(value) else value}'

        display = payload.get('class_display')
        if display is not None and len(display) == 2:
            neg_name, pos_name = str(display[0]), str(display[1])
        else:
            neg_name, pos_name = _code_name(unique_classes[0]), _code_name(unique_classes[1])
        ovr_class = payload.get('class_label')

        ax.hist(
            neg_scores,
            bins=bins,
            density=True,
            alpha=0.45,
            color=neg_color,
            edgecolor='white',
            linewidth=0.8,
            label=neg_name,
        )
        ax.hist(
            pos_scores,
            bins=bins,
            density=True,
            alpha=0.45,
            color=pos_color,
            edgecolor='white',
            linewidth=0.8,
            label=pos_name,
        )

        try:
            q1 = float(np.nanquantile(y_scores, 0.25))
            q2 = float(np.nanquantile(y_scores, 0.50))
            q3 = float(np.nanquantile(y_scores, 0.75))
            for q, lbl in ((q1, 'Q1'), (q2, 'Median'), (q3, 'Q3')):
                ax.axvline(q, color='#7f8c8d', linestyle='--', linewidth=1.0, alpha=0.7)
                ax.text(
                    q, ax.get_ylim()[1] * 0.98, lbl,
                    ha='right', va='top', fontsize=max(sizes['tick'], 6), color='#7f8c8d',
                )
        except Exception:
            pass

        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(
            f'Predicted Probability ({ovr_class if ovr_class else "Positive Class"})',
            fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.set_ylabel(
            'Density', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax.tick_params(labelsize=sizes['tick'], colors=self.config.default_colors['text'])
        self._style_axes(
            ax,
            title=(
                f'Class Probability Distributions {self._subset_title(subset)}'
                + (f' ({ovr_class} vs Rest)' if ovr_class else '')
            ),
            title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
        )
        legend_loc = self._legend_loc(legend_position, default='upper right')
        ax.legend(
            loc=legend_loc, ncol=2, fontsize=sizes['legend'], frameon=True, framealpha=0.9,
        )

    def _render_cumulative_gains_lift_axes(
        self,
        axes,
        payload: Dict[str, Any],
        *,
        subset: str,
        gains_color: str = '#1f77b4',
        lift_color: str = '#2ca02c',
        model_linestyle: str = '-',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
    ) -> None:
        """
        Draw gains (vs random baseline) and lift (vs 1.0) for one subset.

        ``axes`` must be ``(ax_gain, ax_lift)``; ``payload`` supplies
        ``sample_pct``, ``gains``, ``baseline`` and ``lift``. Gains are filled
        where the model beats baseline; both panels are titled with the subset.
        """
        sizes = self._curve_font_sizes(font_size)
        legend_loc = self._legend_loc(legend_position, default='lower right')
        sample_pct = np.asarray(payload['sample_pct'], dtype=float).flatten()
        gains = np.asarray(payload['gains'], dtype=float).flatten()
        baseline = np.asarray(payload['baseline'], dtype=float).flatten()
        lift = np.asarray(payload['lift'], dtype=float).flatten()
        ax_gain, ax_lift = axes

        ax_gain.plot(
            sample_pct, gains, color=gains_color, linewidth=self._CURVE_LINEWIDTH,
            linestyle=model_linestyle, label='Model',
        )
        ax_gain.plot(
            sample_pct, baseline, color='#8a8a8a', linestyle='--',
            linewidth=self._REFERENCE_LINEWIDTH, label='Baseline',
        )
        ax_gain.fill_between(
            sample_pct, baseline, gains, where=gains >= baseline,
            color=gains_color, alpha=self._CURVE_FILL_ALPHA,
        )
        ax_gain.set_xlim(0.0, 1.0)
        ax_gain.set_ylim(0.0, 1.02)
        ax_gain.set_xlabel(
            'Fraction of Samples', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax_gain.set_ylabel(
            'Fraction of Positives Captured', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax_gain.tick_params(labelsize=sizes['tick'])
        self._style_axes(
            ax_gain, title=f'Cumulative Gains {self._subset_title(subset)}',
            title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
        )
        ax_gain.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)

        lift_legend_loc = self._legend_loc(legend_position, default='upper right')
        ax_lift.plot(
            sample_pct, lift, color=lift_color, linewidth=self._CURVE_LINEWIDTH,
            linestyle=model_linestyle, label='Model Lift',
        )
        ax_lift.axhline(
            1.0, color='#8a8a8a', linestyle='--',
            linewidth=self._REFERENCE_LINEWIDTH, label='Baseline',
        )
        ax_lift.set_xlim(0.0, 1.0)
        max_lift = float(np.nanmax(lift)) if np.isfinite(np.nanmax(lift)) else 1.0
        ax_lift.set_ylim(0.0, max(1.05, max_lift * 1.05))
        ax_lift.set_xlabel(
            'Fraction of Samples', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax_lift.set_ylabel(
            'Lift', fontsize=sizes['label'],
            color=self.config.default_colors['text'],
        )
        ax_lift.tick_params(labelsize=sizes['tick'])
        self._style_axes(
            ax_lift, title=f'Lift Chart {self._subset_title(subset)}',
            title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
        )
        ax_lift.legend(loc=lift_legend_loc, fontsize=sizes['legend'], framealpha=0.9)

    @staticmethod
    def _clip_decision_curve_arrays(
        threshold, y, max_threshold: float = 0.5, min_threshold: float = 0.0,
    ):
        threshold = np.asarray(threshold, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        if threshold.size == 0 or y.size != threshold.size:
            return threshold, y
        try:
            xmax = float(max_threshold)
        except (TypeError, ValueError):
            xmax = 0.5
        try:
            xmin = float(min_threshold)
        except (TypeError, ValueError):
            xmin = 0.0
        if not np.isfinite(xmax) or xmax <= 0.0:
            xmax = 0.5
        if not np.isfinite(xmin) or xmin < 0.0:
            xmin = 0.0
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        mask = (
            np.isfinite(threshold)
            & (threshold >= xmin - 1e-12)
            & (threshold <= xmax + 1e-12)
        )
        return threshold[mask], y[mask]

    @staticmethod
    def _smooth_decision_curve_arrays(threshold, y, smooth_frac: float = 0.0):
        """LOWESS smooth (dcurves ``smooth_frac``). 0 leaves the series unchanged."""
        t = np.asarray(threshold, dtype=float).ravel()
        v = np.asarray(y, dtype=float).ravel()
        try:
            frac = float(smooth_frac)
        except (TypeError, ValueError):
            return t, v
        if not np.isfinite(frac) or frac <= 0.0 or t.size < 4:
            return t, v
        finite = np.isfinite(t) & np.isfinite(v)
        if int(np.sum(finite)) < 4:
            return t, v
        frac = float(min(1.0, max(frac, 2.0 / float(np.sum(finite)))))
        try:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = lowess(
                v[finite], t[finite], frac=frac, it=0, return_sorted=True,
            )
            out = np.asarray(smoothed, dtype=float)
            if out.ndim != 2 or out.shape[0] < 2 or out.shape[1] < 2:
                return t, v
            return out[:, 0], out[:, 1]
        except Exception:
            return t, v

    def _xy_for_decision_curve(
        self, threshold, y, *, min_threshold: float, max_threshold: float,
        smooth_frac: float,
    ):
        t, v = self._clip_decision_curve_arrays(
            threshold, y, max_threshold=max_threshold, min_threshold=min_threshold,
        )
        return self._smooth_decision_curve_arrays(t, v, smooth_frac)

    @staticmethod
    def _resolve_decision_curve_ylim(ymin, ymax, y_series):
        """Y window for DCA: default just below 0 so large negatives are cropped."""
        try:
            y0 = float(ymin)
        except (TypeError, ValueError):
            y0 = -0.01
        if not np.isfinite(y0):
            y0 = -0.01
        y1 = None
        if ymax is not None and str(ymax).strip().lower() not in ('', 'auto', 'none'):
            try:
                y1 = float(ymax)
            except (TypeError, ValueError):
                y1 = None
            if y1 is not None and not np.isfinite(y1):
                y1 = None
        if y1 is None:
            y_hi = 0.05
            for y in y_series or []:
                arr = np.asarray(y, dtype=float).ravel()
                finite = arr[np.isfinite(arr)]
                if finite.size:
                    y_hi = max(y_hi, float(np.max(finite)))
            y1 = max(0.05, y_hi * 1.05)
        if y0 > y1:
            y0, y1 = y1, y0
        if y1 - y0 < 1e-6:
            y0 -= 0.01
            y1 += 0.05
        return y0, y1

    @staticmethod
    def _nia_from_net_benefit(threshold, nb, nb_all):
        """Net interventions avoided vs treat-all: (NB - NB_all) / (pt/(1-pt))."""
        threshold = np.asarray(threshold, dtype=float).ravel()
        nb = np.asarray(nb, dtype=float).ravel()
        nb_all = np.asarray(nb_all, dtype=float).ravel()
        if threshold.size == 0 or nb.size != threshold.size or nb_all.size != threshold.size:
            return np.zeros(threshold.shape, dtype=float)
        weight = np.divide(
            threshold, 1.0 - threshold,
            out=np.zeros_like(threshold, dtype=float),
            where=threshold < 1.0,
        )
        nia = np.zeros_like(threshold, dtype=float)
        nonzero = weight > 0.0
        nia[nonzero] = (nb[nonzero] - nb_all[nonzero]) / weight[nonzero]
        return nia

    def _render_decision_curve_axes(
        self,
        ax,
        payload: Dict[str, Any],
        *,
        subset: str,
        model_color: str = '#36A2EB',
        model_linestyle: str = '-',
        model_label: str = 'Model',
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
        model_alpha: float = 0.95,
        model_linewidth: Optional[float] = None,
        model_zorder: float = 3,
    ) -> None:
        """Net benefit (or interventions avoided) vs threshold for one split."""
        sizes = self._curve_font_sizes(font_size)
        graph_type = (graph_type or 'net_benefit').strip().lower()
        is_nia = graph_type in (
            'net_intervention_avoided', 'nia', 'interventions_avoided',
        )
        if model_linewidth is None:
            model_linewidth = self._CURVE_LINEWIDTH + 0.4
        reference_linewidth = self._REFERENCE_LINEWIDTH + 0.4
        threshold = np.asarray(payload.get('threshold'), dtype=float).ravel()
        if is_nia:
            y_model = np.asarray(payload.get('nb_intervention_avoided'), dtype=float).ravel()
            y_label = 'Net interventions avoided'
        else:
            y_model = np.asarray(payload.get('nb_model'), dtype=float).ravel()
            y_label = 'Net benefit'
        t_m, y_m = self._xy_for_decision_curve(
            threshold, y_model,
            min_threshold=min_threshold, max_threshold=max_threshold,
            smooth_frac=smooth_frac,
        )
        ax.plot(
            t_m, y_m, color=model_color, linewidth=model_linewidth,
            linestyle=model_linestyle, label=model_label,
            alpha=model_alpha, zorder=model_zorder,
        )
        from shared.gui.gui_theme import (
            apply_matplotlib_axes_theme,
            apply_matplotlib_figure_theme,
            matplotlib_theme_tokens,
        )
        t = matplotlib_theme_tokens()
        treat_all_color = '#FF6B6B' if t['figure'].lower() != '#ffffff' else '#c0392b'
        treat_none_color = t['text']
        zero_color = t['spine']
        if show_references:
            if is_nia:
                nb_all = np.asarray(payload.get('nb_all'), dtype=float).ravel()
                nb_none = np.asarray(payload.get('nb_none'), dtype=float).ravel()
                y_all = np.zeros_like(threshold, dtype=float)
                y_none = self._nia_from_net_benefit(threshold, nb_none, nb_all)
            else:
                y_all = payload.get('nb_all')
                y_none = payload.get('nb_none')
            t_all, y_all = self._xy_for_decision_curve(
                threshold, y_all,
                min_threshold=min_threshold, max_threshold=max_threshold,
                smooth_frac=smooth_frac,
            )
            t_none, y_none = self._xy_for_decision_curve(
                threshold, y_none,
                min_threshold=min_threshold, max_threshold=max_threshold,
                smooth_frac=smooth_frac,
            )
            ax.plot(
                t_all, y_all, color=treat_all_color, linewidth=reference_linewidth,
                linestyle='-', label='Treat All', alpha=0.95, zorder=2,
            )
            ax.plot(
                t_none, y_none, color=treat_none_color, linewidth=reference_linewidth,
                linestyle='--', label='Treat None', alpha=0.95, zorder=2,
            )
        for extra in extra_models or []:
            label, extra_payload, extra_color, extra_ls = extra[:4]
            extra_style = extra[4] if len(extra) >= 5 and isinstance(extra[4], dict) else {}
            extra_y_key = 'nb_intervention_avoided' if is_nia else 'nb_model'
            t_e, y_e = self._xy_for_decision_curve(
                extra_payload.get('threshold'), extra_payload.get(extra_y_key),
                min_threshold=min_threshold, max_threshold=max_threshold,
                smooth_frac=smooth_frac,
            )
            ax.plot(
                t_e, y_e, color=extra_color,
                linewidth=float(extra_style.get('linewidth', self._CURVE_LINEWIDTH)),
                linestyle=extra_ls or '-', label=label,
                alpha=float(extra_style.get('alpha', 0.95)),
                zorder=float(extra_style.get('zorder', 3)),
            )
        try:
            xmax = float(max_threshold)
        except (TypeError, ValueError):
            xmax = 0.5
        try:
            xmin = float(min_threshold)
        except (TypeError, ValueError):
            xmin = 0.0
        if not np.isfinite(xmax) or xmax <= 0.0:
            xmax = 0.5
        if not np.isfinite(xmin) or xmin < 0.0:
            xmin = 0.0
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        ax.set_xlim(xmin, max(xmin + 0.05, xmax))
        ax.axhline(0.0, color=zero_color, linewidth=0.8, alpha=0.75, zorder=1)
        ax.set_xlabel('Threshold probability', fontsize=sizes['label'], color=t['label'])
        ax.set_ylabel(y_label, fontsize=sizes['label'], color=t['label'])
        ax.tick_params(labelsize=sizes['tick'], colors=t['tick'])
        self._style_axes(
            ax, title=f'{y_label} {self._subset_title(subset)}',
            title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
        )
        ax.grid(True, color=t['grid'], alpha=0.45, linestyle='--', linewidth=0.6)
        ax.legend(
            loc=self._legend_loc(legend_position, default='best'),
            fontsize=sizes['legend'], framealpha=0.95,
        )
        apply_matplotlib_axes_theme(ax, t=t)
        apply_matplotlib_figure_theme(ax.figure, t=t)
        y0, y1 = self._resolve_decision_curve_ylim(
            ymin, ymax, [line.get_ydata() for line in ax.lines],
        )
        ax.set_ylim(y0, y1)

    def draw_on_figure(
        self,
        fig,
        category: str,
        payload: Dict[str, Any],
        subset: str,
        *,
        plot_color: str = '#36A2EB',
        cmap: str = 'Blues',
        plot_linestyle: str = '-',
        plot_fill_color: Optional[str] = None,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        neg_color: Optional[str] = None,
        pos_color: Optional[str] = None,
        graph_type: str = 'net_benefit',
        min_threshold: float = 0.0,
        max_threshold: float = 0.5,
        smooth_frac: float = 0.0,
        ymin: float = -0.01,
        ymax=None,
        class_colors=None,
        class_linestyles=None,
        pale_other_curves: bool = False,
        active_class_index=None,
    ) -> None:
        fig.clear()
        category = (category or '').strip().lower()
        subset = (subset or 'train').strip().lower()
        if category == 'cumulative_gains_lift':
            axes = fig.subplots(1, 2)
            self._render_cumulative_gains_lift_axes(
                axes, payload, subset=subset,
                gains_color=plot_color,
                lift_color=plot_color,
                model_linestyle=plot_linestyle,
                font_size=font_size,
                legend_position=legend_position,
            )
            fig.tight_layout()
            return

        ax = fig.add_subplot(111)
        if category == 'separation_plot':
            self._render_separation_axes(
                ax, payload, subset=subset,
                neg_color=neg_color or '#1f77b4',
                pos_color=pos_color or plot_color,
                font_size=font_size,
                legend_position=legend_position,
            )
            return

        if category == 'decision_curve':
            self._render_decision_curve_axes(
                ax, payload, subset=subset,
                model_color=plot_color,
                model_linestyle=plot_linestyle,
                font_size=font_size,
                legend_position=legend_position,
                graph_type=graph_type,
                min_threshold=min_threshold,
                max_threshold=max_threshold,
                smooth_frac=smooth_frac,
                ymin=ymin,
                ymax=ymax,
            )
            return

        if category == 'roc_curve':
            sizes = self._curve_font_sizes(font_size)
            if payload.get('multiclass'):
                self._render_multiclass_roc_axes(
                    ax, payload, subset=subset, font_size=font_size,
                    class_colors=class_colors,
                    class_linestyles=class_linestyles,
                    pale_other_curves=pale_other_curves,
                    active_class_index=active_class_index,
                )
            else:
                self._render_roc_axes(
                    ax, payload['fpr'], payload['tpr'],
                    subset=subset, curve_color=plot_color,
                    auc_value=payload.get('auc'),
                    linestyle=plot_linestyle,
                    fill_color=plot_fill_color,
                    font_size=font_size,
                )
            ax.legend(
                loc=self._legend_loc(legend_position, default='lower right'),
                fontsize=sizes['legend'], framealpha=0.9, ncol=1,
            )
        elif category == 'precision_recall':
            if payload.get('multiclass'):
                if payload.get('pr_curves') or payload.get('precision_ovr'):
                    sizes = self._pr_font_sizes(font_size)
                    self._render_multiclass_pr_axes(
                        ax, payload, subset=subset, font_size=font_size,
                        class_colors=class_colors,
                        class_linestyles=class_linestyles,
                        pale_other_curves=pale_other_curves,
                        active_class_index=active_class_index,
                    )
                    ax.legend(
                        loc=self._legend_loc(legend_position, default='lower left'),
                        fontsize=sizes['legend'], framealpha=0.9,
                    )
                else:
                    self._render_per_class_metrics_axes(ax, payload, subset=subset)
            else:
                self._render_pr_axes(
                    ax, payload['precision'], payload['recall'],
                    subset=subset, curve_color=plot_color,
                    linestyle=plot_linestyle,
                    fill_color=plot_fill_color,
                    font_size=font_size,
                )
                legend_font = self._curve_font_sizes(font_size)['legend']
                ax.legend(
                    loc=self._legend_loc(legend_position, default='lower left'),
                    fontsize=legend_font, framealpha=0.9,
                )
        elif category == 'confusion_matrix':
            cmap_obj = cmap
            if isinstance(cmap, str) and cmap.startswith('#'):
                cmap_obj = self._cmap_from_color(cmap)
            elif cmap == 'Blues':
                cmap_obj = Plotting.confusion_colormap()
            self._render_confusion_matrix_axes(
                ax, payload['cm'], subset=subset, cmap_name=cmap_obj,
                class_names=payload.get('class_names'),
                font_size=font_size,
            )
            try:
                n_cm = int(np.asarray(payload['cm']).shape[0])
                if n_cm > 2:
                    self._adjust_multiclass_confusion_matrix_layout(fig, n_cm)
                else:
                    fig.tight_layout()
            except Exception:
                pass
        else:
            ax.text(0.5, 0.5, f'Unknown plot category: {category}',
                    ha='center', va='center', transform=ax.transAxes)

    def draw_both_on_figure(
        self,
        fig,
        category: str,
        train_payload: Dict[str, Any],
        test_payload: Dict[str, Any],
        *,
        train_color: str = '#36A2EB',
        test_color: str = '#FF6384',
        train_linestyle: str = '-',
        test_linestyle: str = '-',
        train_fill_color: Optional[str] = None,
        test_fill_color: Optional[str] = None,
        first_subset: str = 'train',
        second_subset: str = 'test',
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        neg_color: Optional[str] = None,
        pos_color: Optional[str] = None,
        graph_type: str = 'net_benefit',
        min_threshold: float = 0.0,
        max_threshold: float = 0.5,
        smooth_frac: float = 0.0,
        ymin: float = -0.01,
        ymax=None,
        class_colors=None,
        class_linestyles=None,
        pale_other_curves: bool = False,
        active_class_index=None,
    ) -> None:
        fig.clear()
        category = (category or '').strip().lower()
        first_label = self._subset_display_name(first_subset)
        second_label = self._subset_display_name(second_subset)

        if category == 'confusion_matrix':
            ax_train = fig.add_subplot(1, 2, 1)
            ax_test = fig.add_subplot(1, 2, 2)
            self._render_confusion_matrix_axes(
                ax_train, train_payload['cm'], subset=first_subset,
                cmap_name=self._cmap_from_color(train_color),
                class_names=train_payload.get('class_names'),
                font_size=font_size,
            )
            self._render_confusion_matrix_axes(
                ax_test, test_payload['cm'], subset=second_subset,
                cmap_name=self._cmap_from_color(test_color),
                class_names=test_payload.get('class_names'),
                font_size=font_size,
            )
            try:
                n_cm = int(np.asarray(train_payload['cm']).shape[0])
                if n_cm > 2:
                    self._adjust_multiclass_confusion_matrix_layout(fig, n_cm)
                else:
                    fig.tight_layout()
            except Exception:
                fig.tight_layout()
            return

        if category == 'roc_curve' and train_payload.get('multiclass'):
            sizes = self._curve_font_sizes(font_size)
            ax_train = fig.add_subplot(1, 2, 1)
            ax_test = fig.add_subplot(1, 2, 2)
            self._render_multiclass_roc_axes(
                ax_train, train_payload, subset=first_subset, font_size=font_size,
                class_colors=class_colors,
                class_linestyles=class_linestyles,
                pale_other_curves=pale_other_curves,
                active_class_index=active_class_index,
            )
            self._render_multiclass_roc_axes(
                ax_test, test_payload, subset=second_subset, font_size=font_size,
                class_colors=class_colors,
                class_linestyles=class_linestyles,
                pale_other_curves=pale_other_curves,
                active_class_index=active_class_index,
            )
            legend_loc = self._legend_loc(legend_position, default='lower right')
            ax_train.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)
            ax_test.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)
            return

        if category == 'precision_recall' and train_payload.get('multiclass'):
            ax_train = fig.add_subplot(1, 2, 1)
            ax_test = fig.add_subplot(1, 2, 2)
            if train_payload.get('pr_curves') or train_payload.get('precision_ovr'):
                sizes = self._pr_font_sizes(font_size)
                legend_loc = self._legend_loc(legend_position, default='lower left')
                self._render_multiclass_pr_axes(
                    ax_train, train_payload, subset=first_subset, font_size=font_size,
                    class_colors=class_colors,
                    class_linestyles=class_linestyles,
                    pale_other_curves=pale_other_curves,
                    active_class_index=active_class_index,
                )
                self._render_multiclass_pr_axes(
                    ax_test, test_payload, subset=second_subset, font_size=font_size,
                    class_colors=class_colors,
                    class_linestyles=class_linestyles,
                    pale_other_curves=pale_other_curves,
                    active_class_index=active_class_index,
                )
                ax_train.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)
                ax_test.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)
            else:
                self._render_per_class_metrics_axes(ax_train, train_payload, subset=first_subset)
                self._render_per_class_metrics_axes(ax_test, test_payload, subset=second_subset)
            return

        if category == 'cumulative_gains_lift':
            axes = fig.subplots(2, 2)
            self._render_cumulative_gains_lift_axes(
                axes[0], train_payload, subset=first_subset,
                gains_color=train_color, lift_color=train_color,
                model_linestyle=train_linestyle,
                font_size=font_size,
                legend_position=legend_position,
            )
            self._render_cumulative_gains_lift_axes(
                axes[1], test_payload, subset=second_subset,
                gains_color=test_color, lift_color=test_color,
                model_linestyle=test_linestyle,
                font_size=font_size,
                legend_position=legend_position,
            )
            fig.tight_layout()
            return

        if category == 'separation_plot':
            ax_first = fig.add_subplot(1, 2, 1)
            ax_second = fig.add_subplot(1, 2, 2)
            self._render_separation_axes(
                ax_first, train_payload, subset=first_subset,
                neg_color=neg_color or train_color,
                pos_color=pos_color or test_color,
                font_size=font_size,
                legend_position=legend_position,
            )
            self._render_separation_axes(
                ax_second, test_payload, subset=second_subset,
                neg_color=neg_color or train_color,
                pos_color=pos_color or test_color,
                font_size=font_size,
                legend_position=legend_position,
            )
            fig.tight_layout()
            return

        if category == 'decision_curve':
            ax_first = fig.add_subplot(1, 2, 1)
            ax_second = fig.add_subplot(1, 2, 2)
            self._render_decision_curve_axes(
                ax_first, train_payload, subset=first_subset,
                model_color=train_color, model_linestyle=train_linestyle,
                font_size=font_size, legend_position=legend_position,
                graph_type=graph_type, min_threshold=min_threshold,
                max_threshold=max_threshold, smooth_frac=smooth_frac,
                ymin=ymin, ymax=ymax,
            )
            self._render_decision_curve_axes(
                ax_second, test_payload, subset=second_subset,
                model_color=test_color, model_linestyle=test_linestyle,
                font_size=font_size, legend_position=legend_position,
                graph_type=graph_type, min_threshold=min_threshold,
                max_threshold=max_threshold, smooth_frac=smooth_frac,
                ymin=ymin, ymax=ymax,
            )
            fig.tight_layout()
            try:
                from shared.gui.gui_theme import apply_matplotlib_figure_theme
                apply_matplotlib_figure_theme(fig)
            except Exception:
                pass
            return

        ax = fig.add_subplot(111)
        if category == 'roc_curve':
            sizes = self._curve_font_sizes(font_size)
            fpr_tr, tpr_tr = train_payload['fpr'], train_payload['tpr']
            fpr_te, tpr_te = test_payload['fpr'], test_payload['tpr']
            auc_tr = train_payload.get('auc')
            auc_te = test_payload.get('auc')
            if auc_tr is None:
                auc_tr = metrics.auc(fpr_tr, tpr_tr)
            if auc_te is None:
                auc_te = metrics.auc(fpr_te, tpr_te)
            self._fill_under_curve(ax, fpr_tr, tpr_tr, fill_color=train_fill_color, baseline=0.0)
            self._fill_under_curve(ax, fpr_te, tpr_te, fill_color=test_fill_color, baseline=0.0)
            ax.plot(
                fpr_tr, tpr_tr, color=train_color, linewidth=self._CURVE_LINEWIDTH,
                linestyle=train_linestyle,
                label=f'{first_label} (AUC = {auc_tr:.3f})', alpha=0.95, zorder=3,
            )
            ax.plot(
                fpr_te, tpr_te, color=test_color, linewidth=self._CURVE_LINEWIDTH,
                linestyle=test_linestyle,
                label=f'{second_label} (AUC = {auc_te:.3f})', alpha=0.95, zorder=3,
            )
            ax.plot(
                [0, 1], [0, 1], color='#8a8a8a', linestyle='--',
                linewidth=self._REFERENCE_LINEWIDTH, alpha=0.75, zorder=1,
            )
            ax.set_xlabel('False Positive Rate', fontsize=sizes['label'])
            ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=sizes['label'])
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.tick_params(labelsize=sizes['tick'])
            self._style_axes(
                ax, title=f'({first_label} vs {second_label})', title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
            )
            ax.legend(
                loc=self._legend_loc(legend_position, default='lower right'),
                fontsize=sizes['legend'], framealpha=0.9,
            )
        elif category == 'precision_recall':
            sizes = self._curve_font_sizes(font_size)
            self._fill_under_curve(
                ax,
                train_payload['recall'],
                train_payload['precision'],
                fill_color=train_fill_color,
                baseline=0.0,
            )
            self._fill_under_curve(
                ax,
                test_payload['recall'],
                test_payload['precision'],
                fill_color=test_fill_color,
                baseline=0.0,
            )
            ax.plot(
                train_payload['recall'], train_payload['precision'],
                color=train_color, linewidth=self._CURVE_LINEWIDTH,
                linestyle=train_linestyle, label=first_label, alpha=0.95, zorder=3,
            )
            ax.plot(
                test_payload['recall'], test_payload['precision'],
                color=test_color, linewidth=self._CURVE_LINEWIDTH,
                linestyle=test_linestyle, label=second_label, alpha=0.95, zorder=3,
            )
            draw_pr_no_skill_lines(
                ax,
                [
                    (train_payload['precision'], train_payload['recall'], train_color, first_label),
                    (test_payload['precision'], test_payload['recall'], test_color, second_label),
                ],
                self._REFERENCE_LINEWIDTH,
            )
            ax.set_xlabel('Recall (Sensitivity)', fontsize=sizes['label'])
            ax.set_ylabel('Precision (PPV)', fontsize=sizes['label'])
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.tick_params(labelsize=sizes['tick'])
            self._style_axes(
                ax, title=f'({first_label} vs {second_label})', title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
            )
            ax.legend(
                loc=self._legend_loc(legend_position, default='lower left'),
                fontsize=sizes['legend'], framealpha=0.9,
            )
        else:
            ax.text(0.5, 0.5, f'Unknown plot category: {category}',
                    ha='center', va='center', transform=ax.transAxes)

    def draw_triple_on_figure(
        self,
        fig,
        category: str,
        payloads: list,
        subsets: list,
        *,
        colors: list = None,
        linestyles: list = None,
        fill_colors: list = None,
        font_size: Optional[int] = None,
        legend_position: Optional[str] = None,
        neg_color: Optional[str] = None,
        pos_color: Optional[str] = None,
        graph_type: str = 'net_benefit',
        min_threshold: float = 0.0,
        max_threshold: float = 0.5,
        smooth_frac: float = 0.0,
        ymin: float = -0.01,
        ymax=None,
        class_colors=None,
        class_linestyles=None,
        pale_other_curves: bool = False,
        active_class_index=None,
    ) -> None:
        """Render up to three splits on one figure (Train & Test & External)."""
        fig.clear()
        category = (category or '').strip().lower()
        _default_colors = ['#36A2EB', '#FF6384', '#16a085']
        _default_ls = ['-', '--', '-.']
        colors = colors or _default_colors
        linestyles = linestyles or _default_ls
        fill_colors = fill_colors or [None, None, None]
        n = len(payloads)

        # Multiclass side-by-side panels
        if category == 'roc_curve' and payloads and payloads[0].get('multiclass'):
            sizes = self._curve_font_sizes(font_size)
            legend_loc = self._legend_loc(legend_position, default='lower right')
            for idx, (payload, subset) in enumerate(zip(payloads, subsets), start=1):
                ax = fig.add_subplot(1, n, idx)
                self._render_multiclass_roc_axes(
                    ax, payload, subset=subset, font_size=font_size,
                    class_colors=class_colors,
                    class_linestyles=class_linestyles,
                    pale_other_curves=pale_other_curves,
                    active_class_index=active_class_index,
                )
                ax.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)
            fig.tight_layout()
            return

        if category == 'precision_recall' and payloads and payloads[0].get('multiclass'):
            use_curves = payloads[0].get('pr_curves') or payloads[0].get('precision_ovr')
            sizes = self._pr_font_sizes(font_size)
            legend_loc = self._legend_loc(legend_position, default='lower left')
            for idx, (payload, subset) in enumerate(zip(payloads, subsets), start=1):
                ax = fig.add_subplot(1, n, idx)
                if use_curves:
                    self._render_multiclass_pr_axes(
                        ax, payload, subset=subset, font_size=font_size,
                        class_colors=class_colors,
                        class_linestyles=class_linestyles,
                        pale_other_curves=pale_other_curves,
                        active_class_index=active_class_index,
                    )
                    ax.legend(loc=legend_loc, fontsize=sizes['legend'], framealpha=0.9)
                else:
                    self._render_per_class_metrics_axes(ax, payload, subset=subset)
            fig.tight_layout()
            return

        if category == 'confusion_matrix':
            for idx, (payload, subset) in enumerate(zip(payloads, subsets), start=1):
                ax = fig.add_subplot(1, n, idx)
                self._render_confusion_matrix_axes(
                    ax, payload['cm'], subset=subset,
                    cmap_name=self._cmap_from_color(colors[idx - 1]),
                    class_names=payload.get('class_names'),
                    font_size=font_size,
                )
            try:
                self._adjust_multiclass_confusion_matrix_layout(
                    fig, int(np.asarray(payloads[0]['cm']).shape[0]),
                )
            except Exception:
                fig.tight_layout()
            return

        if category == 'decision_curve':
            for idx, (payload, subset, color, ls) in enumerate(
                zip(payloads, subsets, colors, linestyles), start=1,
            ):
                ax = fig.add_subplot(1, n, idx)
                self._render_decision_curve_axes(
                    ax, payload, subset=subset,
                    model_color=color, model_linestyle=ls,
                    font_size=font_size, legend_position=legend_position,
                    graph_type=graph_type, min_threshold=min_threshold,
                max_threshold=max_threshold, smooth_frac=smooth_frac,
                ymin=ymin, ymax=ymax,
                )
            fig.tight_layout()
            try:
                from shared.gui.gui_theme import apply_matplotlib_figure_theme
                apply_matplotlib_figure_theme(fig)
            except Exception:
                pass
            return

        if category == 'cumulative_gains_lift':
            axes = fig.subplots(n, 2)
            for row, (payload, subset, color, ls) in enumerate(
                zip(payloads, subsets, colors, linestyles)
            ):
                row_axes = axes[row] if n > 1 else axes
                self._render_cumulative_gains_lift_axes(
                    row_axes, payload, subset=subset,
                    gains_color=color, lift_color=color,
                    model_linestyle=ls,
                    font_size=font_size,
                    legend_position=legend_position,
                )
            fig.tight_layout()
            return

        if category == 'separation_plot':
            for idx, (payload, subset) in enumerate(zip(payloads, subsets), start=1):
                ax = fig.add_subplot(1, n, idx)
                self._render_separation_axes(
                    ax, payload, subset=subset,
                    neg_color=neg_color or colors[idx - 1],
                    pos_color=pos_color or colors[idx - 1],
                    font_size=font_size,
                    legend_position=legend_position,
                )
            fig.tight_layout()
            return

        # Binary ROC / PR: overlay all curves on one axes
        ax = fig.add_subplot(111)
        sizes = self._curve_font_sizes(font_size)
        if category == 'roc_curve':
            for payload, subset, color, ls, fc in zip(
                payloads, subsets, colors, linestyles, fill_colors
            ):
                fpr, tpr = payload['fpr'], payload['tpr']
                auc_val = payload.get('auc')
                if auc_val is None:
                    auc_val = metrics.auc(fpr, tpr)
                self._fill_under_curve(ax, fpr, tpr, fill_color=fc, baseline=0.0)
                ax.plot(
                    fpr, tpr, color=color, linewidth=self._CURVE_LINEWIDTH,
                    linestyle=ls,
                    label=f'{self._subset_display_name(subset)} (AUC = {auc_val:.3f})',
                    alpha=0.95, zorder=3,
                )
            ax.plot([0, 1], [0, 1], color='#8a8a8a', linestyle='--',
                    linewidth=self._REFERENCE_LINEWIDTH, alpha=0.75, zorder=1)
            ax.set_xlabel('False Positive Rate', fontsize=sizes['label'])
            ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=sizes['label'])
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.tick_params(labelsize=sizes['tick'])
            self._style_axes(
                ax, title='ROC Curves (Train & Test & External)',
                title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
            )
            ax.legend(
                loc=self._legend_loc(legend_position, default='lower right'),
                fontsize=sizes['legend'], framealpha=0.9,
            )
        elif category == 'precision_recall':
            for payload, subset, color, ls, fc in zip(
                payloads, subsets, colors, linestyles, fill_colors
            ):
                self._fill_under_curve(
                    ax, payload['recall'], payload['precision'], fill_color=fc, baseline=0.0,
                )
                ax.plot(
                    payload['recall'], payload['precision'],
                    color=color, linewidth=self._CURVE_LINEWIDTH,
                    linestyle=ls,
                    label=self._subset_display_name(subset),
                    alpha=0.95, zorder=3,
                )
            draw_pr_no_skill_lines(
                ax,
                [
                    (payload['precision'], payload['recall'], color, self._subset_display_name(subset))
                    for payload, subset, color in zip(payloads, subsets, colors)
                ],
                self._REFERENCE_LINEWIDTH,
            )
            ax.set_xlabel('Recall (Sensitivity)', fontsize=sizes['label'])
            ax.set_ylabel('Precision (PPV)', fontsize=sizes['label'])
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.tick_params(labelsize=sizes['tick'])
            self._style_axes(
                ax, title='Precision (PPV)–Recall (Sensitivity) Curves (Train & Test & External)',
                title_fontsize=sizes['title'], tick_fontsize=sizes['tick'],
            )
            ax.legend(
                loc=self._legend_loc(legend_position, default='lower left'),
                fontsize=sizes['legend'], framealpha=0.9,
            )
        else:
            ax.text(0.5, 0.5, f'Unknown plot category: {category}',
                    ha='center', va='center', transform=ax.transAxes)
