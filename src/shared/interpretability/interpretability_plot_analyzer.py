# -*- coding: utf-8 -*-
"""
Plain-language Analyze text for Interpretability plot popups.

extract_interpretability_analysis_context collects session facts (rankings,
mean |SHAP|, effect direction) and never raises. analyze_interpretability_plot
turns them into a narrative (what it shows, how to read it, evidence, next
checks, bottom line) worded for the mode's class score, numeric outcome or
S(t). Covers SHAP / Kernel SHAP, LIME, permutation, PDP/ICE, SurvSHAP,
SurvivalLIME, Cox HR/beta and AFT; unknown plot ids get a generic reading.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


def _norm(value: Any) -> str:
    return str(value or '').strip()


def _mode_outcome_phrase(gui_mode: str) -> str:
    mode = (gui_mode or '').strip().lower()
    if mode == 'regression':
        return 'the predicted numeric outcome'
    if mode == 'survival':
        return 'predicted risk / survival probability S(t)'
    return 'the model prediction (class score / output)'


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(v) >= 100:
        return f'{v:.2f}'
    if abs(v) >= 1:
        return f'{v:.3f}'
    return f'{v:.{digits}f}'


def _pct(value: Any, digits: int = 1) -> str:
    try:
        return f'{100.0 * float(value):.{digits}f}%'
    except (TypeError, ValueError):
        return 'n/a'


def _plot_title(plot_id: str) -> str:
    titles = {
        'shap_summary': 'SHAP summary (beeswarm)',
        'shap_bar': 'SHAP bar plot',
        'shap_waterfall': 'SHAP waterfall',
        'shap_force': 'SHAP force plot',
        'shap_heatmap': 'SHAP heatmap',
        'shap_pdp': 'SHAP dependence scatter plot',
        'shap_violin': 'SHAP violin plot',
        'shap_decision': 'SHAP decision plot',
        'shap_decision_global': 'SHAP decision plot (global)',
        'kernel_shap_summary': 'Kernel SHAP summary',
        'kernel_shap_bar': 'Kernel SHAP bar plot',
        'kernel_shap_waterfall': 'Kernel SHAP waterfall',
        'kernel_shap_force': 'Kernel SHAP force plot',
        'kernel_shap_heatmap': 'Kernel SHAP heatmap',
        'kernel_shap_pdp': 'Kernel SHAP dependence scatter plot',
        'lime_local': 'LIME local explanation',
        'lime_importance': 'LIME feature importance',
        'lime_table': 'LIME explanation table',
        'perm_plot': 'Permutation importance',
        'pdp_single': 'Partial dependence (single feature)',
        'pdp_two': 'Partial dependence (two features)',
        'pdp_grid': 'Partial dependence grid',
        'pdp_survival_1y': 'PDP of S(t) at 1 year',
        'pdp_survival_3y': 'PDP of S(t) at 3 years',
        'ice_plot': 'ICE plot',
        'ice_survival_1y': 'ICE of S(t) at 1 year',
        'ice_survival_3y': 'ICE of S(t) at 3 years',
        'survshap_native_lines': 'SurvSHAP(t) time-dependent lines',
        'survshap_summary_1y': 'SurvSHAP(t) summary (1y)',
        'survshap_summary_3y': 'SurvSHAP(t) summary (3y)',
        'survshap_horizon_heatmap': 'SurvSHAP(t) mean |SHAP| by horizon',
        'survshap_horizon_lines': 'SurvSHAP(t) time-dependent lines (cohort)',
        'survshap_waterfall_1y': 'SurvSHAP(t) waterfall (1y)',
        'survshap_local_bar_1y': 'SurvSHAP(t) local bar (1y)',
        'survival_lime_native_bar': 'SurvivalLIME native Cox coefficients',
        'survival_lime_native_table': 'SurvivalLIME native coefficient table',
        'survival_lime_local_1y': 'SurvivalLIME local S(t) at 1y',
        'survival_lime_local_3y': 'SurvivalLIME local S(t) at 3y',
        'survival_lime_table_1y': 'SurvivalLIME explanation table (1y)',
        'cox_hr_forest': 'Cox hazard-ratio forest',
        'cox_coef_bar': 'Cox coefficient bar (β)',
        'cox_coef_table': 'Cox coefficient table',
        'aft_af_forest': 'AFT acceleration-factor forest',
        'aft_coef_bar': 'AFT coefficient bar (β)',
        'aft_coef_table': 'AFT coefficient table',
    }
    if plot_id in titles:
        return titles[plot_id]
    try:
        from survival_interpretability import horizon_label_days, parse_horizon_plot_id
        base, days = parse_horizon_plot_id(plot_id)
        if base is not None and days is not None:
            label = horizon_label_days(days)
            dynamic = {
                'survshap_summary': f'SurvSHAP(t) summary ({label})',
                'survshap_global_bar': f'SurvSHAP(t) global importance ({label})',
                'survshap_waterfall': f'SurvSHAP(t) waterfall ({label})',
                'survshap_local_bar': f'SurvSHAP(t) local bar ({label})',
                'survival_lime_local': f'SurvivalLIME local S(t) at {label}',
                'survival_lime_table': f'SurvivalLIME explanation table ({label})',
                'pdp_survival': f'PDP of S(t) at {label}',
                'ice_survival': f'ICE of S(t) at {label}',
            }
            if base in dynamic:
                return dynamic[base]
    except Exception:
        pass
    return plot_id.replace('_', ' ').replace('@', ' @ ')


def _family(plot_id: str, method: str = '') -> str:
    pid = (plot_id or '').lower()
    if pid.startswith('kernel_shap_'):
        return 'kernel_shap'
    if pid.startswith('shap_'):
        return 'shap'
    if pid.startswith('lime_'):
        return 'lime'
    if pid.startswith('perm'):
        return 'permutation'
    if pid.startswith('pdp'):
        return 'pdp'
    if pid.startswith('ice'):
        return 'ice'
    if pid.startswith('survshap_'):
        return 'survshap'
    if pid.startswith('survival_lime_'):
        return 'survival_lime'
    if pid.startswith('cox_'):
        return 'cox'
    if pid.startswith('aft_'):
        return 'aft'

    m = (method or '').strip().lower()
    if 'survshap' in m:
        return 'survshap'
    if 'survivallime' in m or 'survival lime' in m:
        return 'survival_lime'
    if 'kernel' in m and 'shap' in m:
        return 'kernel_shap'
    if m == 'shap' or m.startswith('shap'):
        return 'shap'
    if m == 'lime':
        return 'lime'
    if 'permutation' in m:
        return 'permutation'
    if 'partial dependence' in m or m == 'pdp':
        return 'pdp'
    if m == 'ice':
        return 'ice'
    if 'cox' in m:
        return 'cox'
    if 'aft' in m:
        return 'aft'
    return 'generic'


def _rankings(context: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not context:
        return []
    rows = context.get('feature_rankings') or []
    return rows if isinstance(rows, list) else []


def _evidence_block(context: Optional[Dict[str, Any]], *, max_rows: int = 8) -> List[str]:
    """Numeric evidence shared across plot families when rankings exist."""
    if not context:
        return []
    lines: List[str] = []
    split = context.get('explain_split') or context.get('split')
    n = context.get('n_samples')
    n_feat = context.get('n_features')
    meta: List[str] = []
    if split:
        meta.append(f'explained split = {split}')
    if n is not None:
        meta.append(f'n = {n} samples')
    if n_feat is not None:
        meta.append(f'{n_feat} features')
    if meta:
        lines.append('Evidence from this run:')
        lines.append('• ' + '; '.join(meta) + '.')

    rankings = _rankings(context)[:max_rows]
    if rankings:
        if not lines:
            lines.append('Evidence from this run:')
        lines.append('• Global ranking by mean |attribution| (higher = larger average impact):')
        for i, row in enumerate(rankings, start=1):
            name = row.get('name', f'feature_{i}')
            mean_abs = row.get('mean_abs')
            mean_signed = row.get('mean_signed')
            share = row.get('share')
            parts = [f'{i}. {name}']
            if mean_abs is not None:
                parts.append(f'mean |φ| = {_fmt(mean_abs)}')
            if share is not None:
                parts.append(f'share ≈ {_pct(share)} of Σ mean|φ|')
            if mean_signed is not None:
                direction = '↑' if float(mean_signed) > 0 else ('↓' if float(mean_signed) < 0 else '≈0')
                parts.append(f'mean φ = {_fmt(mean_signed)} ({direction})')
            lines.append('  – ' + '; '.join(parts))

        top1 = context.get('top1_share')
        top3 = context.get('top3_share')
        if top1 is not None or top3 is not None:
            conc = []
            if top1 is not None:
                conc.append(f'top-1 captures {_pct(top1)}')
            if top3 is not None:
                conc.append(f'top-3 capture {_pct(top3)}')
            lines.append('• Concentration: ' + '; '.join(conc) + '.')
            if top1 is not None and float(top1) >= 0.35:
                lines.append(
                    '  – Strong concentration: a small set of features dominates; '
                    'the leader is high because its average |attribution| dwarfs the rest.'
                )
            elif top3 is not None and float(top3) < 0.45:
                lines.append(
                    '  – Diffuse importance: many features share similar mean |φ|; '
                    'no single driver clearly outranks the field.'
                )

    directions = context.get('direction_notes') or []
    if isinstance(directions, list) and directions:
        lines.append('• Feature-value ↔ attribution direction (summary/dependence cue):')
        for note in directions[:5]:
            lines.append(f'  – {note}')

    local = context.get('local_contributions') or []
    if isinstance(local, list) and local:
        inst = context.get('instance_label') or context.get('instance_index')
        label = f' ({inst})' if inst is not None else ''
        lines.append(f'• Local contributions for this instance{label}:')
        for i, row in enumerate(local[:8], start=1):
            name = row.get('name', f'feature_{i}')
            val = row.get('value')
            feat_val = row.get('feature_value')
            piece = f'{i}. {name}: φ = {_fmt(val)}' if val is not None else f'{i}. {name}'
            if feat_val is not None:
                piece += f' (x = {_fmt(feat_val)})'
            lines.append(f'  – {piece}')
        base = context.get('base_value')
        pred = context.get('local_prediction')
        if base is not None:
            lines.append(f'• Base / expected value E[f(x)] ≈ {_fmt(base)}.')
        if pred is not None:
            lines.append(f'• Model output for this instance ≈ {_fmt(pred)}.')

    lime_w = context.get('lime_weights') or []
    if isinstance(lime_w, list) and lime_w:
        lines.append('• LIME local weights (signed; larger |weight| = stronger local push):')
        for i, row in enumerate(lime_w[:8], start=1):
            name = row.get('name', f'rule_{i}')
            w = row.get('weight')
            lines.append(f'  – {i}. {name}: weight = {_fmt(w)}')

    pdp_f = context.get('pdp_feature')
    pdp_f2 = context.get('pdp_feature2')
    if pdp_f:
        extra = f' × {pdp_f2}' if pdp_f2 else ''
        lines.append(f'• Dependence feature(s) in this view: {pdp_f}{extra}.')
    color = context.get('shap_dependence_color')
    if color:
        mode = str(color).strip().lower()
        if mode in ('none', 'off'):
            lines.append('• Dependence colour overlay is off.')
        elif mode == 'auto':
            lines.append('• Dependence colour overlay: Auto (strongest interaction).')
        else:
            lines.append(f'• Dependence colour overlay: {color}.')

    if len(lines) <= 1:
        return []
    return lines


def _why_feature_ranks_high(context: Optional[Dict[str, Any]], outcome: str) -> List[str]:
    rankings = _rankings(context)
    if not rankings:
        return [
            'Why some features sit above others:',
            '• Rank is driven by mean |attribution| across explained samples — '
            'features that consistently move the model output land higher.',
            '• A large number is not “better quality”; it only means larger average '
            f'influence on {outcome} in this session.',
            '• Tied / near-tied bars usually mean correlated features or weak unique signal.',
        ]
    top = rankings[0]
    name = top.get('name', 'Top feature')
    mean_abs = top.get('mean_abs')
    share = top.get('share')
    mean_signed = top.get('mean_signed')
    lines = [
        'Why the leading feature ranks higher:',
        f'• {name} leads because its mean |φ| '
        f'({_fmt(mean_abs) if mean_abs is not None else "n/a"}) is the largest among features '
        'in this explanation set.',
    ]
    if share is not None:
        lines.append(
            f'• It accounts for about {_pct(share)} of the sum of mean |φ| values — '
            'that is the quantitative reason it appears above the others.'
        )
    if len(rankings) >= 2 and rankings[1].get('mean_abs') is not None and mean_abs is not None:
        second = rankings[1]
        try:
            ratio = float(mean_abs) / max(float(second['mean_abs']), 1e-12)
            lines.append(
                f'• Versus #{2} ({second.get("name")}): ≈ {ratio:.2f}× larger mean |φ|, '
                'so the visual gap is expected, not arbitrary.'
            )
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    if mean_signed is not None:
        if float(mean_signed) > 0:
            lines.append(
                f'• Average signed φ is positive ({_fmt(mean_signed)}): across samples, '
                f'{name} more often pushes {outcome} upward than downward.'
            )
        elif float(mean_signed) < 0:
            lines.append(
                f'• Average signed φ is negative ({_fmt(mean_signed)}): across samples, '
                f'{name} more often pushes {outcome} downward than upward.'
            )
        else:
            lines.append(
                '• Average signed φ ≈ 0 while |φ| is large: strong but two-sided effects '
                '(high values may push one way, low values the other).'
            )
    top3 = context.get('top3_share') if context else None
    if top3 is not None and float(top3) >= 0.55:
        names = ', '.join(str(r.get('name')) for r in rankings[:3])
        lines.append(
            f'• The top three ({names}) jointly explain {_pct(top3)} of Σ mean|φ| — '
            'focus interpretation there before reading the long tail.'
        )
    return lines


def _shap_like_reading(
    plot_id: str,
    gui_mode: str,
    context: Optional[Dict[str, Any]],
    *,
    kernel: bool = False,
) -> List[str]:
    outcome = _mode_outcome_phrase(gui_mode)
    kind = 'Kernel SHAP' if kernel else 'SHAP'
    algo = (context or {}).get('shap_algorithm_label')
    if (not kernel) and algo:
        kind = algo
    base = plot_id.replace('kernel_', '')
    if base == 'shap_decision_global':
        base = 'shap_decision'
    title = _plot_title(plot_id)
    lines: List[str] = [f'What this plot is ({title}):']
    if (not kernel) and algo:
        lines.append(
            f'This session used {algo}, selected by shap.Explainer with algorithm=auto.'
        )

    if base == 'shap_bar':
        lines.extend([
            f'Global importance chart: each bar is the mean absolute {kind} value '
            f'(mean |φ_j|) for feature j over the explained samples. Longer bars mean '
            f'those inputs move {outcome} more on average — magnitude only, not direction.',
            '',
            'How to read the shape in detail:',
            '• Vertical order is a ranking by mean |φ|; the top bar is the dominant driver in this run.',
            '• Compare relative lengths, not absolute aesthetics: a bar twice as long is ≈ twice the average impact.',
            '• A steep drop after 2–3 features = sparse importance; a flat staircase = diffuse importance.',
            '• Colour (if present) is usually cosmetic here — length is the signal.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Useful when the top features are clinically/domain-plausible and the ranking is not flat.',
            '• Caution when the top feature is an ID, leak, or processing artefact — large |φ| can mean leakage.',
            '• Reminder: two correlated features can both look important; do not treat ranks as unique causes.',
        ])
    elif base == 'shap_summary':
        lines.extend([
            f'Beeswarm of per-sample {kind} values. Each point is one sample’s φ_j for a feature; '
            'colour encodes the raw feature value (typically low→high). Features are ordered by '
            'overall importance (same ranking idea as the bar plot).',
            '',
            'How to read the shape in detail:',
            f'• X-axis = {kind} value: right increases {outcome}, left decreases it (model output units).',
            '• Vertical stack: many points near 0 → weak effect for most samples; long left/right tails → '
            'occasional large pushes.',
            '• Colour separation: if high feature values (e.g. red) sit mostly on one side, the effect '
            'direction is consistent; mixed colours on both sides → non-monotone or interaction-heavy effect.',
            '• Wide horizontal cloud for a feature → heterogeneous impact across patients/samples.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))
        dirs = (context or {}).get('direction_notes') or []
        if dirs:
            lines.append('')
            lines.append('Reading colour vs position for top features:')
            for note in dirs[:5]:
                lines.append(f'• {note}')
        else:
            lines.extend([
                '',
                'Reading colour vs position (when numbers are available they appear above):',
                '• Ask for each top feature: do high values systematically sit to the right or left?',
                '• If colour and side disagree with domain knowledge, check scaling, encoding, or leakage.',
            ])
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Best single global view: magnitude (order) + direction (colour/side) + heterogeneity (spread).',
            '• Weak when clouds hug 0 with mixed colours — feature rarely matters.',
            '• Strong when a few features show clear one-sided colour bands and large |φ| tails.',
        ])
    elif base == 'shap_waterfall':
        lines.extend([
            f'Local additive explanation: start at the base value E[f(X)], then add each feature’s '
            f'{kind} contribution until the final f(x) for one instance.',
            '',
            'How to read the shape in detail:',
            '• Bar length = |φ_j| for this instance; colour/sign shows increase vs decrease.',
            '• Order usually largest |contribution| first — that is why one feature “jumps” more than others here.',
            '• The final marker is the model output for this case; intermediate steps are the path, not separate models.',
            '',
        ])
        if (context or {}).get('local_contributions'):
            lines.append('Instance-specific drivers (from this run):')
            for row in (context or {}).get('local_contributions', [])[:6]:
                name = row.get('name')
                val = row.get('value')
                if val is None:
                    continue
                side = 'raises' if float(val) > 0 else 'lowers'
                lines.append(
                    f'• {name} {side} the output by {_fmt(abs(float(val)))} '
                    f'(φ = {_fmt(val)}).'
                )
            base_v = (context or {}).get('base_value')
            pred = (context or {}).get('local_prediction')
            if base_v is not None and pred is not None:
                lines.append(
                    f'• Net move: {_fmt(base_v)} → {_fmt(pred)} '
                    f'(Δ = {_fmt(float(pred) - float(base_v))}).'
                )
        else:
            lines.append(
                '• Without cached local attributions, read the longest bars as the features that '
                'most explain why this prediction differs from the base value.'
            )
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Excellent for case review; not a global ranking — another instance can invert the story.',
            '• If one feature dominates the waterfall alone, check whether that is clinically expected.',
        ])
    elif base == 'shap_force':
        lines.extend([
            f'Same local additive story as waterfall, drawn as opposing “forces” from the base value '
            f'toward the final {kind}-explained output.',
            '',
            'How to read the shape in detail:',
            '• Segments pointing right vs left are opposing contributions; length ∝ |φ_j|.',
            '• Crowding means many small forces — waterfall may be easier to audit.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome)[:2])
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Good compact local narrative; pair with waterfall when labels overlap.',
        ])
    elif base == 'shap_heatmap':
        lines.extend([
            f'Matrix of {kind} values (instances × features). Rows reveal which patients share '
            'similar attribution patterns; columns show which features fire repeatedly.',
            '',
            'How to read the shape in detail:',
            '• Vertical stripes = a feature that is important for many samples.',
            '• Horizontal bands = subgroups of instances with similar explanation profiles.',
            '• Mostly near-zero colour = low signal features.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Useful to spot heterogeneity and outliers before trusting a single global bar chart.',
        ])
    elif base == 'shap_pdp':
        feat = (context or {}).get('pdp_feature') or (context or {}).get('max_shap_feature') or 'the selected feature'
        color_mode = str((context or {}).get('shap_dependence_color') or 'auto').strip().lower()
        if color_mode in ('none', 'off', 'false'):
            colour_line = (
                '• Colour = none; points are uncoloured (the interaction overlay is turned off).'
            )
        elif color_mode in ('auto', ''):
            colour_line = (
                '• Colour = an automatically chosen interacting feature (strongest estimated interaction '
                f'with {feat}). A colour bar on the right names that feature.'
            )
        else:
            color_feat = (context or {}).get('shap_dependence_color')
            colour_line = (
                f'• Colour = values of {color_feat} (the feature chosen for the overlay). '
                'A colour bar on the right names that feature.'
            )
        shape_lines = [
            f'• Slope / trend: rising φ as {feat} increases means higher {feat} pushes {outcome} up '
            '(in SHAP units, for these samples).',
            '• Flat cloud: weak dependence for this feature despite possible non-zero mean |φ| elsewhere.',
        ]
        if color_mode not in ('none', 'off', 'false'):
            shape_lines.append(
                f'• Colour banding or fan-out: the effect of {feat} depends on the coloured feature (interaction).',
            )
        shape_lines.append(
            '• Sparse edges: distrust wild curves at extreme feature values (few samples).',
        )
        lines.extend([
            f'Dependence contribution scatter for {feat}: each point is one explained sample. '
            f'This is not a partial-dependence curve — the vertical axis is the {kind} attribution φ, '
            f'not the model’s predicted {outcome}.',
            '',
            'Axes:',
            f'• X-axis = the value of {feat} for that sample (the feature itself).',
            f'• Y-axis = {kind} value for {feat} (φ): how much this feature pushed {outcome} '
            'for that sample. Above 0 increases it; below 0 decreases it.',
            colour_line,
            '',
            'How to read the shape in detail:',
        ])
        lines.extend(shape_lines)
        lines.extend([
            '',
            'Why this feature was chosen / ranks as it does:',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome)[1:])
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Strong when the trend is smooth, monotone or clearly U-shaped, and aligns with domain knowledge.',
            '• Weak when scatter is pure noise — importance may be driven by a few outliers.',
        ])
    elif base == 'shap_violin':
        lines.extend([
            f'Distributional view of {kind} values per feature (density), complementary to the beeswarm.',
            '',
            'How to read the shape in detail:',
            '• Wide violin = high variance of φ across samples.',
            '• Mass near 0 with thin tails = mostly irrelevant with rare large effects.',
            '• Asymmetric shapes hint at one-sided effects.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Good for spotting heavy tails that a mean-|φ| bar chart can hide.',
        ])
    elif base == 'shap_decision':
        lines.extend([
            f'Decision paths: cumulative {kind} contributions from the base value toward each sample’s prediction.',
            '',
            'How to read the shape in detail:',
            '• Paths that diverge early are driven by high-|φ| features at the start of the order.',
            '• Bundled paths = similar explanations; outliers branching away deserve case review.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Useful to see whether the model’s reasoning is shared or fragmented across the cohort.',
        ])
    else:
        lines.extend([
            f'{kind} interpretability view for {outcome}.',
            '',
            'How to read the shape:',
            '• Identify what axes/colours encode, then which features dominate magnitude and direction.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))

    return lines


def _lime_reading(plot_id: str, gui_mode: str, context: Optional[Dict[str, Any]]) -> List[str]:
    outcome = _mode_outcome_phrase(gui_mode)
    lines = [f'What this plot is ({_plot_title(plot_id)}):']
    if plot_id == 'lime_local':
        lines.extend([
            f'LIME fits a sparse local linear surrogate around one instance to approximate how features '
            f'support or oppose {outcome} in a neighbourhood of that case.',
            '',
            'How to read the shape in detail:',
            '• Bar length / weight magnitude = strength of the local rule; sign = support vs opposition.',
            '• Only valid near this instance — changing the case can reorder features completely.',
            '• Discretized rules (e.g. “age > 60”) describe local conditions, not global dose–response.',
        ])
        weights = (context or {}).get('lime_weights') or []
        if weights:
            lines.append('')
            lines.append('Why these features appear (this instance):')
            for row in weights[:5]:
                name = row.get('name')
                w = row.get('weight')
                if w is None:
                    continue
                role = 'supports' if float(w) > 0 else 'opposes'
                lines.append(
                    f'• {name} {role} the local prediction with weight {_fmt(w)} '
                    f'(|w| ranks its local importance).'
                )
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Useful for case-level communication; unstable weights across nearby instances → fragile local fit.',
            '• Cross-check top LIME features against SHAP summary/bar on the same pipeline.',
        ])
    elif plot_id == 'lime_importance':
        lines.extend([
            'Aggregated LIME-style importance across explained instances (a global-ish summary built from local runs).',
            '',
            'How to read the shape in detail:',
            '• Longer bars = features that more often carry large |local weights|.',
            '• This is not identical to mean |SHAP|; agreement with SHAP strengthens trust.',
            '',
        ])
        lines.extend(_why_feature_ranks_high(context, outcome))
        lines.extend([
            '',
            'Is this pattern useful?',
            '• Strong when LIME and SHAP rankings agree on the same top features.',
            '• Weak when rankings flip — neighbourhood sampling or discretisation may be dominating.',
        ])
    else:
        lines.extend([
            'Tabular LIME coefficients / feature rules for the selected instance.',
            '',
            'How to read the shape in detail:',
            '• Signed weights are local support vs opposition for the explained prediction.',
            '• Rule text shows the local condition LIME used (bin / threshold), not the raw continuous slope.',
            '',
            'Is this pattern useful?',
            '• Best as an audit table alongside the local bar chart for the same instance.',
        ])
        weights = (context or {}).get('lime_weights') or []
        if weights:
            lines.append('')
            lines.append('Largest |weights| in this table:')
            for row in weights[:6]:
                lines.append(f'• {row.get("name")}: {_fmt(row.get("weight"))}')
    return lines


def _permutation_reading(gui_mode: str, context: Optional[Dict[str, Any]]) -> List[str]:
    outcome = _mode_outcome_phrase(gui_mode)
    lines = [
        f'What this plot is ({_plot_title("perm_plot")}):',
        f'Each feature is shuffled; the drop in predictive performance estimates how much the model '
        f'relies on that feature for {outcome}. Larger importance ⇒ larger performance drop when the '
        'feature is broken.',
        '',
        'How to read the shape in detail:',
        '• Ranking is by performance degradation, not by SHAP magnitude — a different notion of “importance”.',
        '• Near-zero bars: permuting the feature barely changes predictions/metrics.',
        '• Negative importance (if shown): permutation sometimes improves the metric by chance / noise.',
        '',
    ]
    lines.extend(_why_feature_ranks_high(context, outcome))
    lines.extend([
        '',
        'Is this pattern useful?',
        '• Strong agreement with SHAP rankings is reassuring.',
        '• Correlated features can share/steal importance — ranks are not unique causal effects.',
    ])
    return lines


def _pdp_ice_reading(plot_id: str, gui_mode: str, context: Optional[Dict[str, Any]]) -> List[str]:
    outcome = _mode_outcome_phrase(gui_mode)
    survival_st = 'survival' in plot_id or 'S(t)' in _plot_title(plot_id)
    target = 'S(t) at the chosen horizon' if survival_st else outcome
    feat = (context or {}).get('pdp_feature') or 'the selected feature'
    lines = [f'What this plot is ({_plot_title(plot_id)}):']
    if plot_id.startswith('ice'):
        lines.extend([
            f'ICE shows one curve per sample: how {target} changes as {feat} is varied, '
            'holding other features fixed for that sample.',
            '',
            'How to read the shape in detail:',
            '• Thin same-colour curves = one sample each (ICE).',
            '• Dashed line = average effect across samples (PDP overlay).',
            '• Parallel rising/falling curves = consistent effect direction across samples.',
            '• Crossing / fanning = heterogeneous effects (subgroups or interactions).',
            '• Flat curves = little sensitivity to this feature for those samples.',
            '• Bundle tightness: tight bundle = homogeneous response; wide fan = caution when quoting an “average effect”.',
        ])
    else:
        lines.extend([
            f'PDP averages model output while sweeping {feat}'
            + (f' (and {(context or {}).get("pdp_feature2")})' if (context or {}).get('pdp_feature2') else '')
            + f' — the average effect on {target}.',
            '',
            'How to read the shape in detail:',
            '• Slope shows how predictions change as the feature increases.',
            '• Flat PDP = weak average effect (ICE may still show heterogeneity).',
            '• Non-monotone wiggles at sparse edges often reflect extrapolation — distrust extremes.',
        ])
        if 'two' in plot_id or plot_id == 'pdp_two':
            lines.append('• Two-feature PDP: look for interaction (non-additive colour/surface patterns).')
    lines.extend([
        '',
        'Is this pattern useful?',
        '• Clear monotone PDP/ICE aligned with domain knowledge = actionable.',
        '• Wild oscillations where few samples exist = unreliable shape.',
    ])
    return lines


def _survshap_reading(plot_id: str, context: Optional[Dict[str, Any]]) -> List[str]:
    outcome = _mode_outcome_phrase('survival')
    lines = [f'What this plot is ({_plot_title(plot_id)}):']
    if 'native' in plot_id:
        lines.append(
            'Local SurvSHAP(t) view for one patient. Prefer values from the Compute cache '
            '(cohort SurvSHAP(t) run); otherwise a single-patient SurvSHAP(t) fit is used.'
        )
    else:
        lines.append(
            'SurvSHAP(t) attributions from Compute (native survshap package) on the explained '
            'cohort or sample — time-dependent Shapley values reported for event probability '
            '1−S(t) (positive = higher event risk), not a separate Kernel-SHAP-on-horizons path.'
        )
    lines.extend([
        '',
        'How to read the shape in detail:',
    ])
    if 'waterfall' in plot_id or 'summary' in plot_id or plot_id.endswith('_bar') or 'native_bar' in plot_id:
        lines.append(
            '• Same literacy as SHAP bar/summary/waterfall, but the output is survival event risk '
            '/ 1−S(t), not a class label.'
        )
    if 'dependence' in plot_id:
        lines.append(
            '• Dependence uses integrated (aggregated) SurvSHAP(t); each point is one explained patient.'
        )
    if 'lines' in plot_id:
        lines.extend([
            '• Lines over time: features whose |SHAP(t)| stays large are persistently important.',
            '• Effects that appear only at late times may be unstable if few subjects remain at risk.',
        ])
    if 'heatmap' in plot_id:
        lines.append('• Heat across horizons: which features matter early vs late follow-up.')
    lines.append('')
    lines.extend(_why_feature_ranks_high(context, outcome))
    lines.extend([
        '',
        'Is this pattern useful?',
        '• Dot count = number of patients explained (Sample vs All in Explainer Configuration).',
        '• RSF / Extra Survival Trees can take long; use Sample and rely on the '
        'Interpretability/SurvSHAP cache instead of recomputing.',
        '• Always keep clinical time horizons in mind — early vs late importance can differ.',
    ])
    return lines


def _survival_lime_reading(plot_id: str, context: Optional[Dict[str, Any]]) -> List[str]:
    lines = [f'What this plot is ({_plot_title(plot_id)}):']
    if 'native' in plot_id:
        lines.extend([
            'Native SurvivalLIME / Cox-surrogate coefficients for local survival explanation.',
            '',
            'How to read the shape in detail:',
            '• Coefficient sign/magnitude describe local hazard / risk direction under the surrogate.',
            '• Compare largest |coefficients| as the local drivers for the selected case/horizon.',
        ])
    else:
        lines.extend([
            'LIME-style local explanation of S(t) (or related survival output) at one evaluation horizon.',
            '',
            'How to read the shape in detail:',
            '• Same local-weight literacy as classification LIME, but the target is survival probability / risk at t.',
            '• Horizon matters: explanations at different days can legitimately disagree.',
        ])
    weights = (context or {}).get('lime_weights') or []
    if weights:
        lines.append('')
        lines.append('Largest local weights in this view:')
        for row in weights[:6]:
            lines.append(f'• {row.get("name")}: {_fmt(row.get("weight"))}')
    lines.extend([
        '',
        'Is this pattern useful?',
        '• Useful for case review at a clinically chosen horizon; cross-check with SurvSHAP when possible.',
    ])
    return lines


def _cox_aft_reading(plot_id: str, context: Optional[Dict[str, Any]]) -> List[str]:
    lines = [f'What this plot is ({_plot_title(plot_id)}):']
    if plot_id.startswith('cox_'):
        lines.extend([
            'Intrinsic Cox PH coefficients: hazard ratios (HR) or log-hazard β. '
            'HR > 1 → higher hazard (worse survival association); HR < 1 → protective association.',
            '',
            'How to read the shape in detail:',
            '• Forest: CI crossing 1 → not clearly different from null at that confidence level.',
            '• Bar of β: sign shows direction on the log-hazard scale; larger |β| ⇒ stronger association under the model.',
            '• Features appear “higher” when |β| or |log HR| is larger — that is the model’s own importance scale.',
        ])
    else:
        lines.extend([
            'Intrinsic AFT coefficients / acceleration factors (AF). '
            'AF > 1 → longer expected time-to-event; AF < 1 → shorter time.',
            '',
            'How to read the shape in detail:',
            '• Forest of AF: distance from 1 shows strength; CI covering 1 is inconclusive.',
            '• β bar: sign on the log-time scale used by the AFT fitter.',
        ])
    lines.append('')
    lines.extend(_why_feature_ranks_high(context, _mode_outcome_phrase('survival')))
    lines.extend([
        '',
        'Is this pattern useful?',
        '• Direct, model-native interpretability — excellent when the Cox/AFT form is trusted.',
        '• Still association under model assumptions, not proof of causation.',
    ])
    return lines


def _next_checks(plot_id: str, method: str, context: Optional[Dict[str, Any]] = None) -> List[str]:
    """Plot-specific follow-up checks, not one shared LIME line for every plot."""
    pid = (plot_id or '').lower()
    fam = _family(pid, method)
    top = None
    rankings = _rankings(context)
    if rankings:
        top = rankings[0].get('name')
    pdp_f = (context or {}).get('pdp_feature') or (context or {}).get('max_shap_feature') or top

    by_plot: Dict[str, List[str]] = {
        'shap_summary': [
            'Open Bar Plot to quantify mean |φ| gaps between the top features you see here.',
            f'Open Dependence Scatter Plot for {pdp_f or "the top feature"} to test whether the colour–side pattern is monotone.',
            'If two features look equally spread, check them jointly for correlation / shared signal.',
        ],
        'shap_bar': [
            'Open Summary (beeswarm) to see direction and heterogeneity, not only ranking.',
            f'Open Dependence Scatter Plot for {pdp_f or "the top-ranked feature"} to inspect the dose–response of φ vs x.',
            'Compare with Permutation Importance on the same pipeline — agreement strengthens trust.',
        ],
        'shap_waterfall': [
            'Open Force Plot for the same instance if you want the compact opposing-forces layout.',
            'Change instance and re-check whether the same features dominate (local vs global).',
            'Open Summary to see whether this case’s drivers are globally important or case-specific.',
        ],
        'shap_force': [
            'Open Waterfall for a clearer cumulative path on the same instance.',
            'Open Summary/Bar to place this local story in the global ranking.',
        ],
        'shap_heatmap': [
            'Pick an outlier row and open Waterfall for that instance.',
            'Open Bar/Summary to confirm which columns (features) drive the vertical stripes.',
        ],
        'shap_pdp': [
            'Open Summary to confirm colour–side separation for this feature matches the dependence trend.',
            'Open ICE (if available) to see whether the average dependence hides subgroups.',
            'Repeat dependence for the #2 ranked feature and compare curve clarity.',
        ],
        'kernel_shap_pdp': [
            'Open Kernel SHAP Summary to confirm colour–side separation matches this φ vs x trend.',
            'Repeat dependence for the #2 ranked feature and compare curve clarity.',
        ],
        'shap_violin': [
            'Open Summary for point-level colour encoding; use Violin for tail/variance checks.',
            'Open Bar to connect distribution width with mean |φ| ranking.',
        ],
        'shap_decision': [
            'Open Waterfall for one branching outlier path.',
            'Open Summary to relate early path splits to globally important features.',
        ],
        'kernel_shap_summary': [
            'Open Kernel SHAP Bar to quantify mean |φ| gaps.',
            'If runtime was approximated, sanity-check top features against Tree/exact SHAP when available.',
        ],
        'kernel_shap_bar': [
            'Open Kernel SHAP Summary for direction/colour.',
            'Cross-check ranking with Tree SHAP Bar if the same model supports it.',
        ],
        'kernel_shap_waterfall': [
            'Open Kernel SHAP Force for the same instance.',
            'Compare another instance — Kernel estimates can be noisier locally.',
        ],
        'kernel_shap_force': [
            'Open Kernel SHAP Waterfall for a cleaner cumulative view.',
            'Open Kernel SHAP Summary for the global picture.',
        ],
        'kernel_shap_heatmap': [
            'Inspect outlier rows with Kernel SHAP Waterfall.',
            'Confirm dominant columns via Kernel SHAP Bar.',
        ],
        'lime_local': [
            'Open LIME Explanation Table for the exact local rules/weights.',
            'Open SHAP Summary/Bar on the same pipeline — agreement on top features increases confidence.',
            'Re-run for a neighbouring instance; large rank flips suggest an unstable local surrogate.',
        ],
        'lime_importance': [
            'Open LIME Local Explanation for a representative case behind the aggregate ranks.',
            'Compare aggregate LIME ranks with SHAP Bar on the same pipeline.',
        ],
        'lime_table': [
            'Open LIME Local Explanation for the visual signed-weight view of the same instance.',
            'Cross-check key rules against SHAP Waterfall for that instance if SHAP is available.',
        ],
        'perm_plot': [
            'Compare this ranking with SHAP Bar — shared top features are more trustworthy.',
            'If correlated features flip ranks, consider grouped permutation or dependence plots.',
            'Inspect PDP/ICE for the top permuted feature to see the functional form of the effect.',
        ],
        'pdp_single': [
            f'Open ICE for {pdp_f or "the same feature"} to detect heterogeneity hidden by the average curve.',
            'Open SHAP Dependence / Summary for the same feature to corroborate direction.',
            'Try Two-Feature PDP if you suspect an interaction.',
        ],
        'pdp_two': [
            'Compare with two Single-Feature PDPs to see whether the surface is additive or interactive.',
            'Open ICE for each axis feature to check subgroup structure.',
        ],
        'pdp_grid': [
            'Zoom into the clearest panel with Single-Feature PDP / ICE.',
            'Prioritise features that also rank high in SHAP Bar.',
        ],
        'pdp_survival_1y': [
            'Compare with PDP at another horizon — horizon-specific shapes are expected in survival.',
            'Open SurvSHAP summary at the same horizon for attribution corroboration.',
        ],
        'pdp_survival_3y': [
            'Compare with PDP at another horizon for time-varying effects.',
            'Open SurvSHAP summary at the same horizon if available.',
        ],
        'ice_plot': [
            f'Compare ICE fan-out with the dashed average (PDP overlay) for {pdp_f or "the same feature"}.',
            'If curves cross heavily, avoid quoting a single average effect.',
        ],
        'ice_survival_1y': [
            'Compare with ICE at another horizon and with PDP at the same horizon.',
            'Check SurvSHAP lines for time-persistent drivers.',
        ],
        'ice_survival_3y': [
            'Compare with ICE at an earlier horizon; late-time fans may be unstable with heavy censoring.',
            'Corroborate with SurvSHAP horizon views.',
        ],
        'survshap_native_lines': [
            'Note which features stay large across time vs spike late (possible sparse risk-set artefacts).',
            'Compare with cohort Summary at a clinical horizon when Compute has finished.',
        ],
        'survshap_summary_1y': [
            'Open SurvSHAP Summary at another horizon and compare top features.',
            'Open Waterfall at the same horizon for a case-level path on 1−S(t).',
        ],
        'survshap_summary_3y': [
            'Compare with another horizon summary — rank changes imply time-varying importance.',
            'Open horizon heatmap for a multi-time overview.',
        ],
        'survshap_global_bar_1y': [
            'Collapses Beeswarm into mean(|SHAP|) per feature — open Beeswarm for signed direction.',
            'Compare with another horizon to see whether the ranking is time-stable.',
        ],
        'survshap_horizon_heatmap': [
            'Drill into per-horizon summary plots for features that light up only at one time.',
            'Open SurvSHAP(t) local lines for smoother time resolution on one patient.',
        ],
        'survshap_horizon_lines': [
            'Cross-check late-time spikes against the size of the risk set.',
            'Open horizon heatmap for a compact multi-feature view.',
        ],
        'survshap_waterfall_1y': [
            'Change instance and re-check stability of the top local drivers.',
            'Open Summary at the same horizon to see whether those drivers are globally important.',
        ],
        'survshap_local_bar_1y': [
            'Same data as Waterfall, without the running-total path — open Waterfall '
            'for the cumulative view.',
            'Change instance and re-check stability of the top local drivers.',
        ],
        'survival_lime_local_1y': [
            'Compare with SurvivalLIME at another horizon for the same instance.',
            'Cross-check with SurvSHAP Summary at the same horizon on the same pipeline.',
        ],
        'survival_lime_local_3y': [
            'Compare with another horizon local explanation for horizon sensitivity.',
            'Open the explanation table at the same horizon if you need the numeric rules.',
        ],
        'survival_lime_table_1y': [
            'Open Local S(t) at the same horizon for the visual weight plot.',
            'Cross-check top rules with SurvSHAP waterfall/summary at the same horizon.',
        ],
        'survival_lime_native_bar': [
            'Open the native coefficient table for CIs / exact values.',
            'Compare direction with Cox Coefficients if the fitted model is Cox PH.',
        ],
        'survival_lime_native_table': [
            'Open native coefficient bars for a visual ranking.',
            'Sanity-check signs against clinical expectation and Cox HR forest if available.',
        ],
        'cox_hr_forest': [
            'Open Coefficient Bar (β) for the log-hazard scale view.',
            'Features whose CI crosses 1 should not be over-interpreted as decisive.',
            'Cross-check top |log HR| covariates with SurvSHAP if available.',
        ],
        'cox_coef_bar': [
            'Open Hazard Ratio Forest for confidence intervals on the HR scale.',
            'Check the coefficient table for exact β and SE/CI.',
        ],
        'cox_coef_table': [
            'Open HR Forest to visualise uncertainty.',
            'Compare magnitude order with SurvSHAP / permutation rankings.',
        ],
        'aft_af_forest': [
            'Open AFT Coefficient Bar for the β / log-time view.',
            'Interpret AF > 1 as longer expected time; confirm CI excludes 1 before strong claims.',
        ],
        'aft_coef_bar': [
            'Open Acceleration Factor Forest for CI-aware interpretation.',
            'Check the coefficient table for exact values.',
        ],
        'aft_coef_table': [
            'Open AF Forest for uncertainty visualisation.',
            'Cross-check with SurvSHAP when the same AFT model is explained post-hoc.',
        ],
    }

    lookup_id = pid
    if lookup_id == 'shap_decision_global':
        lookup_id = 'shap_decision'
    if lookup_id not in by_plot:
        try:
            from survival_interpretability import parse_horizon_plot_id
            base, _days = parse_horizon_plot_id(pid)
            alias = {
                'survshap_summary': 'survshap_summary_1y',
                'survshap_global_bar': 'survshap_global_bar_1y',
                'survshap_waterfall': 'survshap_waterfall_1y',
                'survshap_local_bar': 'survshap_local_bar_1y',
                'survival_lime_local': 'survival_lime_local_1y',
                'survival_lime_table': 'survival_lime_table_1y',
                'pdp_survival': 'pdp_survival_1y',
                'ice_survival': 'ice_survival_1y',
            }.get(base or '')
            if alias:
                lookup_id = alias
        except Exception:
            pass

    bullets = by_plot.get(lookup_id)
    if not bullets:
        # Family-level fallback still unique per family (not a single shared LIME line).
        fallback = {
            'shap': [
                'Open Summary and Bar together — ranking vs direction should tell a consistent story.',
                'Use Waterfall on a high-stakes instance after you trust the global ranking.',
            ],
            'kernel_shap': [
                'Prefer Summary + Bar as the Kernel SHAP overview pair.',
                'If available, confirm top features with exact/Tree SHAP.',
            ],
            'lime': [
                'Use Local Explanation + Table for the same instance before aggregating.',
                'Cross-check with SHAP only as a second opinion, not a replacement for this LIME view.',
            ],
            'permutation': [
                'Compare with SHAP Bar, then inspect PDP/ICE for the top feature.',
            ],
            'pdp': [
                'Pair PDP with ICE for the same feature before drawing dose–response conclusions.',
            ],
            'ice': [
                'Pair ICE with PDP; if curves fan out, report heterogeneity explicitly.',
            ],
            'survshap': [
                'Compare early vs late horizons; use Sample vs All and background size to control runtime.',
                'Reuse Interpretability/SurvSHAP cache after long RSF runs instead of recomputing.',
            ],
            'survival_lime': [
                'Compare different day horizons and corroborate with SurvSHAP when possible.',
            ],
            'cox': [
                'Use HR Forest + β bar together; then cross-check with SurvSHAP if available.',
            ],
            'aft': [
                'Use AF Forest + β bar together; check clinical direction of acceleration factors.',
            ],
            'generic': [
                f'Try a complementary {method or "interpretability"} view (global vs local) for the same pipeline.',
            ],
        }
        bullets = fallback.get(fam, fallback['generic'])

    lines = ['Suggested next views:']
    for b in bullets[:4]:
        lines.append(f'• {b}')
    return lines


def _bottom_line(plot_id: str, gui_mode: str, context: Optional[Dict[str, Any]]) -> List[str]:
    fam = _family(plot_id)
    base = plot_id.replace('kernel_', '')
    if base == 'shap_decision_global':
        base = 'shap_decision'
    rankings = _rankings(context)
    top_name = rankings[0].get('name') if rankings else None
    lines = ['Bottom line:']
    if fam in ('shap', 'kernel_shap'):
        if base == 'shap_bar':
            if top_name:
                lines.append(
                    f'• Treat {top_name} as the primary global driver by mean |φ| in this run; '
                    'confirm direction and heterogeneity on the Summary plot before acting on it.'
                )
            else:
                lines.append(
                    '• Use this as the global “which features matter most on average” chart; '
                    'use Summary/Dependence for how they matter.'
                )
        elif base == 'shap_summary':
            if top_name:
                lines.append(
                    f'• {top_name} leads the beeswarm because its average |φ| is largest; '
                    'judge usefulness by clear colour–side separation, not by rank alone.'
                )
            else:
                lines.append(
                    '• Best single overview of magnitude + direction; if colour sides disagree with '
                    'domain sense, investigate encoding/leakage.'
                )
        elif base in ('shap_waterfall', 'shap_force'):
            lines.append(
                '• This explains one prediction. Promote features to “globally important” only if '
                'Summary/Bar agree.'
            )
        elif base == 'shap_pdp':
            feat = (context or {}).get('pdp_feature') or top_name or 'the selected feature'
            lines.append(
                f'• Use the dependence shape for {feat} to decide whether the effect is actionable '
                'and monotone; distrust sparse edges.'
            )
        else:
            lines.append(
                '• Combine global (Summary/Bar) and local (Waterfall) views before drawing conclusions.'
            )
    elif fam == 'lime':
        lines.append(
            '• LIME is local (or aggregated-local). Require stability across instances and agreement '
            'with SHAP before strong claims.'
        )
    elif fam == 'permutation':
        lines.append(
            '• Performance-drop importance answers “what the metric needs”; SHAP answers '
            '“what moves the prediction”. Use both.'
        )
    elif fam in ('pdp', 'ice'):
        lines.append(
            '• Report average (PDP) and heterogeneity (ICE) together; a pretty average curve can hide subgroups.'
        )
    elif fam == 'survshap':
        lines.append(
            '• Survival attributions are horizon-sensitive — state the time point with every claim.'
        )
    elif fam in ('cox', 'aft'):
        lines.append(
            '• Model-native coefficients are powerful but assumption-bound; corroborate with '
            'post-hoc SurvSHAP/SHAP when possible.'
        )
    else:
        lines.append(
            f'• Prefer patterns that are stable across related views for {_mode_outcome_phrase(gui_mode)}.'
        )
    return lines


def analyze_interpretability_plot(
    method: str,
    plot_id: str,
    gui_mode: str = 'classification',
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Return the multi-section analysis text for an Interpretability popup plot.

    Parameters
    ----------
    method:
        UI method name (e.g. ``SHAP``).
    plot_id:
        Internal plot key (e.g. ``shap_bar``).
    gui_mode:
        ``classification``, ``regression`` or ``survival``.
    context:
        Optional facts from ``extract_interpretability_analysis_context``.
    """
    method = _norm(method) or 'SHAP'
    plot_id = _norm(plot_id).lower()
    gui_mode = _norm(gui_mode).lower() or 'classification'
    title = _plot_title(plot_id)
    fam = _family(plot_id, method)

    header = [
        '=== Interpretability Analyze ===',
        f'Method: {method}',
        f'Plot: {title}',
        f'Task: {gui_mode}',
    ]
    algo = (context or {}).get('shap_algorithm_label') or (context or {}).get('shap_algorithm')
    if fam == 'shap' and algo:
        header.append(f'Algorithm: {algo} (shap.Explainer algorithm=auto)')
    elif fam == 'kernel_shap':
        header.append('Algorithm: Kernel SHAP (shap.KernelExplainer)')
    elif fam == 'survshap' and (context or {}).get('survshap_method_text'):
        header.append(str(context['survshap_method_text']))

    if fam == 'shap':
        body = _shap_like_reading(plot_id, gui_mode, context, kernel=False)
    elif fam == 'kernel_shap':
        body = _shap_like_reading(plot_id, gui_mode, context, kernel=True)
    elif fam == 'lime':
        body = _lime_reading(plot_id, gui_mode, context)
    elif fam == 'permutation':
        body = _permutation_reading(gui_mode, context)
    elif fam in ('pdp', 'ice'):
        body = _pdp_ice_reading(plot_id, gui_mode, context)
    elif fam == 'survshap':
        body = _survshap_reading(plot_id, context)
    elif fam == 'survival_lime':
        body = _survival_lime_reading(plot_id, context)
    elif fam in ('cox', 'aft'):
        body = _cox_aft_reading(plot_id, context)
    else:
        body = [
            f'What this plot is ({title}):',
            f'Interpretability view for {method} on {_mode_outcome_phrase(gui_mode)}.',
            '',
            'How to read the shape:',
            '• Identify what the axes/colours encode, then ask which features dominate and why.',
            '',
            'Is this pattern useful?',
            '• Prefer patterns that are stable across related plot types (e.g. SHAP bar + summary).',
        ]
        body.extend([''] + _why_feature_ranks_high(context, _mode_outcome_phrase(gui_mode)))

    sections: List[str] = [
        '\n'.join(header),
        '\n'.join(body),
    ]
    evidence = _evidence_block(context)
    if evidence:
        sections.append('\n'.join(evidence))
    sections.append('\n'.join(_next_checks(plot_id, method, context)))
    sections.append('\n'.join(_bottom_line(plot_id, gui_mode, context)))
    return '\n\n'.join(sections)


def _coerce_shap_2d(values: Any) -> Optional[Any]:
    """Return (n_samples, n_features) float array, or None."""
    try:
        import numpy as np

        arr = np.asarray(getattr(values, 'values', values), dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3:
            # Common layouts: (n, features, classes) or (n, classes, features).
            # Average over the class axis; pick the axis that is not clearly "features"
            # when feature count is known elsewhere (heuristic: smaller middle dim = classes).
            if arr.shape[1] <= arr.shape[2]:
                arr = np.mean(arr, axis=1)  # (n, classes, features) -> (n, features)
            else:
                arr = np.mean(arr, axis=2)  # (n, features, classes) -> (n, features)
        if arr.ndim != 2 or arr.size == 0:
            return None
        return arr
    except Exception:
        return None


def _feature_names_from_interpret(interpret_obj: Any, n_features: int) -> List[str]:
    names: Optional[Sequence[str]] = None
    for src in (
        getattr(interpret_obj, 'X_test', None),
        getattr(interpret_obj, 'X_train', None),
    ):
        cols = getattr(src, 'columns', None) if src is not None else None
        if cols is not None and len(cols) == n_features:
            return [str(c) for c in list(cols)]
    shap_values = getattr(interpret_obj, 'shap_values', None)
    fn = getattr(shap_values, 'feature_names', None) if shap_values is not None else None
    if fn is not None and len(fn) == n_features:
        return [str(c) for c in list(fn)]
    return [f'feature_{i}' for i in range(n_features)]


def _direction_notes_from_shap(
    shap_2d: Any,
    X: Any,
    feature_names: Sequence[str],
    order: Sequence[int],
    *,
    max_notes: int = 5,
) -> List[str]:
    notes: List[str] = []
    try:
        import numpy as np

        if X is None:
            return notes
        X_arr = np.asarray(getattr(X, 'values', X), dtype=float)
        if X_arr.ndim != 2 or X_arr.shape != shap_2d.shape:
            return notes
        for idx in list(order)[:max_notes]:
            xcol = X_arr[:, idx]
            scol = np.asarray(shap_2d[:, idx], dtype=float)
            if np.std(xcol) < 1e-12 or np.std(scol) < 1e-12:
                notes.append(
                    f'{feature_names[idx]}: little variation in x or φ — direction is inconclusive.'
                )
                continue
            corr = float(np.corrcoef(xcol, scol)[0, 1])
            mean_abs = float(np.mean(np.abs(scol)))
            if not np.isfinite(corr):
                continue
            if corr >= 0.25:
                notes.append(
                    f'{feature_names[idx]}: higher feature values tend to increase φ '
                    f'(corr(x, φ) ≈ {corr:.2f}; mean|φ| ≈ {_fmt(mean_abs)}). '
                    'On a summary plot, high-value colours should sit mostly to the right.'
                )
            elif corr <= -0.25:
                notes.append(
                    f'{feature_names[idx]}: higher feature values tend to decrease φ '
                    f'(corr(x, φ) ≈ {corr:.2f}; mean|φ| ≈ {_fmt(mean_abs)}). '
                    'On a summary plot, high-value colours should sit mostly to the left.'
                )
            else:
                notes.append(
                    f'{feature_names[idx]}: weak x–φ correlation (≈ {corr:.2f}) despite mean|φ| ≈ {_fmt(mean_abs)} — '
                    'expect mixed colours on both sides (non-monotone or interaction-driven).'
                )
    except Exception:
        return notes
    return notes


def extract_interpretability_analysis_context(
    interpret_obj: Any,
    *,
    plot_id: str = '',
    method: str = '',
    explain_split: str = '',
    max_top: int = 8,
    pdp_feature: str = '',
    pdp_feature2: str = '',
    shap_dependence_color: str = '',
    instance_index: Optional[int] = None,
) -> Dict[str, Any]:
    """Best-effort numeric/context extraction for Analyze (never raises)."""
    ctx: Dict[str, Any] = {}
    try:
        if explain_split:
            ctx['explain_split'] = str(explain_split)
        if pdp_feature:
            ctx['pdp_feature'] = str(pdp_feature)
        if pdp_feature2:
            ctx['pdp_feature2'] = str(pdp_feature2)
        if shap_dependence_color:
            ctx['shap_dependence_color'] = str(shap_dependence_color)
        if interpret_obj is None:
            return ctx

        max_feat = getattr(interpret_obj, 'max_shap_feature', None)
        if max_feat is not None:
            ctx['max_shap_feature'] = str(max_feat)
        algo_label = getattr(interpret_obj, 'shap_algorithm_label', None)
        if algo_label:
            ctx['shap_algorithm_label'] = str(algo_label)
        algo_key = getattr(interpret_obj, 'shap_algorithm', None)
        if algo_key:
            ctx['shap_algorithm'] = str(algo_key)
        survshap_text = getattr(interpret_obj, 'survshap_method_text', None)
        if survshap_text:
            ctx['survshap_method_text'] = str(survshap_text)

        # Explained split's rows (shap_X_by_split also covers Kernel SHAP subsampling).
        split_arg = explain_split or None
        X = None
        if hasattr(interpret_obj, '_X_for_explain_split'):
            try:
                X = interpret_obj._X_for_explain_split(split_arg)
            except Exception:
                X = None
        if X is None:
            X = getattr(interpret_obj, 'X_test', None)
        if X is None:
            X = getattr(interpret_obj, 'X_train', None)
        if X is not None:
            try:
                ctx['n_samples'] = int(getattr(X, 'shape', [0])[0])
                ctx['n_features'] = int(getattr(X, 'shape', [0, 0])[1])
            except Exception:
                pass

        # --- SHAP rankings / directions / local contributions ---
        shap_values = None
        if hasattr(interpret_obj, 'get_shap_values_for_split'):
            try:
                shap_values = interpret_obj.get_shap_values_for_split(split_arg)
            except Exception:
                shap_values = None
        # No fallback to another split's values; old sessions are handled by
        # get_shap_values_for_split.
        if shap_values is None and not hasattr(interpret_obj, 'get_shap_values_for_split'):
            shap_values = getattr(interpret_obj, 'shap_values', None)
        if shap_values is not None:
            try:
                import numpy as np

                arr = _coerce_shap_2d(shap_values)
                if arr is not None:
                    n_features = int(arr.shape[1])
                    feature_names = _feature_names_from_interpret(interpret_obj, n_features)
                    ctx['n_samples'] = int(arr.shape[0])
                    # Feature values only when rows/columns match the SHAP matrix.
                    x_shape = getattr(X, 'shape', None)
                    if x_shape is None or tuple(x_shape[:2]) != tuple(arr.shape[:2]):
                        X = None
                    mean_abs = np.abs(arr).mean(axis=0)
                    mean_signed = arr.mean(axis=0)
                    total = float(np.sum(mean_abs)) + 1e-12
                    order = list(np.argsort(mean_abs)[::-1])
                    rankings = []
                    for i in order[:max_top]:
                        rankings.append({
                            'name': str(feature_names[i]),
                            'index': int(i),
                            'mean_abs': float(mean_abs[i]),
                            'mean_signed': float(mean_signed[i]),
                            'share': float(mean_abs[i] / total),
                        })
                    ctx['feature_rankings'] = rankings
                    ctx['top_features'] = [r['name'] for r in rankings[:5]]
                    ctx['top1_share'] = float(mean_abs[order[0]] / total) if order else None
                    top3_idx = order[: min(3, len(order))]
                    ctx['top3_share'] = float(np.sum(mean_abs[top3_idx]) / total) if top3_idx else None
                    ctx['direction_notes'] = _direction_notes_from_shap(
                        arr, X, feature_names, order, max_notes=5,
                    )

                    # Local instance contributions
                    inst = instance_index
                    if inst is None:
                        inst = getattr(interpret_obj, 'instance_index', None)
                    if inst is None:
                        inst = 0
                    try:
                        inst = int(inst)
                    except (TypeError, ValueError):
                        inst = 0
                    if 0 <= inst < arr.shape[0]:
                        ctx['instance_index'] = inst
                        row = arr[inst]
                        local_order = list(np.argsort(np.abs(row))[::-1][:max_top])
                        local_rows = []
                        for i in local_order:
                            item = {
                                'name': str(feature_names[i]),
                                'value': float(row[i]),
                            }
                            try:
                                if X is not None:
                                    item['feature_value'] = float(
                                        np.asarray(getattr(X, 'values', X), dtype=float)[inst, i]
                                    )
                            except Exception:
                                pass
                            local_rows.append(item)
                        ctx['local_contributions'] = local_rows
                        ctx['local_prediction'] = float(np.sum(row))
                        base_values = getattr(shap_values, 'base_values', None)
                        if base_values is not None:
                            bv = np.asarray(base_values, dtype=float).reshape(-1)
                            if bv.size == 1:
                                ctx['base_value'] = float(bv[0])
                                ctx['local_prediction'] = float(bv[0] + np.sum(row))
                            elif bv.size > inst:
                                ctx['base_value'] = float(bv[inst])
                                ctx['local_prediction'] = float(bv[inst] + np.sum(row))
            except Exception:
                pass

        # --- LIME weights ---
        lime_exp = getattr(interpret_obj, 'lime_explanation', None)
        if lime_exp is not None:
            try:
                as_list = lime_exp.as_list()
                weights = []
                for name, weight in list(as_list)[:max_top]:
                    weights.append({'name': str(name), 'weight': float(weight)})
                if weights:
                    ctx['lime_weights'] = weights
                    if 'top_features' not in ctx:
                        ctx['top_features'] = [w['name'] for w in weights[:5]]
                    if 'feature_rankings' not in ctx:
                        abs_sum = sum(abs(w['weight']) for w in weights) + 1e-12
                        ctx['feature_rankings'] = [
                            {
                                'name': w['name'],
                                'mean_abs': abs(w['weight']),
                                'mean_signed': w['weight'],
                                'share': abs(w['weight']) / abs_sum,
                            }
                            for w in weights
                        ]
            except Exception:
                pass

        # Instance fallback from interpret attributes
        if 'instance_index' not in ctx:
            inst = instance_index
            if inst is None:
                inst = getattr(interpret_obj, 'instance_index', None)
            if inst is None:
                inst = getattr(interpret_obj, 'lime_instance_index', None)
            if inst is not None:
                ctx['instance_index'] = inst

        # Permutation importances if cached on the object
        perm = getattr(interpret_obj, 'permutation_importances', None)
        perm_names = getattr(interpret_obj, 'permutation_feature_names', None)
        if perm is not None:
            try:
                import numpy as np

                arr = np.asarray(perm, dtype=float).ravel()
                names = list(perm_names) if perm_names is not None else [
                    f'feature_{i}' for i in range(len(arr))
                ]
                order = list(np.argsort(np.abs(arr))[::-1][:max_top])
                total = float(np.sum(np.abs(arr))) + 1e-12
                ctx['feature_rankings'] = [
                    {
                        'name': str(names[i]),
                        'mean_abs': float(abs(arr[i])),
                        'mean_signed': float(arr[i]),
                        'share': float(abs(arr[i]) / total),
                    }
                    for i in order
                ]
                ctx['top_features'] = [str(names[i]) for i in order[:5]]
                ctx['top1_share'] = float(abs(arr[order[0]]) / total) if order else None
                top3 = order[: min(3, len(order))]
                ctx['top3_share'] = float(np.sum(np.abs(arr[top3])) / total) if top3 else None
            except Exception:
                pass
    except Exception:
        return ctx
    return ctx
