# -*- coding: utf-8 -*-
"""
Feature selection and dimensionality reduction step for the search pipelines.

FeatureSelector(method, n_features, task_type, **kwargs) wraps SelectKBest, RFE,
SelectFromModel, PCA, ICA, LDA, KernelPCA,
Lasso, SFS/SBS, TreeFS, Variance Threshold, Boruta and the clustering-only
CorrelationThresholdSelector, FeatureAgglomeration and LaplacianScoreSelector.
``None`` keeps all columns; n_features is an int or 'max'; names are normalized
(Cox-LASSO becomes Lasso). Multiclass Lasso uses L1 logistic regression so the
result does not depend on label order.

Survival scores with event and duration: Select K Best (univariate Cox
C-index), RFE (Cox |coef|), Lasso (Coxnet, event-stratified CV for alpha),
SFS/SBS (CoxPH C-index, fewer folds on small cohorts); Boruta scores against the
event indicator only. The survival DR step offers PCA, ICA and Kernel PCA. Fit notes go to a
thread-safe buffer (drain_feature_selection_notes) for search progress and
Final_Results. FEATURE_SELECTION_PARAM_GRIDS and merge_feature_selection_params
feed the GUI.
"""
from sklearn.feature_selection import (
    SelectKBest, RFE, SelectPercentile, SelectFromModel, 
    f_classif, f_regression, chi2, mutual_info_classif, mutual_info_regression, VarianceThreshold,
    SequentialFeatureSelector, SelectorMixin
)
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import FeatureAgglomeration
from sklearn.decomposition import PCA, FastICA, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neighbors import kneighbors_graph
from sklearn.svm import LinearSVC
from sklearn.svm import LinearSVR
from sklearn.linear_model import LassoCV, LogisticRegression, LogisticRegressionCV, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.utils.validation import check_array, check_is_fitted
# from boruta import BorutaPy
import pandas as pd
import numpy as np
import threading
from typing import List, Optional, Tuple
try:
    from sksurv.linear_model import CoxPHSurvivalAnalysis
except Exception:  # pragma: no cover - optional dependency in some envs
    CoxPHSurvivalAnalysis = None

from shared.app.random_seed import SEED

# Survival FS notes collected during a selector fit and shown in the search
# progress and in Final_Results ``FS notes``. Only survival uses them.
_fs_notes_lock = threading.Lock()
_fs_notes_buffer: List[str] = []




def mutual_info_classif_seeded(X, y):
    """mutual_info_classif with the run seed (its noise jitter is otherwise random)."""
    return mutual_info_classif(X, y, random_state=SEED)


def mutual_info_regression_seeded(X, y):
    """mutual_info_regression with the run seed."""
    return mutual_info_regression(X, y, random_state=SEED)

class ScaledGammaKernelPCA(KernelPCA):
    """KernelPCA whose gamma=None means 1 / (n_features * X.var()), sklearn's
    gamma='scale' for SVC. The KernelPCA default 1 / n_features assumes unit-scale
    features: on raw coordinates in the hundreds the RBF kernel collapses to the
    identity and the fit fails. Identical to the default on standardized data."""

    def fit(self, X, y=None):
        if self.gamma is not None or self.kernel not in ('rbf', 'poly', 'sigmoid', 'laplacian', 'chi2'):
            return super().fit(X, y)
        X_arr = np.asarray(X, dtype=float)
        variance = float(X_arr.var())
        self.gamma = 1.0 / (X_arr.shape[1] * variance) if variance > 0 else None
        try:
            return super().fit(X, y)
        finally:
            self.gamma = None


def clear_feature_selection_notes() -> None:
    with _fs_notes_lock:
        _fs_notes_buffer.clear()


def record_feature_selection_note(note: str, *, also_print: bool = True) -> None:
    """Append a one-line FS note and optionally print it (Survival Select K Best / Lasso)."""
    text = str(note or '').strip()
    if not text:
        return
    with _fs_notes_lock:
        if text not in _fs_notes_buffer:
            _fs_notes_buffer.append(text)
    if also_print:
        print(text)


def drain_feature_selection_notes() -> List[str]:
    """Return and clear buffered FS notes (order preserved)."""
    with _fs_notes_lock:
        notes = list(_fs_notes_buffer)
        _fs_notes_buffer.clear()
    return notes


def format_feature_selection_notes(notes: Optional[List[str]]) -> str:
    if not notes:
        return ''
    cleaned = []
    seen = set()
    for raw in notes:
        text = str(raw or '').strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    return ' | '.join(cleaned)


def _emit_feature_selection_note(message: str) -> None:
    """Print + buffer a ``[FeatureSelector]`` survival note."""
    record_feature_selection_note(str(message), also_print=True)


def _cox_lasso_alpha_cv_splits(
    X_arr,
    event,
    cv,
    *,
    random_state: int = 42,
    label: str = 'Lasso (survival)',
    purpose: str = 'alpha selection',
) -> Tuple[list, str, int]:
    """
    CV splits for Cox-LASSO alpha selection or survival SFS/SBS (``label`` /
    ``purpose`` name the method in notes). Uses event-stratified folds, reducing
    ``n_splits`` (min 2) with a warning if events are scarce, else falls back to
    shuffled ``KFold`` with a warning.

    Returns (splits, mode, n_splits_used); mode is ``event_stratified``,
    ``kfold_fallback`` or ``custom``.
    """
    if not isinstance(cv, int):
        splits = list(cv)
        if not splits:
            raise ValueError("Provided CV splits are empty.")
        return splits, 'custom', len(splits)

    requested = max(2, int(cv))
    n_samples = int(np.asarray(X_arr).shape[0])
    if n_samples < 2:
        raise ValueError("Cox-LASSO CV needs at least 2 samples.")
    requested = min(requested, n_samples)
    event_int = np.asarray(event, dtype=int).ravel()
    if event_int.size != n_samples:
        event_int = event_int[:n_samples]

    # Reuse the survival_validation helpers when available (same rules as the search CV).
    can_stratify = None
    EventStratifiedCV = None
    try:
        from survival_validation import (  # type: ignore
            EventStratifiedCV as _EventStratifiedCV,
            can_stratify_on_events as _can_stratify_on_events,
        )
        can_stratify = _can_stratify_on_events
        EventStratifiedCV = _EventStratifiedCV
    except Exception:
        try:
            import os
            import sys
            surv_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'survival_analysis')
            if surv_dir not in sys.path:
                sys.path.insert(0, surv_dir)
            from survival_validation import (  # type: ignore
                EventStratifiedCV as _EventStratifiedCV,
                can_stratify_on_events as _can_stratify_on_events,
            )
            can_stratify = _can_stratify_on_events
            EventStratifiedCV = _EventStratifiedCV
        except Exception:
            can_stratify = None
            EventStratifiedCV = None

    if can_stratify is not None and EventStratifiedCV is not None:
        n_splits = requested
        while n_splits >= 2:
            if can_stratify(event_int, n_splits=n_splits):
                base = StratifiedKFold(
                    n_splits=n_splits, shuffle=True, random_state=random_state,
                )
                splitter = EventStratifiedCV(event_int, base)
                splits = list(splitter.split(X_arr))
                if n_splits < requested:
                    _emit_feature_selection_note(
                        f"[FeatureSelector] {label}: event-stratified CV "
                        f"reduced from {requested} to {n_splits} folds "
                        f"(too few events/censors for the requested fold count)."
                    )
                else:
                    _emit_feature_selection_note(
                        f"[FeatureSelector] {label}: event-stratified "
                        f"{n_splits}-fold CV for {purpose}."
                    )
                return splits, 'event_stratified', n_splits
            n_splits -= 1

    n_splits = max(2, min(requested, n_samples))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    _emit_feature_selection_note(
        f"[FeatureSelector] {label}: falling back to shuffled {n_splits}-fold "
        f"KFold for {purpose} (event stratification unavailable)."
    )
    return list(splitter.split(X_arr)), 'kfold_fallback', n_splits


def _uses_continuous_target_for_feature_scoring(pipeline_task_type: str) -> bool:
    """
    Whether sklearn filter scoring expects one continuous outcome column.

    True only for regression (``f_regression``, mutual_info_regression).
    Survival is not continuous here: the survival methods score with event and
    duration (Cox, C-index, Coxnet), not with F-tests on duration.
    """
    return pipeline_task_type == 'regression'


def _sklearn_feature_scoring_task_type(pipeline_task_type: str) -> str:
    """
    Task label for sklearn filter utilities (``f_classif`` vs ``f_regression``).

    Returns the pipeline task unchanged. Survival is not mapped to
    ``regression``, since that would suggest scoring on duration only; the
    survival selectors use their own Cox, C-index and Coxnet scoring.
    """
    return pipeline_task_type


def _infer_task_type_from_labels(y_array) -> str:
    """Infer classification vs regression from target values when task_type is not set."""
    y_array = np.ravel(np.asarray(y_array))
    if y_array.size == 0:
        return 'classification'

    if np.issubdtype(y_array.dtype, np.number):
        finite_mask = np.isfinite(y_array.astype(float))
        if not np.any(finite_mask):
            return 'classification'
        unique_values = np.unique(y_array[finite_mask])
    else:
        unique_values = np.unique(y_array)

    n_unique = len(unique_values)
    if n_unique <= 20:
        return 'classification'

    if np.issubdtype(y_array.dtype, np.integer):
        return 'regression'

    if np.issubdtype(y_array.dtype, np.floating):
        rounded = np.round(unique_values)
        if np.allclose(unique_values, rounded, rtol=0, atol=1e-8):
            return 'classification'
        return 'regression'

    return 'classification'


def extract_feature_selection_target(y, pipeline_task_type: str = 'classification'):
    """
    1-d target for classification (class labels) or regression FS.

    Survival methods get ``(event, duration)`` labels in ``FeatureSelector.fit``
    instead; if called with ``pipeline_task_type='survival'`` this returns
    duration as a last resort, which is not how survival features are scored.
    """
    if y is None:
        return None
    if pipeline_task_type == 'survival':
        if isinstance(y, pd.DataFrame):
            if 'duration' in y.columns:
                return y['duration']
            if y.shape[1] >= 1:
                return y.iloc[:, 0]
        arr = np.asarray(y)
        if arr.ndim == 2 and arr.shape[1] >= 1:
            return arr[:, 0]
        raise ValueError(
            'Survival feature selection expects y as DataFrame with a duration column '
            '(legacy fallback path only; allowed survival methods use event + duration).'
        )
    if isinstance(y, pd.DataFrame):
        if y.shape[1] == 1:
            return y.iloc[:, 0]
        raise ValueError(
            f'y should be 1d for feature selection with pipeline_task_type={pipeline_task_type!r}, '
            f'got shape {y.shape}.'
        )
    return y


BORUTA_NO_FEATURE_MESSAGE = (
    'Boruta confirmed no feature as more relevant than its random (shadow) copies, so '
    'there is nothing to select and this pipeline is skipped. Re-run with Feature '
    'Selection "None" or another method.'
)


class BorutaNoFeatureError(ValueError):
    """Boruta confirmed no feature; the pipeline is skipped rather than given one at random."""


SELECTED_FEATURES_COLUMN = 'Selected Features'


def log_selected_features(feature_selection, selected, n_input: int, *, max_names: int = 20) -> None:
    """One log line per pipeline: how many and which features feature selection kept."""
    names = [str(n) for n in (selected or [])]
    shown = ', '.join(names[:max_names]) + (f', ... (+{len(names) - max_names})' if len(names) > max_names else '')
    print(f'[FS] {feature_selection}: {len(names)} of {int(n_input)} features selected: {shown}')


def reraise_boruta_failure(exc: Exception) -> None:
    """Re-raise scikit-learn's "All the N fits failed" error as the Boruta message
    when Boruta confirming no feature is what made every fit fail."""
    if 'Boruta confirmed no feature' in str(exc):
        raise BorutaNoFeatureError(BORUTA_NO_FEATURE_MESSAGE) from exc


def raise_if_boruta_failed_in_cv(cv_score, feature_selection) -> None:
    """Skip a Boruta pipeline whose best CV score is undefined.

    A fold where Boruta confirms no feature fails, and scikit-learn scores it NaN
    instead of stopping; the pipeline would then be reported with a NaN CV score.
    """
    if str(feature_selection or '').strip() != 'Boruta':
        return
    if cv_score is not None and np.isfinite(float(cv_score)):
        return
    raise BorutaNoFeatureError(
        BORUTA_NO_FEATURE_MESSAGE.replace(
            'Boruta confirmed no feature',
            'In at least one cross-validation fold, Boruta confirmed no feature',
        )
    )


class BorutaSelector:
    """Boruta (BorutaPy shadow features and binomial hit tests).

    ``support_`` holds confirmed features, ``support_weak_`` tentative ones. Stops
    early after ``n_iter_no_change`` iterations without status changes. If only
    tentative features remain, reruns ``extended_max_iter`` iterations without
    early stopping; if still none is confirmed, ``fit`` raises
    :class:`BorutaNoFeatureError` (pipeline skipped).
    """

    def __init__(self, estimator, n_estimators='auto', max_iter=100, n_iter_no_change=20,
                 verbose=0, random_state=SEED, extended_max_iter=200):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.n_iter_no_change = n_iter_no_change
        self.extended_max_iter = extended_max_iter
        self.verbose = verbose
        self.random_state = random_state
        self.support_ = None
        self.support_weak_ = None

    def fit(self, X, y):
        try:
            from boruta import BorutaPy
        except ImportError as exc:
            raise ImportError(
                "Boruta needs the 'boruta' package, which is not installed: "
                "pip install boruta==0.4.3 (or pip install -r requirements.txt)."
            ) from exc

        def _run(max_iter, early_stopping):
            selector = BorutaPy(
                clone(self.estimator),
                n_estimators=self.n_estimators,
                max_iter=max_iter,
                early_stopping=early_stopping,
                n_iter_no_change=self.n_iter_no_change,
                random_state=self.random_state,
                verbose=self.verbose,
            )
            return selector.fit(X, y)

        selector = _run(self.max_iter, True)
        n_tentative = int(np.sum(selector.support_weak_))
        if not np.any(selector.support_) and n_tentative and self.extended_max_iter:
            # Undecided features need more evidence; early stopping would end the run
            # while their hit counts are still accumulating.
            print(
                f'[FS] Boruta: no feature confirmed, {n_tentative} tentative; re-running with '
                f'{self.extended_max_iter} iterations and no early stopping.'
            )
            selector = _run(self.extended_max_iter, False)
        self.support_ = np.asarray(selector.support_, dtype=bool)
        self.support_weak_ = np.asarray(selector.support_weak_, dtype=bool)
        if not np.any(self.support_):
            raise BorutaNoFeatureError(BORUTA_NO_FEATURE_MESSAGE)
        return self

    def transform(self, X):
        if self.support_ is None:
            raise ValueError("Boruta has not been fitted yet.")
        return X[:, self.support_]


def _classification_lasso_estimator(problem_kind: str):
    """Estimator behind classification ``Lasso`` feature selection.

    Binary uses ``LassoCV`` (0/1 codes are order-invariant up to sign).
    Multiclass uses L1 ``LogisticRegressionCV`` so selection does not depend on
    integer label order (``LassoCV`` would treat the codes as a numeric y).
    """
    kind = str(problem_kind or '').strip().lower()
    if kind == 'multiclass':
        # Leave multi_class at sklearn default (multinomial); the explicit
        # kwarg is deprecated in 1.5+ and will be removed in 1.7.
        return LogisticRegressionCV(
            penalty='l1',
            solver='saga',
            max_iter=5000,
            cv=3,
            random_state=SEED,
            n_jobs=1,
        )
    return LassoCV()


class LassoSelectFromModel(SelectFromModel):
    """``SelectFromModel`` for Lasso / L1-logistic that refuses an empty support mask.

    Lasso can shrink every coefficient to zero on weak-signal data; without
    this check ``transform`` gives ``(n, 0)`` and the next estimator fails with
    an unclear shape error. Survival Cox-LASSO raises in
    ``_cox_lasso_support_from_abs_coefs``.
    """

    def fit(self, X, y=None, **fit_params):
        super().fit(X, y, **fit_params)
        support = np.asarray(self.get_support(), dtype=bool)
        if support.size == 0 or not bool(support.any()):
            raise ValueError(
                "Lasso: all coefficients are zero after fitting. "
                "No features survived L1 shrinkage — refusing to pass 0 features "
                "downstream. Try a weaker penalty, more signal, or another "
                "feature-selection method."
            )
        return self


def _cox_lasso_support_from_abs_coefs(coefs, n_keep: int):
    """
    Build a boolean support mask from absolute Coxnet coefficients.

    Survival Lasso only: never invents a ranking when all coefficients are zero.
    """
    coefs = np.abs(np.ravel(np.asarray(coefs, dtype=float)))
    n_features_total = int(coefs.size)
    n_keep = min(max(1, int(n_keep)), n_features_total)
    non_zero = np.where(coefs > 0)[0]
    if non_zero.size == 0:
        raise ValueError(
            "Lasso (survival / Cox-LASSO): all coefficients are zero after fitting. "
            "No features survived L1 shrinkage — refusing to invent a top-k ranking. "
            "Try a weaker penalty (lower alpha / higher alpha_min_ratio), more events, "
            "or another feature-selection method."
        )
    support = np.zeros(n_features_total, dtype=bool)
    order = non_zero[np.argsort(coefs[non_zero])[::-1]]
    n_kept = min(n_keep, int(non_zero.size))
    support[order[:n_kept]] = True
    return support, int(non_zero.size), n_kept


class SurvivalCoxLassoSelector:
    """
    Survival-aware LASSO feature selector using Coxnet (L1 path).
    Selects up to n_features based on absolute fitted coefficients.
    """

    def __init__(
        self,
        n_features=10,
        cv=5,
        alpha_min_ratio=0.01,
        max_iter=100000,
        duration_column=None,
        event_column=None,
    ):
        self.n_features = n_features
        self.cv = cv
        self.alpha_min_ratio = alpha_min_ratio
        self.max_iter = max_iter
        self.duration_column = duration_column
        self.event_column = event_column
        self.support_ = None
        self.chosen_alpha_ = None
        self.n_nonzero_coefs_ = None
        self.cv_mode_ = None
        self.cv_n_splits_ = None
        self.feature_names_in_ = None

    def fit(self, X, y):
        if CoxPHSurvivalAnalysis is None:
            raise ImportError(
                "scikit-survival is required for survival Lasso (Cox LASSO)."
            )
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.metrics import concordance_index_censored

        event, time = _survival_event_time_from_target(
            y,
            duration_column=self.duration_column,
            event_column=self.event_column,
        )
        y_struct = np.array(list(zip(event, time)), dtype=[('event', '?'), ('duration', '<f8')])
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        # One L1 penalty for all columns: z-score so selection does not depend on
        # feature units when the scaler does not standardise. Only the support is
        # used, so transform() is unchanged.
        X_arr = np.asarray(X_arr, dtype=float)
        col_sd = np.nanstd(X_arr, axis=0)
        X_arr = (X_arr - np.nanmean(X_arr, axis=0)) / np.where(col_sd > 0, col_sd, 1.0)

        n_features_total = X_arr.shape[1]
        n_keep = min(max(1, int(self.n_features)), n_features_total)

        # 1) Build the alpha path (the full-data path gives the alpha grid for CV)
        path_model = CoxnetSurvivalAnalysis(
            l1_ratio=1.0,
            alpha_min_ratio=self.alpha_min_ratio,
            fit_baseline_model=False,
            max_iter=self.max_iter,
        )
        try:
            path_model.fit(X_arr, y_struct)
        except (ArithmeticError, FloatingPointError, ValueError) as exc:
            raise ValueError(
                "Lasso (survival / Cox-LASSO): Coxnet failed to build an alpha path "
                f"({type(exc).__name__}: {exc}). Wide (p>n) data or unstable folds "
                "can trigger this; try fewer features, more events, or another method."
            ) from exc
        alphas = np.asarray(path_model.alphas_, dtype=float)
        if alphas.size == 0:
            raise ValueError("Coxnet failed to produce an alpha path.")

        # 2) Cross-validate alpha with Harrell's C-index (event-stratified when possible).
        # Fit the full alpha path once per fold, then score each alpha with
        # predict(..., alpha=a). Single-alpha fits raise ArithmeticError ("weights
        # are too large") on wide data; path fits are stable and much cheaper.
        splits, cv_mode, n_splits_used = _cox_lasso_alpha_cv_splits(
            X_arr, event, self.cv, random_state=SEED,
        )
        self.cv_mode_ = cv_mode
        self.cv_n_splits_ = n_splits_used

        n_alphas = int(alphas.size)
        score_sums = np.zeros(n_alphas, dtype=float)
        score_counts = np.zeros(n_alphas, dtype=int)

        for train_idx, valid_idx in splits:
            fold_model = CoxnetSurvivalAnalysis(
                l1_ratio=1.0,
                alphas=alphas,
                fit_baseline_model=False,
                max_iter=self.max_iter,
            )
            try:
                fold_model.fit(X_arr[train_idx], y_struct[train_idx])
            except (ArithmeticError, FloatingPointError, ValueError):
                continue
            for i, alpha in enumerate(alphas):
                try:
                    risk = fold_model.predict(X_arr[valid_idx], alpha=float(alpha))
                    score = float(
                        concordance_index_censored(
                            event[valid_idx], time[valid_idx], risk
                        )[0]
                    )
                except (ArithmeticError, FloatingPointError, ValueError):
                    continue
                if not np.isfinite(score):
                    continue
                score_sums[i] += score
                score_counts[i] += 1

        best_alpha = None
        best_score = -np.inf
        for i, alpha in enumerate(alphas):
            if score_counts[i] == 0:
                continue
            mean_score = float(score_sums[i] / score_counts[i])
            if mean_score > best_score:
                best_score = mean_score
                best_alpha = float(alpha)

        if best_alpha is None:
            raise ValueError(
                "Unable to choose alpha for Cox LASSO "
                "(all path fits/scores failed across CV folds)."
            )
        self.chosen_alpha_ = best_alpha

        # 3) Refit on the full data with the chosen alpha (path fit on ArithmeticError)
        def _fit_abs_coefs(alpha_value: float):
            try:
                model = CoxnetSurvivalAnalysis(
                    l1_ratio=1.0,
                    alphas=[float(alpha_value)],
                    fit_baseline_model=False,
                    max_iter=self.max_iter,
                )
                model.fit(X_arr, y_struct)
                return np.abs(np.ravel(model.coef_))
            except (ArithmeticError, FloatingPointError, ValueError):
                model = CoxnetSurvivalAnalysis(
                    l1_ratio=1.0,
                    alphas=alphas,
                    fit_baseline_model=False,
                    max_iter=self.max_iter,
                )
                model.fit(X_arr, y_struct)
                fitted = np.asarray(model.alphas_, dtype=float)
                coef = np.asarray(model.coef_, dtype=float)
                if coef.ndim == 1:
                    return np.abs(coef)
                j = int(np.argmin(np.abs(fitted - float(alpha_value))))
                return np.abs(coef[:, j])

        coefs = _fit_abs_coefs(best_alpha)
        non_zero = np.where(coefs > 0)[0]

        # Retry once with a milder alpha if the chosen one zeros every coefficient.
        if non_zero.size == 0:
            soft_alpha = float(np.min(alphas))
            if soft_alpha < best_alpha - 1e-12:
                _emit_feature_selection_note(
                    f"[FeatureSelector] Lasso (survival): all coefficients zero at "
                    f"α={best_alpha:.6g}; retrying milder α={soft_alpha:.6g}."
                )
                coefs = _fit_abs_coefs(soft_alpha)
                non_zero = np.where(coefs > 0)[0]
                if non_zero.size > 0:
                    self.chosen_alpha_ = soft_alpha

        try:
            support, n_nonzero, n_kept = _cox_lasso_support_from_abs_coefs(coefs, n_keep)
        except ValueError:
            raise ValueError(
                "Lasso (survival / Cox-LASSO): all coefficients are zero after fitting "
                f"(α={self.chosen_alpha_:.6g}, {n_features_total} feature(s)). "
                "No features survived L1 shrinkage — refusing to invent a top-k ranking. "
                "Try a weaker penalty, more events, or another feature-selection method."
            ) from None

        _emit_feature_selection_note(
            f"[FeatureSelector] Lasso (survival): α={self.chosen_alpha_:.6g}, "
            f"non-zero coefs={n_nonzero}/{n_features_total}, keeping {n_kept}."
        )
        self.n_nonzero_coefs_ = n_nonzero
        self.support_ = support
        self.feature_names_in_ = np.array(X.columns) if isinstance(X, pd.DataFrame) else None
        return self

    def transform(self, X):
        if self.support_ is None:
            raise ValueError("SurvivalCoxLassoSelector has not been fitted yet.")
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.get_support(indices=True)]
        X_arr = np.asarray(X)
        return X_arr[:, self.get_support(indices=True)]

    def get_support(self, indices=False):
        if self.support_ is None:
            raise ValueError("SurvivalCoxLassoSelector has not been fitted yet.")
        if indices:
            return np.where(self.support_)[0]
        return self.support_

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


METHODS_REQUIRING_FEATURE_COUNT = frozenset({
    'Select K Best',
    'Recursive Feature Elimination',
    'Select from Model',
    'Mutual Information',
    'Lasso',
    'Sequential Forward Selection',
    'Sequential Backward Selection',
    'Tree Based Feature Selection',
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
    'Linear Discriminant Analysis',
})

FEATURE_SELECTION_METHOD_NONE = 'None'


def is_identity_feature_selection(method) -> bool:
    """True when the user chose Feature Selection = None (keep all columns)."""
    text = str(method or '').strip().lower()
    return text in (
        'none',
        'keep all',
        'keep all features',
        'no feature selection',
        'passthrough',
    )


SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS = frozenset({
    FEATURE_SELECTION_METHOD_NONE,        # keep all features after impute/scale
    # The other methods use event and duration (not duration alone).
    'Select K Best',                      # univariate CoxPH C-index
    'Recursive Feature Elimination',      # CoxPH |coef_| ranking
    'Lasso',                              # Coxnet L1 (Cox-LASSO), key stays "Lasso"
    'Sequential Forward Selection',       # CoxPH + survival C-index
    'Sequential Backward Selection',      # CoxPH + survival C-index
    # Boruta scores against the event indicator only (RandomForestClassifier on
    # event vs censored), not with Cox or C-index scoring, as a quick
    # model-agnostic relevance screen.
    'Boruta',
})

# Survival dimensionality reduction step (unsupervised; y unused).
SURVIVAL_DIM_REDUCTION_METHODS = (
    FEATURE_SELECTION_METHOD_NONE,
    'Principal Component Analysis',
    'Independent Component Analysis',
    'Kernel Principal Component Analysis',
)
SURVIVAL_ALLOWED_SELECTOR_METHODS = (
    SURVIVAL_ALLOWED_FEATURE_SELECTION_METHODS | frozenset(SURVIVAL_DIM_REDUCTION_METHODS)
)

# Survival display names in the UI (pipeline keys unchanged).
SURVIVAL_FEATURE_SELECTION_DISPLAY_NAMES = {
    'Lasso': 'Cox-LASSO',
}

# SFS/SBS with CoxPH run many nested CV fits; use fewer folds and warn on small cohorts.
SURVIVAL_SEQUENTIAL_SMALL_COHORT_N = 80
SURVIVAL_SEQUENTIAL_VERY_SMALL_COHORT_N = 40


def survival_feature_selection_display_name(method: str) -> str:
    """User-facing label for a survival FS method (e.g. Lasso becomes Cox-LASSO)."""
    key = str(method or '').strip()
    return SURVIVAL_FEATURE_SELECTION_DISPLAY_NAMES.get(key, key)


def survival_sequential_cv_folds(n_samples: int) -> int:
    """Fewer CV folds for survival SFS/SBS on small cohorts (cost control)."""
    n = max(0, int(n_samples))
    if n < SURVIVAL_SEQUENTIAL_VERY_SMALL_COHORT_N:
        return 2
    if n < SURVIVAL_SEQUENTIAL_SMALL_COHORT_N:
        return 3
    return 5


FEATURE_COUNT_PARAM_KEY = {
    'Select K Best': 'k',
    'Recursive Feature Elimination': 'n_features_to_select',
    'Select from Model': 'max_features',
    'Mutual Information': 'k',
    'Lasso': 'max_features',
    'Sequential Forward Selection': 'n_features_to_select',
    'Sequential Backward Selection': 'n_features_to_select',
    'Tree Based Feature Selection': 'max_features',
    'Principal Component Analysis': 'n_components',
    'Independent Component Analysis': 'n_components',
    'Kernel Principal Component Analysis': 'n_components',
    'Linear Discriminant Analysis': 'n_components',
    'Feature Agglomeration': 'n_clusters',
    'Laplacian Score': 'k',
}

PCA_N_COMPONENTS_MODE_COUNT = 'count'
PCA_N_COMPONENTS_MODE_VARIANCE = 'variance'
PCA_DEFAULT_VARIANCE_RETAINED = 0.95
PCA_MIN_VARIANCE_RETAINED = 0.5
PCA_MAX_VARIANCE_RETAINED = 0.999
PCA_UI_CONFIG_KEYS = frozenset({'pca_n_components_mode'})
FEATURE_SELECTION_UI_STRIP_KEYS = PCA_UI_CONFIG_KEYS


def normalize_pca_n_components_mode(mode):
    """Return ``count`` or ``variance`` for PCA component selection."""
    text = str(mode or '').strip().lower()
    if text in (PCA_N_COMPONENTS_MODE_VARIANCE, 'variance_retained', 'variance'):
        return PCA_N_COMPONENTS_MODE_VARIANCE
    return PCA_N_COMPONENTS_MODE_COUNT


def is_pca_variance_n_components(n):
    """True when ``n`` is a sklearn PCA variance fraction in (0, 1)."""
    return isinstance(n, float) and 0 < n < 1


def parse_pca_variance_value(value):
    """Parse retained-variance input (``0.95``, ``95``, or ``95%``) to a fraction."""
    if value is None:
        raise ValueError('Variance retained is required.')
    if isinstance(value, str):
        text = value.strip().rstrip('%').strip()
        if not text:
            raise ValueError('Variance retained cannot be empty.')
        num = float(text)
    else:
        num = float(value)
    if num > 1:
        num = num / 100.0
    if not (PCA_MIN_VARIANCE_RETAINED <= num < 1):
        raise ValueError(
            'Variance retained must be between 50% and 99.9% (or 0.5 and 0.999).'
        )
    return num


def parse_pca_n_components_value(value, mode=None):
    """Parse PCA ``n_components`` for fixed-count or variance-retained mode."""
    mode = normalize_pca_n_components_mode(mode)
    if mode == PCA_N_COMPONENTS_MODE_VARIANCE:
        return parse_pca_variance_value(value)
    return parse_feature_count_value(value)


def resolve_pca_n_components_from_params(params):
    """Resolve PCA ``n_features`` (int, ``max``, or variance fraction) from GUI params."""
    mode = normalize_pca_n_components_mode(params.get('pca_n_components_mode'))
    raw = params.get('n_components', FEATURE_COUNT_DEFAULT)
    return parse_pca_n_components_value(raw, mode)


def format_pca_n_components_summary(params):
    """Short summary for configuration displays."""
    params = params or {}
    mode = normalize_pca_n_components_mode(params.get('pca_n_components_mode'))
    raw = params.get('n_components', FEATURE_COUNT_DEFAULT)
    if mode == PCA_N_COMPONENTS_MODE_VARIANCE:
        frac = parse_pca_variance_value(raw)
        pct = int(round(frac * 100)) if frac <= 1 else int(round(frac))
        return f'{pct}% variance'
    parsed = parse_feature_count_value(raw)
    if parsed == 'max':
        return 'max components'
    return f'{parsed} components'


def _parse_selector_n_features(method, n_features):
    """Parse pipeline ``n_features``; PCA may use a variance fraction float."""
    if (
        method == 'Principal Component Analysis'
        and is_pca_variance_n_components(n_features)
    ):
        return n_features
    return parse_feature_count_value(n_features)


class IdentityFeatureSelector(SelectorMixin, BaseEstimator):
    """Keep every input column (Feature Selection = None)."""

    def fit(self, X, y=None):
        X_arr = check_array(X, dtype=float, force_all_finite=False)
        n_features = int(X_arr.shape[1])
        self.n_features_in_ = n_features
        self.support_ = np.ones(n_features, dtype=bool)
        cols = getattr(X, 'columns', None)
        if cols is not None:
            self.feature_names_in_ = np.asarray(list(cols), dtype=object)
            self.selected_columns_ = list(cols)
        else:
            self.selected_columns_ = None
        return self

    def _get_support_mask(self):
        return self.support_

    def transform(self, X):
        check_is_fitted(self, 'support_')
        return check_array(X, dtype=float, force_all_finite=False)


class CorrelationThresholdSelector(SelectorMixin, BaseEstimator):
    """Drop one feature from each pair with absolute correlation above ``threshold``."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = check_array(X, dtype=float, force_all_finite=False)
        n_features = int(X_arr.shape[1])
        support = np.ones(n_features, dtype=bool)
        if n_features <= 1:
            self.support_ = support
            return self
        with np.errstate(invalid='ignore'):
            corr = np.corrcoef(np.nan_to_num(X_arr, nan=0.0), rowvar=False)
        if corr.ndim != 2:
            self.support_ = support
            return self
        corr = np.nan_to_num(corr, nan=0.0)
        abs_corr = np.abs(corr)
        np.fill_diagonal(abs_corr, 0.0)
        thr = float(self.threshold)
        # Greedy: among correlated pairs, drop the feature with larger mean |corr|.
        mean_abs = abs_corr.mean(axis=0)
        order = np.argsort(-mean_abs)
        for i in order:
            if not support[i]:
                continue
            partners = np.where((abs_corr[i] >= thr) & support)[0]
            for j in partners:
                if j == i or not support[j]:
                    continue
                # Keep the feature with lower average correlation (more unique).
                if mean_abs[j] >= mean_abs[i]:
                    support[j] = False
                else:
                    support[i] = False
                    break
        if not np.any(support):
            support[int(np.argmin(mean_abs))] = True
        self.support_ = support
        return self

    def _get_support_mask(self):
        check_is_fitted(self, 'support_')
        return self.support_


class LaplacianScoreSelector(SelectorMixin, BaseEstimator):
    """Keep the ``k`` features with the lowest Laplacian scores (locality-preserving).

    Affinity is a sparse heat-kernel kNN graph (symmetrized with max), so memory
    stays O(k_nn * n) rather than three dense n x n matrices.
    """

    def __init__(self, k=10, n_neighbors: int = 5):
        self.k = k
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        X_arr = check_array(X, dtype=float, force_all_finite=False)
        X_arr = np.nan_to_num(X_arr, nan=0.0)
        n_samples, n_features = X_arr.shape
        k_keep = n_features if self.k == 'max' else int(self.k)
        k_keep = max(1, min(k_keep, n_features))
        if n_features <= k_keep or n_samples < 3:
            self.support_ = np.ones(n_features, dtype=bool)
            self.scores_ = np.zeros(n_features, dtype=float)
            return self

        n_neighbors = max(2, min(int(self.n_neighbors), n_samples - 1))
        # Sparse kNN distance graph (no self loops); heat kernel on edges only.
        dist = kneighbors_graph(
            X_arr,
            n_neighbors=n_neighbors,
            mode='distance',
            include_self=False,
        )
        edge_dist = np.asarray(dist.data, dtype=float)
        sigma = float(np.median(edge_dist)) if edge_dist.size else 1.0
        if not np.isfinite(sigma) or sigma <= 1e-12:
            sigma = 1.0
        dist.data = np.exp(-(edge_dist ** 2) / (sigma ** 2))
        # Symmetrize with elementwise max (undirected affinity).
        W = dist.maximum(dist.T).tocsr()
        d = np.asarray(W.sum(axis=1), dtype=float).ravel()
        d_sum = float(d.sum())
        if d_sum <= 0:
            self.support_ = np.ones(n_features, dtype=bool)
            self.scores_ = np.zeros(n_features, dtype=float)
            return self

        # Weighted centering, then numer = f'Df - f'Wf  (= f'L f) without dense L.
        means = (d @ X_arr) / d_sum
        F = X_arr - means
        WF = W @ F
        dF = d[:, np.newaxis] * F
        denom = np.sum(F * dF, axis=0)
        numer = denom - np.sum(F * WF, axis=0)
        scores = np.full(n_features, np.inf, dtype=float)
        good = denom > 1e-12
        scores[good] = numer[good] / denom[good]

        keep_idx = np.argsort(scores)[:k_keep]
        support = np.zeros(n_features, dtype=bool)
        support[keep_idx] = True
        self.support_ = support
        self.scores_ = scores
        self.n_affinity_nnz_ = int(W.nnz)
        return self

    def _get_support_mask(self):
        check_is_fitted(self, 'support_')
        return self.support_


FEATURE_COUNT_DEFAULT = '5'


def _feature_count_param(default=FEATURE_COUNT_DEFAULT):
    """Free-form feature count: user types any positive integer or ``max``."""
    return {'type': 'feature_count', 'default': default}


def parse_feature_count_value(value):
    """Parse GUI feature-count value; ``max`` means use all available features at fit time."""
    if value is None:
        raise ValueError('Feature count is required.')
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError('Feature count cannot be empty.')
        if text.lower() == 'max':
            return 'max'
        return int(text)
    if isinstance(value, float) and value == int(value):
        return int(value)
    return int(value)


def _survival_event_time_from_target(
    y,
    *,
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
):
    """
    Extract ``(event, time)`` arrays from survival labels.

    DataFrame columns are taken from, in order: the File Selection
    ``duration_column`` / ``event_column`` if present on ``y``, the standard
    ``duration`` / ``event`` labels (``build_survival_y_frame``), or position
    (0 = duration, 1 = event). Name-hint guessing (``TIME_NAME_HINTS`` and the
    event hints in ``survival_config``) happens only in Survival File Selection.
    """
    if isinstance(y, pd.DataFrame):
        cols_lower = {str(c).strip().lower(): c for c in y.columns}

        def _resolve(name: Optional[str]) -> Optional[str]:
            if not name:
                return None
            key = str(name).strip()
            if key in y.columns:
                return key
            return cols_lower.get(key.lower())

        user_duration = _resolve(duration_column)
        user_event = _resolve(event_column)
        if user_duration is not None and user_event is not None:
            event = np.asarray(y[user_event], dtype=bool)
            time = np.asarray(y[user_duration], dtype=float)
            return event, time

        canon_duration = cols_lower.get('duration')
        canon_event = cols_lower.get('event')
        if canon_duration is not None and canon_event is not None:
            event = np.asarray(y[canon_event], dtype=bool)
            time = np.asarray(y[canon_duration], dtype=float)
            return event, time

        if y.shape[1] >= 2:
            # Match build_survival_y_frame: duration, event
            time = np.asarray(y.iloc[:, 0], dtype=float)
            event = np.asarray(y.iloc[:, 1], dtype=bool)
            return event, time

    # structured numpy array (common in sksurv)
    if hasattr(y, 'dtype') and getattr(y.dtype, 'names', None):
        names = list(y.dtype.names)
        event_name = next((n for n in names if np.issubdtype(y.dtype[n], np.bool_)), names[0])
        time_name = next((n for n in names if np.issubdtype(y.dtype[n], np.floating)), names[-1])
        return np.asarray(y[event_name], dtype=bool), np.asarray(y[time_name], dtype=float)

    # fallback: 2d array in QuadML order [duration, event]
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        time = np.asarray(arr[:, 0], dtype=float)
        event = np.asarray(arr[:, 1], dtype=bool)
        return event, time
    raise ValueError(
        "Survival labels must include both event and duration/time."
    )


def _survival_univariate_cox_scores(
    X,
    y,
    *,
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
):
    """
    Score each feature by univariate Cox PH concordance.

    Returns (scores, pvalues) for sklearn SelectKBest compatibility.

    Survival-only: failed / unusable features stay at ``-inf`` for ranking, but
    failures are reported (not silent). If every feature fails, raises ValueError.
    """
    if CoxPHSurvivalAnalysis is None:
        raise ImportError(
            "scikit-survival is required for survival Select K Best (univariate Cox score)."
        )
    event, time = _survival_event_time_from_target(
        y,
        duration_column=duration_column,
        event_column=event_column,
    )
    y_struct = np.array(list(zip(event, time)), dtype=[('event', '?'), ('duration', '<f8')])
    X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)

    n_features = X_arr.shape[1]
    scores = np.full(n_features, -np.inf, dtype=float)
    pvalues = np.full(n_features, np.nan, dtype=float)
    feature_names = (
        [str(c) for c in X.columns]
        if isinstance(X, pd.DataFrame)
        else [f'feature_{i}' for i in range(n_features)]
    )
    # idx -> short reason (constant / non_finite / fit_error:...)
    failure_reasons: dict = {}

    import warnings
    from collections import Counter

    for idx in range(n_features):
        col = np.asarray(X_arr[:, idx], dtype=float)
        if not np.isfinite(col).all():
            scores[idx] = -np.inf
            failure_reasons[idx] = 'non_finite'
            continue
        std = float(np.nanstd(col))
        if std == 0.0 or not np.isfinite(std):
            scores[idx] = -np.inf
            failure_reasons[idx] = 'constant'
            continue
        col_z = (col - float(np.nanmean(col))) / std
        Xi = col_z.reshape(-1, 1)
        try:
            model = CoxPHSurvivalAnalysis(alpha=0.1)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                model.fit(Xi, y_struct)
            risk = model.predict(Xi)
            from sksurv.metrics import concordance_index_censored
            scores[idx] = float(concordance_index_censored(event, time, risk)[0])
        except Exception as exc:
            scores[idx] = -np.inf
            failure_reasons[idx] = f'fit_error:{type(exc).__name__}'

    n_failed = len(failure_reasons)
    n_ok = n_features - n_failed
    if n_failed:
        reason_counts = Counter(failure_reasons.values())
        reason_txt = ', '.join(f'{k}={v}' for k, v in sorted(reason_counts.items()))
        examples = []
        for idx, reason in list(failure_reasons.items())[:5]:
            examples.append(f'{feature_names[idx]} ({reason})')
        extra = f'; examples: {"; ".join(examples)}' if examples else ''
        _emit_feature_selection_note(
            f"[FeatureSelector] Select K Best (survival): {n_failed}/{n_features} "
            f"feature(s) failed univariate Cox and scored -inf ({reason_txt}).{extra}"
        )
    if n_ok == 0:
        raise ValueError(
            "Select K Best (survival): all features failed univariate Cox scoring "
            f"({n_failed}/{n_features}). Check for constant/non-finite columns or "
            "Cox fit errors; choose another feature-selection method if needed."
        )
    return scores, pvalues


class _SurvivalUnivariateCoxScoreFunc:
    """Picklable SelectKBest score_func (nested defs cannot be joblib-dumped)."""

    def __init__(
        self,
        duration_column: Optional[str] = None,
        event_column: Optional[str] = None,
    ):
        self.duration_column = duration_column
        self.event_column = event_column

    def __call__(self, X, y):
        return _survival_univariate_cox_scores(
            X, y,
            duration_column=self.duration_column,
            event_column=self.event_column,
        )


def _make_survival_univariate_cox_score_func(
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
):
    """Bind File Selection column roles into a SelectKBest score_func."""
    return _SurvivalUnivariateCoxScoreFunc(duration_column, event_column)


class _SurvivalCIndexScorer:
    """Picklable sklearn scoring callback for survival SFS/SBS."""

    def __init__(
        self,
        duration_column: Optional[str] = None,
        event_column: Optional[str] = None,
    ):
        self.duration_column = duration_column
        self.event_column = event_column

    def __call__(self, estimator, X, y):
        event, time = _survival_event_time_from_target(
            y,
            duration_column=self.duration_column,
            event_column=self.event_column,
        )
        if not np.any(event):
            return float('nan')  # no events in this fold: C-index undefined
        risk = estimator.predict(X)
        from sksurv.metrics import concordance_index_censored
        try:
            return float(concordance_index_censored(event, time, risk)[0])
        except Exception:  # no comparable pairs
            return float('nan')


class _SurvivalSequentialSelector(SequentialFeatureSelector):
    """Survival SFS/SBS: folds where the C-index is undefined are left out of a
    candidate's mean, NaN candidates are skipped, and all-NaN candidates raise."""

    def _get_best_new_feature_score(self, estimator, X, y, cv, current_mask):
        scores = {}
        for feature_idx in np.flatnonzero(~current_mask):
            candidate_mask = current_mask.copy()
            candidate_mask[feature_idx] = True
            if self.direction == "backward":
                candidate_mask = ~candidate_mask
            fold_scores = cross_val_score(
                estimator, X[:, candidate_mask], y, cv=cv, scoring=self.scoring, n_jobs=self.n_jobs,
            )
            finite = fold_scores[np.isfinite(fold_scores)]
            scores[feature_idx] = float(finite.mean()) if finite.size else float('nan')
        valid = {idx: sc for idx, sc in scores.items() if np.isfinite(sc)}
        if not valid:
            raise ValueError(
                f"Survival sequential {self.direction} selection: the C-index could not be "
                f"computed for any candidate feature (Cox fits failed or folds without events)."
            )
        best = max(valid, key=valid.get)
        return best, valid[best]


def _make_survival_cindex_scorer(
    duration_column: Optional[str] = None,
    event_column: Optional[str] = None,
):
    """Bind File Selection column roles into an sklearn scoring callback."""
    return _SurvivalCIndexScorer(duration_column, event_column)


def _survival_cindex_scorer(estimator, X, y):
    """Default scoring callback (``duration``/``event`` columns or positional)."""
    return _SurvivalCIndexScorer()(estimator, X, y)


def _infer_classification_problem_kind(y) -> str:
    """Return ``'binary'`` or ``'multiclass'`` from classification labels."""
    if isinstance(y, (pd.Series, pd.DataFrame)):
        y_arr = np.asarray(y).ravel()
    else:
        y_arr = np.asarray(y).ravel()
    if y_arr.size == 0:
        return 'binary'
    # Ignore missing labels when counting classes.
    if y_arr.dtype.kind in 'fc':
        mask = np.isfinite(y_arr.astype(float))
        y_arr = y_arr[mask]
    else:
        y_arr = y_arr[~pd.isnull(y_arr)]
    n_classes = int(np.unique(y_arr).shape[0])
    if n_classes <= 2:
        return 'binary'
    return 'multiclass'


def _sequential_classification_estimator(problem_kind: str):
    """
    Fast linear estimator for classification SFS/SBS.

    Binary: LogisticRegression(liblinear)
    Multiclass: LogisticRegression(lbfgs)
    """
    kind = str(problem_kind or '').strip().lower()
    if kind == 'binary':
        return LogisticRegression(solver='liblinear', max_iter=1000)
    if kind == 'multiclass':
        return LogisticRegression(solver='lbfgs', max_iter=1000)
    raise ValueError(
        f"Unknown classification problem kind {problem_kind!r}; "
        "expected 'binary' or 'multiclass'."
    )


# CV folds for classification/regression SFS/SBS (survival has its own fold logic).
SEQUENTIAL_CV_CLASS_REG = 2


def _make_class_reg_sequential_selector(estimator, n_feat, direction, kwargs):
    """Build sklearn SequentialFeatureSelector for classification/regression."""
    return SequentialFeatureSelector(
        estimator=estimator,
        n_features_to_select=n_feat,
        direction=direction,
        cv=kwargs.pop('cv', SEQUENTIAL_CV_CLASS_REG),
    )


# Fast RF settings for TreeFS (classification and regression); Select from Model and Boruta use their own.
TREEFS_N_ESTIMATORS = 50
TREEFS_MAX_DEPTH = 10
TREEFS_MAX_SAMPLES = 0.5


def _treefs_estimator(task_is_regression: bool):
    """Faster Random Forest profile for Tree Based Feature Selection only."""
    common = dict(
        n_estimators=TREEFS_N_ESTIMATORS,
        max_depth=TREEFS_MAX_DEPTH,
        max_samples=TREEFS_MAX_SAMPLES,
        n_jobs=1,
        random_state=SEED,
    )
    if task_is_regression:
        return RandomForestRegressor(**common)
    return RandomForestClassifier(**common)


def get_default_params_for_method(method: str) -> dict:
    """Default More Configs values from FEATURE_SELECTION_PARAM_GRIDS."""
    grid = FEATURE_SELECTION_PARAM_GRIDS.get(method, {})
    return {
        pname: pinfo['default']
        for pname, pinfo in grid.items()
        if 'default' in pinfo
    }


def params_to_n_features(params: dict, *, method=None):
    """Map GUI param dict to n_features (int, ``'max'``, or PCA variance fraction)."""
    if method == 'Principal Component Analysis':
        return resolve_pca_n_components_from_params(params)
    for key in ('k', 'n_features_to_select', 'max_features', 'n_components', 'n_clusters', 'n_features'):
        if key in params:
            return parse_feature_count_value(params[key])
    return None


def merge_feature_selection_params(method, user_params=None):
    """User params override grid defaults; adds n_features when applicable."""
    user_params = user_params or {}
    merged = {**get_default_params_for_method(method), **user_params}
    n = params_to_n_features(merged, method=method)
    if n is not None:
        merged['n_features'] = n
    return merged


class FeatureSelector:
    def __init__(self, method, n_features, task_type=None, **kwargs):
        # Raw constructor args for sklearn.base.clone() (needed by
        # Pipeline(memory=...) caching). get_params()/set_params() return these
        # unchanged rather than the normalized attributes below, so clone()'s
        # identity check on the reconstructed params passes.
        self._init_args = {'method': method, 'n_features': n_features, 'task_type': task_type, **kwargs}
        self.method = self._normalize_method_name(method)
        try:
            self.n_features = _parse_selector_n_features(self.method, n_features)
        except (TypeError, ValueError):
            if self.method in METHODS_REQUIRING_FEATURE_COUNT:
                raise ValueError(
                    f"Feature selection '{method}' requires a valid feature count from the GUI."
                )
            self.n_features = 'max' if self.method == FEATURE_SELECTION_METHOD_NONE else 1
        if self.method == FEATURE_SELECTION_METHOD_NONE:
            self.n_features = 'max'
        # File Selection roles (survival): prefer these names when present on y.
        self.duration_column = kwargs.pop('duration_column', None)
        self.event_column = kwargs.pop('event_column', None)
        # Optional classification hint: 'binary' | 'multiclass' (else inferred in fit).
        self.problem_type = kwargs.pop('problem_type', None)
        self.kwargs = kwargs
        # Pipeline mode: classification, regression or survival.
        # Survival methods use event and duration scorers (see initialize_selector and fit).
        self.task_type = task_type
        self._task_type_provided = task_type is not None
        if (
            self.task_type == 'survival'
            and self.method not in SURVIVAL_ALLOWED_SELECTOR_METHODS
        ):
            raise ValueError(
                f"Feature selection '{self.method}' is disabled for survival tasks. "
                f"Allowed methods: {sorted(SURVIVAL_ALLOWED_SELECTOR_METHODS)}"
            )
        # Without a task_type, initialize as classification; fit() re-initializes
        # once the task type is detected.
        if self.task_type is None:
            self.task_type = 'classification'
        self.selector = self.initialize_selector()

    def get_params(self, deep=True):
        """sklearn.base.clone() support: hand back the raw constructor args."""
        return dict(self._init_args)

    def set_params(self, **params):
        """sklearn.base.clone() support: rebuild from updated constructor args."""
        self._init_args.update(params)
        self.__init__(**self._init_args)
        return self

    @staticmethod
    def _normalize_method_name(method):
        """
        Normalize method names to match internal naming.
        """
        text = str(method or '').strip()
        if '(' in text:
            text = text.split('(', 1)[0].strip()
        mapping = {
            # Keep all features (no reduction)
            'None': FEATURE_SELECTION_METHOD_NONE,
            'none': FEATURE_SELECTION_METHOD_NONE,
            'keep all': FEATURE_SELECTION_METHOD_NONE,
            'keep all features': FEATURE_SELECTION_METHOD_NONE,
            'no feature selection': FEATURE_SELECTION_METHOD_NONE,
            'passthrough': FEATURE_SELECTION_METHOD_NONE,

            # Recursive Feature Elimination
            'rfe': 'Recursive Feature Elimination',
            'RFE': 'Recursive Feature Elimination',
            'Rfe': 'Recursive Feature Elimination',
            'recursive feature elimination': 'Recursive Feature Elimination',
            'Recursive Feature Elimination': 'Recursive Feature Elimination',
            
            # Select K Best
            'select k best': 'Select K Best',
            'Select k Best': 'Select K Best',
            'Select K Best': 'Select K Best',
            'selectkbest': 'Select K Best',
            
            # Select Percentile
            'select percentile': 'Select Percentile',
            'Select Percentile': 'Select Percentile',
            'selectpercentile': 'Select Percentile',
            
            # Select from Model
            'select from model': 'Select from Model',
            'Select from Model': 'Select from Model',
            'selectfrommodel': 'Select from Model',
            
            # Boruta
            'boruta': 'Boruta',
            'Boruta': 'Boruta',
            
            # Principal Component Analysis
            'pca': 'Principal Component Analysis',
            'PCA': 'Principal Component Analysis',
            'Pca': 'Principal Component Analysis',
            'principal component analysis': 'Principal Component Analysis',
            'Principal Component Analysis': 'Principal Component Analysis',
            
            # Independent Component Analysis
            'ica': 'Independent Component Analysis',
            'ICA': 'Independent Component Analysis',
            'Ica': 'Independent Component Analysis',
            'independent component analysis': 'Independent Component Analysis',
            'Independent Component Analysis': 'Independent Component Analysis',

            # Kernel Principal Component Analysis (Clustering / Regression DR)
            'kernelpca': 'Kernel Principal Component Analysis',
            'KernelPCA': 'Kernel Principal Component Analysis',
            'kpca': 'Kernel Principal Component Analysis',
            'KPCA': 'Kernel Principal Component Analysis',
            'kernel pca': 'Kernel Principal Component Analysis',
            'kernel principal component analysis': 'Kernel Principal Component Analysis',
            'Kernel Principal Component Analysis': 'Kernel Principal Component Analysis',
            
            # Linear Discriminant Analysis
            'lda': 'Linear Discriminant Analysis',
            'LDA': 'Linear Discriminant Analysis',
            'Lda': 'Linear Discriminant Analysis',
            'linear discriminant analysis': 'Linear Discriminant Analysis',
            'Linear Discriminant Analysis': 'Linear Discriminant Analysis',
            
            # Mutual Information
            'mutual information': 'Mutual Information',
            'Mutual Information': 'Mutual Information',
            'mutualinformation': 'Mutual Information',
            
            # Lasso (regression) / Cox-LASSO (survival; the key stays Lasso)
            'lasso': 'Lasso',
            'Lasso': 'Lasso',
            'cox-lasso': 'Lasso',
            'cox lasso': 'Lasso',
            'coxlasso': 'Lasso',
            'Cox-LASSO': 'Lasso',
            'Cox LASSO': 'Lasso',
            
            # Variance Threshold
            'variance threshold': 'Variance Threshold',
            'Variance Threshold': 'Variance Threshold',
            'variancethreshold': 'Variance Threshold',
            
            # Sequential Forward Selection
            'sequential forward': 'Sequential Forward Selection',
            'Sequential Forward': 'Sequential Forward Selection',
            'Sequential Forward Selection': 'Sequential Forward Selection',
            'sequentialforward': 'Sequential Forward Selection',
            
            # Sequential Backward Selection
            'sequential backward': 'Sequential Backward Selection',
            'Sequential Backward': 'Sequential Backward Selection',
            'Sequential Backward Selection': 'Sequential Backward Selection',
            'sequentialbackward': 'Sequential Backward Selection',
            
            # Tree Based Feature Selection
            'tree based': 'Tree Based Feature Selection',
            'Tree Based': 'Tree Based Feature Selection',
            'Tree Based Feature Selection': 'Tree Based Feature Selection',
            'treebased': 'Tree Based Feature Selection',
        }
        return mapping.get(text, mapping.get(method, text))
        
    def _effective_n_features_for_init(self):
        """Placeholder count for sklearn objects before fit resolves ``max``."""
        if (
            self.method == 'Principal Component Analysis'
            and is_pca_variance_n_components(self.n_features)
        ):
            return self.n_features
        if self.n_features == 'max':
            return int(FEATURE_COUNT_DEFAULT)
        return int(self.n_features)

    def initialize_selector(self):

        kwargs = dict(self.kwargs)
        if self.method == FEATURE_SELECTION_METHOD_NONE:
            return IdentityFeatureSelector()
        scoring_task_type = _sklearn_feature_scoring_task_type(self.task_type)
        n_feat = self._effective_n_features_for_init()
        def get_score_func(score_func_name, task_type=None):
            # Regression scorers only for the regression task (not survival).
            if _uses_continuous_target_for_feature_scoring(task_type or ''):
                if score_func_name == 'f_classif' or score_func_name == 'f_regression':
                    return f_regression
                elif score_func_name == 'mutual_info_classif' or score_func_name == 'mutual_info_regression':
                    return mutual_info_regression_seeded
                elif score_func_name == 'chi2':
                    # chi2 is classification-only, use f_regression as fallback
                    return f_regression
            else:
                # Classification mode (default)
                if score_func_name == 'f_classif' or score_func_name == 'f_regression':
                    return f_classif
                elif score_func_name == 'mutual_info_classif' or score_func_name == 'mutual_info_regression':
                    return mutual_info_classif_seeded
                elif score_func_name == 'chi2':
                    return chi2
            
            # Explicit mappings
            if score_func_name == 'f_classif':
                return f_classif
            elif score_func_name == 'f_regression':
                return f_regression
            elif score_func_name == 'chi2':
                return chi2
            elif score_func_name == 'mutual_info_classif':
                return mutual_info_classif_seeded
            elif score_func_name == 'mutual_info_regression':
                return mutual_info_regression_seeded
            else:
                raise ValueError(f"Unknown score function: {score_func_name}")
        
        def get_estimator(estimator_name, task_type=None):
            if _uses_continuous_target_for_feature_scoring(task_type or ''):
                if estimator_name == 'RandomForestClassifier' or estimator_name == 'RandomForestRegressor':
                    return RandomForestRegressor(n_estimators=100, random_state=SEED)
                elif estimator_name == 'LinearSVC' or estimator_name == 'LinearSVR':
                    return LinearSVR(random_state=SEED)
                elif estimator_name == 'GradientBoostingClassifier' or estimator_name == 'GradientBoostingRegressor':
                    return GradientBoostingRegressor(random_state=SEED)
            else:
                # Classification mode (default)
                if estimator_name == 'RandomForestClassifier' or estimator_name == 'RandomForestRegressor':
                    return RandomForestClassifier(n_estimators=100, random_state=SEED)
                elif estimator_name == 'LinearSVC' or estimator_name == 'LinearSVR':
                    return LinearSVC(random_state=SEED)
                elif estimator_name == 'GradientBoostingClassifier' or estimator_name == 'GradientBoostingRegressor':
                    return GradientBoostingClassifier(random_state=SEED)

            # Explicit mappings
            if estimator_name == 'RandomForestClassifier':
                return RandomForestClassifier(n_estimators=100, random_state=SEED)
            elif estimator_name == 'RandomForestRegressor':
                return RandomForestRegressor(n_estimators=100, random_state=SEED)
            elif estimator_name == 'LinearSVC':
                return LinearSVC(random_state=SEED)
            elif estimator_name == 'LinearSVR':
                return LinearSVR(random_state=SEED)
            elif estimator_name == 'GradientBoostingClassifier':
                return GradientBoostingClassifier(random_state=SEED)
            elif estimator_name == 'GradientBoostingRegressor':
                return GradientBoostingRegressor(random_state=SEED)
            else:
                raise ValueError(f"Unknown estimator: {estimator_name}")
                                                                                    
        if self.method == 'Select K Best':
            # Auto-select score function based on task type
            if self.task_type == 'survival':
                score_func = _make_survival_univariate_cox_score_func(
                    self.duration_column, self.event_column,
                )
            else:
                default_score = 'f_regression' if _uses_continuous_target_for_feature_scoring(scoring_task_type) else 'f_classif'
                score_func_name = kwargs.get('score_func', default_score)
                score_func = get_score_func(score_func_name, scoring_task_type)
            kwargs.pop('k', None)                                                                          
            return SelectKBest(score_func=score_func, k=n_feat)
            
        elif self.method == 'Recursive Feature Elimination':
            # Set default estimator for RFE based on task type
            if self.task_type == 'survival':
                if CoxPHSurvivalAnalysis is None:
                    raise ImportError(
                        "scikit-survival is required for survival Recursive Feature Elimination."
                    )
                # |coef_| ranked on standardised columns, so units do not decide.
                from sklearn.pipeline import Pipeline as _SkPipeline
                from sklearn.preprocessing import StandardScaler as _StdScaler
                estimator = _SkPipeline([
                    ('standardize', _StdScaler()),
                    ('coxph', CoxPHSurvivalAnalysis(alpha=0.1)),
                ])
                kwargs.pop('n_features_to_select', None)
                return RFE(
                    estimator=estimator, n_features_to_select=n_feat,
                    importance_getter='named_steps.coxph.coef_',
                )
            elif _uses_continuous_target_for_feature_scoring(scoring_task_type):
                estimator = RandomForestRegressor(n_estimators=100, random_state=SEED)
            else:
                estimator = RandomForestClassifier(n_estimators=100, random_state=SEED)
            kwargs.pop('n_features_to_select', None)
            return RFE(estimator=estimator, n_features_to_select=n_feat)
            
        elif self.method == 'Select Percentile':
            percentile = kwargs.get('percentile', 10)
            # Auto-select score function based on task type
            default_score = 'f_regression' if _uses_continuous_target_for_feature_scoring(scoring_task_type) else 'f_classif'
            score_func_name = kwargs.get('score_func', default_score)
            score_func = get_score_func(score_func_name, scoring_task_type)
            return SelectPercentile(score_func=score_func, percentile=percentile)

        elif self.method == 'Select from Model':
            # Set default estimator based on task type
            if _uses_continuous_target_for_feature_scoring(scoring_task_type):
                estimator = RandomForestRegressor(n_estimators=100, random_state=SEED)
            else:
                estimator = RandomForestClassifier(n_estimators=100, random_state=SEED)
            threshold = 'mean'
            kwargs.pop('max_features', None)
            return SelectFromModel(
                estimator=estimator,
                threshold=threshold,                            
                max_features=n_feat
            )
            
        elif self.method == 'Boruta':
            # Pruned trees (depth 3-7), as recommended by BorutaPy
            if _uses_continuous_target_for_feature_scoring(scoring_task_type):
                rf = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=7,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    random_state=SEED,
                )
            else:
                rf = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=7,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    random_state=SEED,
                )
            return BorutaSelector(
                estimator=rf,
                n_estimators='auto',
                max_iter=100,
                verbose=0,
                random_state=SEED,
            )
            
        elif self.method == "Principal Component Analysis":
            kwargs.pop('n_components', None)
            kwargs.pop('pca_n_components_mode', None)
            return PCA(n_components=n_feat, random_state=SEED)
        
        elif self.method == "Independent Component Analysis":
            # FastICA for independent component analysis
            kwargs.pop('n_components', None)
            return FastICA(n_components=n_feat, random_state=SEED, max_iter=1000)

        elif self.method == "Kernel Principal Component Analysis":
            kwargs.pop('n_components', None)
            kernel = str(kwargs.pop('kernel', 'rbf') or 'rbf').strip().lower()
            if kernel not in {'rbf', 'poly', 'sigmoid', 'cosine', 'linear'}:
                kernel = 'rbf'
            gamma = kwargs.pop('gamma', None)
            if gamma is not None and str(gamma).strip() != '':
                try:
                    gamma = float(gamma)
                except (TypeError, ValueError):
                    gamma = None
            else:
                gamma = None
            degree = kwargs.pop('degree', 3)
            try:
                degree = int(degree)
            except (TypeError, ValueError):
                degree = 3
            coef0 = kwargs.pop('coef0', 1.0)
            try:
                coef0 = float(coef0)
            except (TypeError, ValueError):
                coef0 = 1.0
            n_components = None if n_feat == 'max' else int(n_feat)
            return ScaledGammaKernelPCA(
                n_components=n_components,
                kernel=kernel,
                gamma=gamma,
                degree=degree,
                coef0=coef0,
                random_state=SEED,
            )

        elif self.method == "Linear Discriminant Analysis":
            # LDA is classification-only, raise error for regression
            if _uses_continuous_target_for_feature_scoring(scoring_task_type):
                raise ValueError("Linear Discriminant Analysis is only available for classification tasks. Please use a different feature selection method for regression.")
            # Linear Discriminant Analysis (supervised); n_components depends on classes
            # We'll set n_components during fit based on y
            return LinearDiscriminantAnalysis()
            
        elif self.method == "Mutual Information":
            kwargs.pop('k', None)
            # Auto-select score function based on task type
            if _uses_continuous_target_for_feature_scoring(scoring_task_type):
                score_func = mutual_info_regression_seeded
            else:
                score_func = mutual_info_classif_seeded
            return SelectKBest(score_func=score_func, k=n_feat)
            
        elif self.method == "Lasso":
            kwargs.pop('max_features', None)
            if self.task_type == 'survival':
                return SurvivalCoxLassoSelector(
                    n_features=n_feat,
                    cv=kwargs.pop('cv', 5),
                    alpha_min_ratio=kwargs.pop('alpha_min_ratio', 0.01),
                    max_iter=kwargs.pop('max_iter', 100000),
                    duration_column=self.duration_column,
                    event_column=self.event_column,
                )
            # Multiclass classification cannot use LassoCV on integer codes.
            if self.task_type == 'classification':
                kind = (
                    self.problem_type
                    if self.problem_type in ('binary', 'multiclass')
                    else 'binary'
                )
                estimator = _classification_lasso_estimator(kind)
            else:
                estimator = LassoCV()
            return LassoSelectFromModel(
                estimator=estimator,
                max_features=n_feat,
            )
            
        elif self.method == "Variance Threshold":
            # The threshold is not a user setting; it is fixed at 0.01.
            threshold = 0.01
            return VarianceThreshold(threshold=threshold)

        elif self.method == 'Correlation Thresholding':
            thr = kwargs.get('threshold', 0.95)
            try:
                thr = float(thr)
            except (TypeError, ValueError):
                thr = 0.95
            return CorrelationThresholdSelector(threshold=thr)

        elif self.method == 'Feature Agglomeration':
            try:
                n_clusters = max(1, int(n_feat))
            except (TypeError, ValueError):
                n_clusters = 5
            # Cap later in fit when n_features is known; sklearn needs a positive int here.
            return FeatureAgglomeration(n_clusters=n_clusters)

        elif self.method == 'Laplacian Score':
            return LaplacianScoreSelector(k=n_feat if n_feat != 'max' else 'max', n_neighbors=5)
            
        elif self.method == "Sequential Forward Selection":
            # Set default estimator based on task type
            if self.task_type == 'survival':
                if CoxPHSurvivalAnalysis is None:
                    raise ImportError(
                        "scikit-survival is required for survival Sequential Forward Selection."
                    )
                estimator = CoxPHSurvivalAnalysis(alpha=0.1)
                kwargs.pop('n_features_to_select', None)
                # fit() replaces cv with shuffled event-stratified splits (fewer on small n).
                return _SurvivalSequentialSelector(
                    estimator=estimator,
                    n_features_to_select=n_feat,
                    direction='forward',
                    scoring=_make_survival_cindex_scorer(
                        self.duration_column, self.event_column,
                    ),
                    cv=kwargs.pop('cv', 5),
                )
            # Classification / regression: fast linear estimator with cv=2.
            if _uses_continuous_target_for_feature_scoring(scoring_task_type):
                estimator = Ridge()
            else:
                # Placeholder until fit() sees y; use the problem_type hint if given.
                kind = self.problem_type if self.problem_type in ('binary', 'multiclass') else 'binary'
                estimator = _sequential_classification_estimator(kind)
            kwargs.pop('n_features_to_select', None)
            return _make_class_reg_sequential_selector(
                estimator, n_feat, 'forward', kwargs,
            )
            
        elif self.method == "Sequential Backward Selection":
            # Set default estimator based on task type
            if self.task_type == 'survival':
                if CoxPHSurvivalAnalysis is None:
                    raise ImportError(
                        "scikit-survival is required for survival Sequential Backward Selection."
                    )
                estimator = CoxPHSurvivalAnalysis(alpha=0.1)
                kwargs.pop('n_features_to_select', None)
                return _SurvivalSequentialSelector(
                    estimator=estimator,
                    n_features_to_select=n_feat,
                    direction='backward',
                    scoring=_make_survival_cindex_scorer(
                        self.duration_column, self.event_column,
                    ),
                    cv=kwargs.pop('cv', 5),
                )
            # Classification / regression: fast linear estimator with cv=2.
            if _uses_continuous_target_for_feature_scoring(scoring_task_type):
                estimator = Ridge()
            else:
                kind = self.problem_type if self.problem_type in ('binary', 'multiclass') else 'binary'
                estimator = _sequential_classification_estimator(kind)
            kwargs.pop('n_features_to_select', None)
            return _make_class_reg_sequential_selector(
                estimator, n_feat, 'backward', kwargs,
            )
            
        elif self.method == "Tree Based Feature Selection":
            # Fast RF settings for TreeFS only (Select from Model and Boruta keep their own).
            estimator = _treefs_estimator(
                _uses_continuous_target_for_feature_scoring(scoring_task_type),
            )
            kwargs.pop('max_features', None)
            return SelectFromModel(
                estimator=estimator,
                max_features=n_feat
            )
            
        else:
            raise ValueError(f"Invalid feature selection method: {self.method}. Choose from: "
                           "['None', 'Select K Best', 'Recursive Feature Elimination', 'Select Percentile', 'Select from Model', "
                           "'Boruta', 'Principal Component Analysis', 'Independent Component Analysis', "
                           "'Kernel Principal Component Analysis', 'Linear Discriminant Analysis', "
                           "'Mutual Information', 'Lasso', 'Variance Threshold', "
                           "'Sequential Forward Selection', 'Sequential Backward Selection', 'Tree Based Feature Selection']")

    def _resolve_n_features_for_data(self, n_input_features):
        if (
            self.method == 'Principal Component Analysis'
            and is_pca_variance_n_components(self.n_features)
        ):
            return self.n_features
        if self.n_features == 'max':
            return n_input_features
        return int(self.n_features)

    def _cap_n_features_for_data(self, n_input_features, y=None, n_samples=None):
        if n_input_features <= 0:
            raise ValueError("Cannot run feature selection: training data has no features.")
        if (
            self.method == 'Principal Component Analysis'
            and is_pca_variance_n_components(self.n_features)
        ):
            return self.n_features
        requested = self._resolve_n_features_for_data(n_input_features)
        effective = min(max(1, requested), n_input_features)
        if self.method == 'Linear Discriminant Analysis' and y is not None:
            y_array = y.values if isinstance(y, pd.Series) else y
            n_classes = np.unique(y_array).shape[0]
            effective = min(effective, max(1, n_classes - 1))
        if (
            self.method == 'Kernel Principal Component Analysis'
            and n_samples is not None
            and int(n_samples) > 1
        ):
            effective = min(effective, max(1, int(n_samples) - 1))
        if self.method == 'Principal Component Analysis' and n_samples is not None and int(n_samples) > 0:
            # PCA needs n_components <= min(rows, columns).
            effective = min(effective, int(n_samples))
        if self.method in ('Sequential Forward Selection', 'Sequential Backward Selection'):
            # sklearn's sequential selector must keep fewer features than it receives.
            effective = min(effective, max(1, n_input_features - 1))
        return effective

    def _apply_n_features_to_selector(self):
        if self.selector is None:
            return
        if self.method in ('Select K Best', 'Mutual Information'):
            self.selector.set_params(k=self.n_features)
        elif self.method == 'Recursive Feature Elimination':
            self.selector.set_params(n_features_to_select=self.n_features)
        elif self.method in ('Select from Model', 'Lasso', 'Tree Based Feature Selection'):
            if self.method == 'Lasso' and self.task_type == 'survival':
                self.selector.set_params(n_features=self.n_features)
            else:
                self.selector.set_params(max_features=self.n_features)
        elif self.method in ('Sequential Forward Selection', 'Sequential Backward Selection'):
            self.selector.set_params(n_features_to_select=self.n_features)
        elif self.method in (
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Kernel Principal Component Analysis',
        ):
            self.selector.set_params(n_components=self.n_features)
        elif self.method == 'Feature Agglomeration':
            self.selector.set_params(n_clusters=self.n_features)
        elif self.method == 'Laplacian Score':
            self.selector.set_params(k=self.n_features)

    """implements .fit on data"""
    def fit(self, X, y=None):
        """Fit the feature selector to the data."""
        if self.method == FEATURE_SELECTION_METHOD_NONE:
            if self.selector is None:
                self.selector = self.initialize_selector()
            self.selector.fit(X, y)
            n_cols = int(getattr(X, 'shape', [0, 0])[1])
            self.n_features = n_cols
            if hasattr(X, 'columns'):
                self.selected_columns_ = list(X.columns)
            return self

        # Detect the task type from y if it was not given
        if not self._task_type_provided and y is not None:
            if isinstance(y, pd.DataFrame) and 'duration' in y.columns and 'event' in y.columns:
                detected_type = 'survival'
            else:
                y_probe = extract_feature_selection_target(y, 'classification')
                y_array = (
                    y_probe.values if isinstance(y_probe, pd.Series) else np.asarray(y_probe)
                )
                detected_type = _infer_task_type_from_labels(y_array)
            if detected_type != self.task_type:
                self.task_type = detected_type
                self.selector = self.initialize_selector()
        
        # If the selector is not initialized yet, default to classification
        if self.selector is None:
            if self.task_type is None:
                self.task_type = 'classification'
            self.selector = self.initialize_selector()

        if (
            self.task_type == 'survival'
            and self.method not in SURVIVAL_ALLOWED_SELECTOR_METHODS
        ):
            raise ValueError(
                f"Feature selection '{self.method}' is disabled for survival tasks. "
                f"Allowed methods: {sorted(SURVIVAL_ALLOWED_SELECTOR_METHODS)}"
            )

        # Survival selectors get structured (event, duration) labels, not duration alone.
        if self.task_type == 'survival' and self.method in (
            'Select K Best',
            'Recursive Feature Elimination',
            'Sequential Forward Selection',
            'Sequential Backward Selection',
            'Lasso',
        ):
            event, time = _survival_event_time_from_target(
                y,
                duration_column=self.duration_column,
                event_column=self.event_column,
            )
            y_fs = np.array(
                list(zip(event, time)),
                dtype=[('event', '?'), ('duration', '<f8')],
            )
        elif self.task_type == 'survival' and self.method == 'Boruta':
            # Event indicator only (event vs censored); Boruta's RF scores
            # relevance against it, not with Cox or C-index scoring.
            event, _time = _survival_event_time_from_target(
                y,
                duration_column=self.duration_column,
                event_column=self.event_column,
            )
            y_fs = np.asarray(event, dtype=int)
        elif self.task_type == 'survival' and self.method in SURVIVAL_DIM_REDUCTION_METHODS:
            y_fs = None
        else:
            # Classification / regression (unsupported survival methods raised above).
            y_fs = extract_feature_selection_target(y, self.task_type)

        # Classification SFS/SBS: pick the estimator for binary or multiclass.
        if (
            self.task_type == 'classification'
            and self.method in (
                'Sequential Forward Selection',
                'Sequential Backward Selection',
            )
            and self.selector is not None
            and y_fs is not None
        ):
            if self.problem_type in ('binary', 'multiclass'):
                kind = self.problem_type
            else:
                kind = _infer_classification_problem_kind(y_fs)
                self.problem_type = kind
            try:
                self.selector.set_params(
                    estimator=_sequential_classification_estimator(kind),
                )
            except Exception:
                pass

        # Classification Lasso: multiclass uses L1 logistic (does not depend on label order).
        if (
            self.task_type == 'classification'
            and self.method == 'Lasso'
            and self.selector is not None
            and y_fs is not None
        ):
            if self.problem_type in ('binary', 'multiclass'):
                kind = self.problem_type
            else:
                kind = _infer_classification_problem_kind(y_fs)
                self.problem_type = kind
            try:
                self.selector.set_params(
                    estimator=_classification_lasso_estimator(kind),
                )
            except Exception:
                pass

        # Survival SFS/SBS: warn and reduce nested CV folds on small cohorts.
        if (
            self.task_type == 'survival'
            and self.method in (
                'Sequential Forward Selection',
                'Sequential Backward Selection',
            )
            and self.selector is not None
        ):
            n_rows = int(getattr(X, 'shape', [0])[0])
            cv_folds = survival_sequential_cv_folds(n_rows)
            splits, _mode, cv_folds = _cox_lasso_alpha_cv_splits(
                np.zeros((n_rows, 1)), y_fs['event'], cv_folds,
                random_state=SEED, label=f'{self.method} (survival)', purpose='feature selection',
            )
            self.selector.set_params(cv=splits)
            if n_rows < SURVIVAL_SEQUENTIAL_SMALL_COHORT_N:
                _emit_feature_selection_note(
                    f"[FeatureSelector] {self.method} (survival): n={n_rows} is a small "
                    f"cohort for Cox + sequential search — using {cv_folds}-fold CV "
                    f"(still expensive; prefer Select K Best / Cox-LASSO when possible)."
                )

        effective_n = self._cap_n_features_for_data(
            X.shape[1], y_fs, n_samples=getattr(X, 'shape', [0])[0],
        )
        if effective_n != self.n_features:
            msg = (
                f"[FeatureSelector] '{self.method}': requested {self.n_features} feature(s), "
                f"using {effective_n} (limit for this method with {X.shape[1]} column(s) and "
                f"{getattr(X, 'shape', [0])[0]} row(s) after preprocessing)."
            )
            if self.task_type == 'survival':
                _emit_feature_selection_note(msg)
            else:
                print(msg)
            self.n_features = effective_n
            self._apply_n_features_to_selector()
        
        if self.method == 'Boruta':
            # Convert data to numpy arrays and ensure correct dtypes
            X_array = X.values if isinstance(X, pd.DataFrame) else X
            y_array = y_fs.values if isinstance(y_fs, pd.Series) else np.asarray(y_fs)
            y_array = np.ravel(y_array)
            
            X_array = X_array.astype(np.float32)
            # For y: keep original dtype for regression, convert to int32 for classification
            if _uses_continuous_target_for_feature_scoring(self.task_type):
                y_array = y_array.astype(np.float32)
            else:
                y_array = y_array.astype(np.int32)
            
            self.selector.fit(X_array, y_array)
        elif self.method == 'Linear Discriminant Analysis':
            if y_fs is None:
                raise ValueError("LDA requires the target variable y.")
            self.selector.set_params(n_components=self.n_features)
            self.selector.fit(X, y_fs)
        else:
            if y_fs is not None:
                y_check = y_fs.values if isinstance(y_fs, pd.Series) else np.asarray(y_fs)
                if getattr(y_check.dtype, 'fields', None):
                    bad = np.zeros(len(y_check), dtype=bool)
                    for field_name in y_check.dtype.names:
                        field_vals = y_check[field_name]
                        if np.issubdtype(field_vals.dtype, np.number):
                            bad |= ~np.isfinite(field_vals.astype(float))
                        else:
                            bad |= pd.isnull(field_vals)
                else:
                    y_check = np.ravel(y_check)
                    if np.issubdtype(y_check.dtype, np.number):
                        bad = ~np.isfinite(y_check.astype(float))
                    else:
                        bad = pd.isnull(y_check)
                if np.any(bad):
                    n_bad = int(np.sum(bad))
                    raise ValueError(
                        f"Input y contains {n_bad} missing or non-finite value(s). "
                        f"This usually comes from the label column in final_file.csv after "
                        f"encoding (not from feature imputation). "
                        f"Re-check the label column in File Selection and re-run the data pipeline."
                    )
            self.selector.fit(X, y_fs)
        return self

    """implements transform on data"""
    def transform(self, X):
        """Transform the data using the fitted feature selector."""
        if self.method == 'Boruta':
            # Convert data to numpy array and ensure correct dtype
            X_array = X.values if isinstance(X, pd.DataFrame) else X
            X_array = X_array.astype(np.float32)
            return self.selector.transform(X_array)
        else:
            return self.selector.transform(X)
   
    """retures selected features by each feature selection method"""
    def get_selected_features(self, X):
        """Get the names of selected features."""
        if self.method == FEATURE_SELECTION_METHOD_NONE:
            if hasattr(X, 'columns'):
                return list(X.columns)
            n_cols = int(np.asarray(X).shape[1])
            stored = getattr(self, 'selected_columns_', None)
            if stored and len(stored) == n_cols:
                return list(stored)
            return [f'f{i}' for i in range(n_cols)]
        if self.method == 'Boruta':
            feature_mask = self.selector.support_
            return X.columns[feature_mask].tolist()
        elif self.method in ['Select K Best', 'Recursive Feature Elimination', 'Select Percentile', 'Select from Model', 
                          'Mutual Information', 'Lasso', 'Sequential Forward Selection', 
                          'Sequential Backward Selection', 'Tree Based Feature Selection']:
            return X.columns[self.selector.get_support(indices=True)].tolist()
        elif self.method == 'Variance Threshold':
            return X.columns[self.selector.get_support(indices=True)].tolist()
        elif self.method in ('Correlation Thresholding', 'Laplacian Score'):
            return X.columns[self.selector.get_support(indices=True)].tolist()
        elif self.method == 'Feature Agglomeration':
            n_out = int(getattr(self.selector, 'n_clusters', 0) or 0)
            if n_out <= 0 and hasattr(self.selector, 'n_clusters_'):
                n_out = int(self.selector.n_clusters_)
            return [f'AggFeat_{i + 1}' for i in range(max(1, n_out))]
        elif self.method == 'Kernel Principal Component Analysis':
            # Clustering keeps KPC1, KPC2, ... labels. Classification / Regression label
            # components with original columns (PCA-style), using |corr| with
            # kernel scores because KernelPCA has no original-space loadings.
            n_out = getattr(self.selector, 'n_components_', None)
            if n_out is None and hasattr(self.selector, 'eigenvalues_'):
                n_out = len(self.selector.eigenvalues_)
            if n_out is None:
                n_out = self.n_features if self.n_features != 'max' else 1
            n_out = max(1, int(n_out))
            task = str(getattr(self, 'task_type', '') or '').strip().lower()
            if task in ('classification', 'regression') and hasattr(X, 'columns'):
                named = self._kernel_pca_original_feature_names(X, n_out)
                if named:
                    return named
            return [f'KPC{i + 1}' for i in range(n_out)]
        elif self.method in [
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Linear Discriminant Analysis',
        ]:
            return self.get_important_component_features(X)
        else:
            raise ValueError(f"Invalid feature selection method: {self.method}")


    """PCA returns components, by this def, we get name and value of selected features"""
    def _resolved_top_original_feature_count(self):
        """How many original features to rank for PCA/ICA/LDA export."""
        if self.method in (
            'Principal Component Analysis',
            'Independent Component Analysis',
            'Kernel Principal Component Analysis',
            'Linear Discriminant Analysis',
        ):
            fitted_n = getattr(self.selector, 'n_components_', None)
            if fitted_n is not None:
                return max(1, int(fitted_n))
        if self.n_features == 'max':
            n_cols = getattr(self.selector, 'n_features_in_', None)
            if n_cols is not None:
                return max(1, int(n_cols))
            if hasattr(self.selector, 'components_') and self.selector.components_ is not None:
                return max(1, int(self.selector.components_.shape[0]))
        if is_pca_variance_n_components(self.n_features):
            fitted_n = getattr(self.selector, 'n_components_', None)
            if fitted_n is not None:
                return max(1, int(fitted_n))
            return int(FEATURE_COUNT_DEFAULT)
        return max(1, int(self.n_features))

    _COMPONENT_TAGS = {
        'Principal Component Analysis': 'PC',
        'Independent Component Analysis': 'IC',
        'Linear Discriminant Analysis': 'LD',
        'Kernel Principal Component Analysis': 'KPC',
    }

    def _component_loading_matrix(self):
        """(n_original_features, n_output_components) loadings for PCA / ICA / LDA."""
        sel = self.selector
        if self.method == 'Independent Component Analysis' and getattr(sel, 'mixing_', None) is not None:
            return np.asarray(sel.mixing_, dtype=float)
        if getattr(sel, 'components_', None) is not None:
            return np.asarray(sel.components_, dtype=float).T
        if getattr(sel, 'scalings_', None) is not None:
            W = np.asarray(sel.scalings_, dtype=float)
            n_out = int(getattr(sel, '_max_components', W.shape[1]) or W.shape[1])
            return W[:, :n_out]
        raise ValueError("This method does not expose component loadings for feature ranking.")

    def get_important_component_features(self, X):
        """Original features ranked (most important first) by |loadings| across components.

        PCA weights each component by its explained variance ratio. These are original
        variables for export, not names of the projected columns
        (see ``get_output_feature_names``).
        """
        W = np.abs(self._component_loading_matrix())
        weights = getattr(self.selector, 'explained_variance_ratio_', None)
        if weights is None or len(weights) != W.shape[1]:
            weights = np.ones(W.shape[1])
        feature_importance = W @ np.asarray(weights, dtype=float)
        n_top = min(self._resolved_top_original_feature_count(), len(feature_importance))
        top_feature_indices = np.argsort(feature_importance)[::-1][:n_top]
        return X.columns[top_feature_indices].tolist()

    def get_output_feature_names(self, X):
        """Names of the columns this step outputs.

        Component methods give neutral names: PC1, PC2, ... (IC, LD, KPC for ICA, LDA,
        kernel PCA); a component mixes many variables, so no single variable names it.
        Other methods return ``get_selected_features``.
        """
        tag = self._COMPONENT_TAGS.get(self.method)
        if tag is None:
            return self.get_selected_features(X)
        if self.method == 'Kernel Principal Component Analysis':
            eigenvalues = getattr(self.selector, 'eigenvalues_', None)
            n_out = len(eigenvalues) if eigenvalues is not None else int(self.selector.n_components)
        else:
            n_out = self._component_loading_matrix().shape[1]
        return [f'{tag}{k + 1}' for k in range(n_out)]

    @staticmethod
    def _format_kpca_feature_label(feature_name, component_index):
        return f'{feature_name}(KPCA{int(component_index)})'

    def _kernel_pca_original_feature_names(self, X, n_out):
        """Original-column labels for Kernel PCA in Classification / Regression.

        KernelPCA has no ``components_``. Each component k is named
        ``{feature}(KPCA{k})`` using the input column with largest |Pearson
        corr| to that kernel score.
        """
        cols = [str(c) for c in list(getattr(X, 'columns', []))]
        if not cols:
            return []
        n_comp = max(1, int(n_out))
        fallback = [
            self._format_kpca_feature_label(cols[i % len(cols)], i + 1)
            for i in range(n_comp)
        ]
        X_arr = np.asarray(X.values if hasattr(X, 'values') else X, dtype=float)
        try:
            scores = np.asarray(self.selector.transform(X_arr), dtype=float)
        except Exception:
            return fallback
        if scores.ndim != 2 or scores.shape[0] < 3 or scores.shape[1] <= 0:
            return fallback
        n_comp = int(scores.shape[1])
        n_feat = min(X_arr.shape[1], len(cols))
        names = []
        for k in range(n_comp):
            comp = scores[:, k]
            best_j = k % n_feat
            best_corr = -1.0
            if np.isfinite(comp).all() and float(np.std(comp)) > 0.0:
                for j in range(n_feat):
                    col = X_arr[:, j]
                    if not np.isfinite(col).all() or float(np.std(col)) == 0.0:
                        continue
                    corr = np.corrcoef(col, comp)[0, 1]
                    if np.isfinite(corr) and abs(float(corr)) > best_corr:
                        best_corr = abs(float(corr))
                        best_j = j
            names.append(self._format_kpca_feature_label(cols[best_j], k + 1))
        return names


FEATURE_SELECTION_PARAM_GRIDS = {
    FEATURE_SELECTION_METHOD_NONE: {
    },
    'Select K Best': {
        'k': _feature_count_param(),
        # 'score_func': {'type': 'combo', 'values': ['f_classif', 'chi2', 'mutual_info_classif'], 'default': 'f_classif'},
    },
    'Recursive Feature Elimination': {
        'n_features_to_select': _feature_count_param(),
    },
    'Select Percentile': {
        'percentile': {'type': 'entry', 'default': 20},
        # 'score_func': {'type': 'combo', 'values': ['f_classif', 'chi2', 'mutual_info_classif'], 'default': 'f_classif'},
    },
    'Select from Model': {
        'max_features': _feature_count_param(),
    },
    'Boruta': {
        # 'max_iter': {'type': 'entry', 'default': 35},
    },
    'Principal Component Analysis': {
        'pca_n_components_mode': {'default': PCA_N_COMPONENTS_MODE_COUNT},
        'n_components': {'default': FEATURE_COUNT_DEFAULT},
    },
    'Independent Component Analysis': {
        'n_components': _feature_count_param(),
    },
    'Kernel Principal Component Analysis': {
        'kernel': {
            'type': 'combo',
            'values': ['rbf', 'poly', 'sigmoid', 'cosine'],
            'default': 'rbf',
        },
        'n_components': _feature_count_param(),
    },
    'Linear Discriminant Analysis': {
        'n_components': _feature_count_param(),
    },
    'Mutual Information': {
        'k': _feature_count_param(),
    },
    'Lasso': {
        'max_features': _feature_count_param(),
    },
    'Variance Threshold': {
    },
    'Correlation Thresholding': {
        'threshold': {'type': 'entry', 'default': 0.95},
    },
    'Feature Agglomeration': {
        'n_clusters': _feature_count_param(),
    },
    'Laplacian Score': {
        'k': _feature_count_param(),
    },
    'Sequential Forward Selection': {
        'n_features_to_select': _feature_count_param(),
    },
    'Sequential Backward Selection': {
        'n_features_to_select': _feature_count_param(),
    },
    'Tree Based Feature Selection': {
        'max_features': _feature_count_param(),
    },
}


def run_feature_selection(input_path, output_path=None, method='Select K Best', n_features=10, target_column=None, **kwargs):
    """
    GUI helper: run feature selection on a csv/xlsx file and save the selected
    features to ``output_path`` (optional); ``kwargs`` go to FeatureSelector.
    Returns the output path on success, else None.
    """
    df = pd.read_csv(input_path)
    if target_column is None or target_column not in df.columns:
        raise ValueError('You must specify a valid target_column present in the data.')
    X = df.drop(columns=[target_column])
    y = df[target_column]
    selector = FeatureSelector(method, n_features, **kwargs)
    selector.fit(X, y)
    selected_features = selector.get_selected_features(X)
    selected_df = df[selected_features + [target_column]]
    if output_path is None:
        output_path = 'GUI/Results/selected_features.csv'
    selected_df.to_csv(output_path, index=False)
    return output_path

