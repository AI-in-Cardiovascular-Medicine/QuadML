# -*- coding: utf-8 -*-
"""
Fitted survival model step and sklearn Pipeline builder for search_survival.

Defined in a stable module so joblib can pickle pipelines (avoids dynamic
``SEARCH_SURVIVAL_module`` import paths from survival_loader).
"""
from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

import os
import sys

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.pipeline.imputation import survival_imputation  # noqa: E402
from shared.pipeline.scaling import survival_scaling  # noqa: E402
from survival_pipeline_transforms import survival_feature_selection  # noqa: E402
from survival_config import (  # noqa: E402
    DEEPSURV_EARLY_STOPPING_MIN_DELTA,
    DEEPSURV_EARLY_STOPPING_PATIENCE,
    DEEPSURV_MODEL_NAME,
    DEEPSURV_VAL_FRACTION,
    LIFELINES_AFT_MODEL_NAMES,
    SGBM_LOSS_DEFAULT,
    SKSURV_GRADIENT_BOOSTING_MODEL_NAMES,
    SKSURV_ML_MODEL_NAMES,
    SKSURV_SVM_MODEL_NAMES,
    SKSURV_TREE_MODEL_NAMES,
    SSVM_OPTIMIZER_DEFAULT,
    SURVIVAL_RANDOM_STATE,
    SURVIVAL_TREE_DEFAULT_MAX_DEPTH,
    deepsurv_fit_settings,
    should_use_deepsurv_validation_split,
)
from survival_metrics import (  # noqa: E402
    LIFELINES_DURATION_COL,
    LIFELINES_EVENT_COL,
    align_lifelines_predictors,
    harrell_c_index,
    lifelines_outcome_frame,
)


def build_survival_y_frame(duration: pd.Series, event: pd.Series) -> pd.DataFrame:
    """Outcome matrix for sklearn ``fit(X, y)`` (duration + event columns)."""
    return pd.DataFrame(
        {'duration': duration.values, 'event': event.values},
        index=duration.index,
    )


def approximate_survival_times(times):
    """Round survival times to reduce the number of unique values: unchanged below 365, nearest 5
    between 365 and 1825, nearest 10 above 1825, coarser where individual event times are
    naturally sparser. Tree-based models (RSF) store one survival-curve value per unique time per
    leaf, so fewer unique times means a smaller, faster-to-query model; measured impact on
    discrimination (C-index) was negligible in testing.
    """
    times = np.asarray(times, dtype=float)
    rounded = times.copy()
    mid = (times > 365) & (times <= 1825)
    high = times > 1825
    rounded[mid] = np.round(times[mid] / 5) * 5
    rounded[high] = np.round(times[high] / 10) * 10
    return rounded


def parse_survival_y(y) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(y, pd.DataFrame):
        duration = np.asarray(y['duration'], dtype=float)
        event = np.asarray(y['event'], dtype=int)
    elif isinstance(y, dict):
        duration = np.asarray(y['duration'], dtype=float)
        event = np.asarray(y['event'], dtype=int)
    else:
        raise ValueError(
            'Survival pipeline expects y as DataFrame with duration and event columns.'
        )
    # Safety net: lifelines/sksurv require strictly positive follow-up times.
    try:
        from survival_validation import ZERO_DURATION_REPLACEMENT
    except ImportError:
        from .survival_validation import ZERO_DURATION_REPLACEMENT  # type: ignore
    zero_mask = np.isfinite(duration) & (duration == 0)
    if np.any(zero_mask):
        duration = duration.copy()
        duration[zero_mask] = float(ZERO_DURATION_REPLACEMENT)
    return duration, event


def concordance_index_score(estimator, X, y) -> float:
    """Sklearn CV scorer: Harrell C-index on the given split (higher is better).
    NaN when prediction fails, so that fold counts as failed (never as C = 0)."""
    duration, event = parse_survival_y(y)
    try:
        risk = estimator.predict(X)
    except Exception as exc:
        print(f'[SURVIVAL] CV fold prediction failed ({type(exc).__name__}: {exc}); fold scored NaN.')
        return float('nan')
    return float(harrell_c_index(duration, event, risk))


class SurvivalEstimator(BaseEstimator, RegressorMixin):
    """
    Sklearn-compatible wrapper for lifelines / scikit-survival / pycox models.

  Random Survival Forest (RSF): fits ``sksurv.ensemble.RandomSurvivalForest``;
    ``predict`` returns risk scores (higher = worse prognosis) for C-index and IPCW metrics.
    """

    def __init__(
        self,
        model_name: str = 'Cox Proportional Hazards',
        penalizer: float = 0.0,
        l1_ratio: float = 0.0,
        n_estimators: int = 100,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Union[str, int, None] = 'sqrt',
        max_depth: Optional[int] = None,
        learning_rate: float = 0.01,
        epochs: int = 100,
        batch_size: int = 128,
        hidden_dim: int = 64,
        subsample: float = 1.0,
        loss: str = SGBM_LOSS_DEFAULT,
        alpha: float = 1.0,
        rank_ratio: float = 1.0,
        max_iter: int = 20,
        fit_intercept: bool = False,
        optimizer: str = SSVM_OPTIMIZER_DEFAULT,
        enable_early_stopping: bool = True,
        val_fraction: float = DEEPSURV_VAL_FRACTION,
        early_stopping_patience: int = DEEPSURV_EARLY_STOPPING_PATIENCE,
        early_stopping_min_delta: float = DEEPSURV_EARLY_STOPPING_MIN_DELTA,
    ):
        self.model_name = model_name
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.n_estimators = n_estimators
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.hidden_dim = hidden_dim
        self.subsample = subsample
        self.loss = loss
        self.alpha = alpha
        self.rank_ratio = rank_ratio
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.optimizer = optimizer
        self.enable_early_stopping = enable_early_stopping
        self.val_fraction = val_fraction
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self._fitted = None
        self._sksurv_mode = False
        self._deepsurv_mode = False
        self._deepsurv_used_validation = False
        self._deepsurv_epochs_ran = None

    def _normalize_model_name(self) -> None:
        aliases = {
            'RSF': 'Random Survival Forest (RSF)',
            'Random Survival Forest': 'Random Survival Forest (RSF)',
            'EST': 'Extra Survival Trees',
            'Extra Survival Tree': 'Extra Survival Trees',
            'SGBM': 'Survival Gradient Boosting Machine (SGBM)',
            'Survival Gradient Boosting': 'Survival Gradient Boosting Machine (SGBM)',
            'SSVM': 'Survival Support Vector Machine (SSVM)',
            'Fast Survival SVM': 'Survival Support Vector Machine (SSVM)',
        }
        self.model_name = aliases.get(self.model_name, self.model_name)

    @staticmethod
    def is_sksurv_tree_model(model_name: str) -> bool:
        return model_name in SKSURV_TREE_MODEL_NAMES

    @staticmethod
    def is_sksurv_ml_model(model_name: str) -> bool:
        return model_name in SKSURV_ML_MODEL_NAMES

    def get_fitted_estimator(self) -> Any:
        """Underlying lifelines / sksurv / pycox object after ``fit`` (or None)."""
        return self._fitted

    def _set_fitted_attributes(self, X_df: pd.DataFrame) -> None:
        """Sklearn ``check_is_fitted`` expects public attributes ending with ``_``."""
        self.n_features_in_ = int(X_df.shape[1])
        if isinstance(X_df, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X_df.columns, dtype=object)

    def get_oob_concordance(self) -> Optional[float]:
        """
        Out-of-bag Harrell C-index after RSF fit (requires ``oob_score=True`` at fit time).
        """
        if self.model_name != 'Random Survival Forest (RSF)' or self._fitted is None:
            return None
        score = getattr(self._fitted, 'oob_score_', None)
        if score is None or (isinstance(score, float) and np.isnan(score)):
            return None
        return float(score)

    @staticmethod
    def _lifelines_feature_frame(X_df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize covariate labels to strings for lifelines Cox / AFT.

        Sklearn Pipeline transformers often pass ndarray, giving RangeIndex ints; lifelines
        then stores those ints on ``params_``. With int labels, predict-time alignment can
        look for ``'0'`` while the fitter still requires ``0`` (KeyError). String labels at fit keep train/predict
        alignment stable for both named features and positional Pipeline columns.
        """
        out = X_df.copy()
        out.columns = [str(c) for c in out.columns]
        return out

    def fit(self, X, y):
        self._normalize_model_name()
        duration, event = parse_survival_y(y)
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))

        if self.model_name == 'DeepSurv':
            self._fit_deepsurv(X_df, duration, event)
        elif self.model_name == 'Cox Proportional Hazards':
            from lifelines import CoxPHFitter
            from lifelines.exceptions import ConvergenceError
            X_in = X_df
            X_df = self._lifelines_feature_frame(X_df)
            # lifelines' Cox standardizes each covariate: a column constant in this
            # training set (e.g. a rare category absent from a CV fold) gives 0/0 and
            # stops the fit. It carries no information here, so it is left out.
            constant = [c for c in X_df.columns if X_df[c].nunique(dropna=False) <= 1]
            if constant and len(constant) < X_df.shape[1]:
                X_df = X_df.drop(columns=constant)
            df = lifelines_outcome_frame(X_df, duration, event)
            # Tiny floor avoids exact-zero penalty corners that often NaN-diverge
            # with collinear / high-dimensional CV folds.
            penalizer = float(self.penalizer) if self.penalizer is not None else 0.0
            if penalizer <= 0.0:
                penalizer = 1e-6
            self._fitted = CoxPHFitter(penalizer=penalizer, l1_ratio=self.l1_ratio)
            try:
                self._fitted.fit(df, duration_col=LIFELINES_DURATION_COL, event_col=LIFELINES_EVENT_COL)
            except ConvergenceError as exc:
                raise ConvergenceError(
                    f'Cox PH did not converge (penalizer={penalizer}, '
                    f'l1_ratio={self.l1_ratio}, n_features={X_df.shape[1]}). '
                    f'{exc}'
                ) from exc
            self._sksurv_mode = False
            X_df = X_in
        else:
            aft_map = {
                'Weibull AFT': 'WeibullAFTFitter',
                'Log-Normal AFT': 'LogNormalAFTFitter',
                'Log-Logistic AFT': 'LogLogisticAFTFitter',
            }
            if self.model_name in aft_map:
                import lifelines
                from lifelines.exceptions import ConvergenceError
                cls = getattr(lifelines, aft_map[self.model_name])
                X_df = self._lifelines_feature_frame(X_df)
                df = lifelines_outcome_frame(X_df, duration, event)
                penalizer = float(self.penalizer) if self.penalizer is not None else 0.0
                if penalizer <= 0.0:
                    penalizer = 1e-6
                self._fitted = cls(penalizer=penalizer, l1_ratio=self.l1_ratio)
                try:
                    try:
                        self._fitted.fit(df, duration_col=LIFELINES_DURATION_COL, event_col=LIFELINES_EVENT_COL)
                    except ConvergenceError:
                        # lifelines' default BFGS often fails on elastic-net penalties
                        # (mostly Log-Normal); L-BFGS-B reaches the same optimum.
                        self._fitted = cls(penalizer=penalizer, l1_ratio=self.l1_ratio)
                        self._fitted._scipy_fit_method = 'L-BFGS-B'
                        self._fitted.fit(df, duration_col=LIFELINES_DURATION_COL, event_col=LIFELINES_EVENT_COL)
                except ConvergenceError as exc:
                    raise ConvergenceError(
                        f'{self.model_name} did not converge (penalizer={penalizer}, '
                        f'l1_ratio={self.l1_ratio}, n_features={X_df.shape[1]}). '
                        f'{exc}'
                    ) from exc
                self._sksurv_mode = False
            elif self.model_name in SKSURV_ML_MODEL_NAMES:
                self._fit_sksurv(X_df, duration, event)
            else:
                raise ValueError(f'Unsupported survival model for fitting: {self.model_name}')

        self._set_fitted_attributes(X_df)
        return self

    def _fit_deepsurv(self, X_df: pd.DataFrame, duration: np.ndarray, event: np.ndarray):
        import torch
        import torchtuples as tt
        from pycox.models import CoxPH
        from sklearn.model_selection import train_test_split

        torch.manual_seed(SURVIVAL_RANDOM_STATE)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SURVIVAL_RANDOM_STATE)

        X_arr = np.asarray(X_df, dtype=np.float32)
        durations = duration.astype(np.float32)
        events = event.astype(np.float32)
        n_samples = int(X_arr.shape[0])
        n_events = int(np.sum(events > 0.5))

        in_features = X_arr.shape[1]
        hidden = max(int(self.hidden_dim), 4)
        h2 = max(hidden // 2, 1)
        net = torch.nn.Sequential(
            torch.nn.Linear(in_features, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, h2),
            torch.nn.ReLU(),
            torch.nn.Linear(h2, 1, bias=False),
        )
        from pycox.models.loss import cox_ph_loss

        class _EventSafeCoxPHLoss(torch.nn.Module):
            # pycox divides by the batch event count: an event-free batch gives 0/0 = NaN weights.
            def forward(self, log_h, durations, events):
                if float(events.sum()) == 0.0:
                    return log_h.sum() * 0.0
                return cox_ph_loss(log_h, durations, events)

        model = CoxPH(net, tt.optim.Adam(lr=float(self.learning_rate)), loss=_EventSafeCoxPHLoss())

        X_fit, dur_fit, evt_fit = X_arr, durations, events
        val_data = None
        callbacks = None
        used_validation = False
        val_fraction = float(
            DEEPSURV_VAL_FRACTION if self.val_fraction is None else self.val_fraction
        )
        if (
            bool(self.enable_early_stopping)
            and should_use_deepsurv_validation_split(
                n_samples, n_events, val_fraction=val_fraction,
            )
        ):
            stratify = None
            event_int = (events > 0.5).astype(int)
            if int(event_int.sum()) >= 2 and int((1 - event_int).sum()) >= 2:
                stratify = event_int
            try:
                X_fit, X_val, dur_fit, dur_val, evt_fit, evt_val = train_test_split(
                    X_arr,
                    durations,
                    events,
                    test_size=val_fraction,
                    random_state=SURVIVAL_RANDOM_STATE,
                    stratify=stratify,
                )
                if int(np.sum(evt_val > 0.5)) >= 1 and int(np.sum(evt_fit > 0.5)) >= 1:
                    val_data = (X_val, (dur_val, evt_val))
                    patience = max(
                        1,
                        int(
                            self.early_stopping_patience
                            if self.early_stopping_patience is not None
                            else DEEPSURV_EARLY_STOPPING_PATIENCE
                        ),
                    )
                    min_delta = float(
                        self.early_stopping_min_delta
                        if self.early_stopping_min_delta is not None
                        else DEEPSURV_EARLY_STOPPING_MIN_DELTA
                    )
                    callbacks = [
                        tt.callbacks.EarlyStopping(
                            patience=patience,
                            min_delta=min_delta,
                        ),
                    ]
                    used_validation = True
                else:
                    X_fit, dur_fit, evt_fit = X_arr, durations, events
            except ValueError:
                X_fit, dur_fit, evt_fit = X_arr, durations, events
                val_data = None
                callbacks = None
                used_validation = False

        log = model.fit(
            X_fit,
            (dur_fit, evt_fit),
            batch_size=max(1, min(int(self.batch_size), int(len(X_fit)))),
            epochs=int(self.epochs),
            callbacks=callbacks,
            val_data=val_data,
            verbose=False,
        )
        model.compute_baseline_hazards()
        # Rebuild a clean CoxPH (weights + baselines only). The fit-time model keeps
        # EarlyStopping callbacks with unpicklable lambdas that break .pkl export.
        model = self._freeze_deepsurv_model(model, in_features, hidden, h2)
        self._fitted = model
        self._sksurv_mode = False
        self._deepsurv_mode = True
        self._deepsurv_used_validation = used_validation
        epochs_ran = None
        try:
            if log is not None and hasattr(log, 'to_pandas'):
                df_log = log.to_pandas()
                if df_log is not None and len(df_log) > 0:
                    epochs_ran = int(len(df_log))
        except Exception:
            epochs_ran = None
        self._deepsurv_epochs_ran = epochs_ran

    def _freeze_deepsurv_model(self, model, in_features: int, hidden: int, h2: int):
        """Copy net weights + baselines into a fresh CoxPH without fit callbacks."""
        import torch
        import torchtuples as tt
        from pycox.models import CoxPH

        state = {
            key: value.detach().cpu().clone()
            for key, value in model.net.state_dict().items()
        }
        baseline = getattr(model, 'baseline_hazards_', None)
        baseline_cum = getattr(model, 'baseline_cumulative_hazards_', None)

        net = torch.nn.Sequential(
            torch.nn.Linear(int(in_features), int(hidden)),
            torch.nn.ReLU(),
            torch.nn.Linear(int(hidden), int(h2)),
            torch.nn.ReLU(),
            torch.nn.Linear(int(h2), 1, bias=False),
        )
        net.load_state_dict(state)
        net.eval()
        fresh = CoxPH(net, tt.optim.Adam(lr=float(self.learning_rate)))
        fresh.net = net
        if baseline is not None:
            fresh.baseline_hazards_ = baseline.copy()
        if baseline_cum is not None:
            fresh.baseline_cumulative_hazards_ = baseline_cum.copy()
        # Ensure no fit-time callback / logger state is retained.
        for attr in (
            'callbacks', 'train_metrics', 'val_metrics', 'log',
            'batch_metrics', 'training_data', 'fit_info',
        ):
            if hasattr(fresh, attr):
                try:
                    setattr(fresh, attr, None)
                except Exception:
                    pass
        return fresh

    def __getstate__(self):
        """Ensure DeepSurv fitted state is picklable for pipeline .pkl export."""
        state = self.__dict__.copy()
        fitted = state.get('_fitted')
        if fitted is not None and state.get('_deepsurv_mode'):
            # Drop any residual fit-time attrs that dill/joblib cannot walk.
            for attr in (
                'callbacks', 'train_metrics', 'val_metrics', 'log',
                'batch_metrics', 'training_data', 'fit_info',
            ):
                if hasattr(fitted, attr):
                    try:
                        setattr(fitted, attr, None)
                    except Exception:
                        pass
        return state

    def get_deepsurv_fit_summary(self) -> Optional[dict]:
        """Optional diagnostics after DeepSurv fit (early stopping / epochs ran)."""
        if not self._deepsurv_mode:
            return None
        return {
            'used_validation': bool(self._deepsurv_used_validation),
            'epochs_ran': self._deepsurv_epochs_ran,
            'epochs_max': int(self.epochs) if self.epochs is not None else None,
            'early_stopping_patience': (
                int(self.early_stopping_patience)
                if self.early_stopping_patience is not None
                else None
            ),
        }

    def _fit_sksurv(self, X_df: pd.DataFrame, duration: np.ndarray, event: np.ndarray):
        """Fit scikit-survival ML models (RSF, Extra Survival Trees, SGBM, SSVM)."""
        from sksurv.util import Surv

        if X_df.shape[0] < 2 or X_df.shape[1] < 1:
            raise ValueError(
                f'{self.model_name}: need at least 2 subjects and 1 feature after preprocessing.',
            )

        y_struct = Surv.from_arrays(event.astype(bool), duration.astype(float))
        X_arr = np.asarray(X_df, dtype=float)

        if self.model_name in SKSURV_GRADIENT_BOOSTING_MODEL_NAMES:
            from sksurv.ensemble import GradientBoostingSurvivalAnalysis

            gbm_kw: dict = {
                'n_estimators': int(self.n_estimators),
                'learning_rate': float(self.learning_rate),
                'max_depth': int(self.max_depth) if self.max_depth is not None else 3,
                'min_samples_split': int(self.min_samples_split),
                'min_samples_leaf': int(self.min_samples_leaf),
                'max_features': self.max_features,
                'subsample': float(self.subsample),
                'loss': str(self.loss or SGBM_LOSS_DEFAULT),
                'random_state': SURVIVAL_RANDOM_STATE,
            }
            self._fitted = GradientBoostingSurvivalAnalysis(**gbm_kw)
            self._fitted.fit(X_arr, y_struct)
            self._sksurv_mode = True
            self._deepsurv_mode = False
            return

        if self.model_name in SKSURV_SVM_MODEL_NAMES:
            from sksurv.svm import FastSurvivalSVM

            rank_ratio = float(self.rank_ratio)
            fit_intercept = bool(self.fit_intercept)
            if rank_ratio >= 1.0:
                fit_intercept = False
                self.fit_intercept = False

            svm_kw: dict = {
                'alpha': float(self.alpha),
                'rank_ratio': rank_ratio,
                'max_iter': int(self.max_iter),
                'fit_intercept': fit_intercept,
                'optimizer': str(self.optimizer or SSVM_OPTIMIZER_DEFAULT),
                'random_state': SURVIVAL_RANDOM_STATE,
            }
            self._fitted = FastSurvivalSVM(**svm_kw)
            self._fitted.fit(X_arr, y_struct)
            self._sksurv_mode = True
            self._deepsurv_mode = False
            return

        tree_kw: dict = {
            'n_estimators': int(self.n_estimators),
            'min_samples_split': int(self.min_samples_split),
            'min_samples_leaf': int(self.min_samples_leaf),
            'random_state': SURVIVAL_RANDOM_STATE,
            'n_jobs': -1,
            # Finite binding depth only: 15-25 is effectively unlimited on typical n
            # and stores a unique-times curve at every node (multi-GB pickles).
            'max_depth': (
                int(self.max_depth)
                if self.max_depth is not None
                else SURVIVAL_TREE_DEFAULT_MAX_DEPTH
            ),
        }

        if self.model_name == 'Random Survival Forest (RSF)':
            from sksurv.ensemble import RandomSurvivalForest

            self._fitted = RandomSurvivalForest(
                **tree_kw,
                max_features=self.max_features,
                bootstrap=True,
                oob_score=True,
            )
        elif self.model_name == 'Extra Survival Trees':
            from sksurv.ensemble import ExtraSurvivalTrees

            self._fitted = ExtraSurvivalTrees(
                **tree_kw,
                max_features=self.max_features,
            )
        else:
            raise ValueError(f'Unsupported scikit-survival model: {self.model_name}')

        # RSF stores one survival-curve value per unique time per leaf; fit it on
        # coarsened times to keep the tree ensemble (and its .pkl) smaller and
        # faster to query. Other models keep the exact observed times.
        fit_y = y_struct
        if self.model_name == 'Random Survival Forest (RSF)':
            fit_y = Surv.from_arrays(event.astype(bool), approximate_survival_times(duration))

        self._fitted.fit(X_arr, fit_y)
        self._sksurv_mode = True
        self._deepsurv_mode = False

        if self.model_name == 'Random Survival Forest (RSF)':
            oob = self.get_oob_concordance()
            if oob is not None:
                print(f'[SURVIVAL] RSF out-of-bag C-index (train): {oob:.4f}')

    def predict(self, X):
        if self._fitted is None:
            raise RuntimeError('SurvivalEstimator is not fitted.')
        self._normalize_model_name()
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))

        if self.model_name == 'DeepSurv':
            X_arr = np.asarray(X_df, dtype=np.float32)
            pred = self._fitted.predict(X_arr)
            return np.asarray(pred).ravel()

        if self.model_name == 'Cox Proportional Hazards':
            # Fit-time labels, so columns left out at fit are matched by name.
            X_aligned = align_lifelines_predictors(
                self._lifelines_feature_frame(X_df), self._fitted, self.model_name,
            )
            return self._fitted.predict_partial_hazard(X_aligned).values.ravel()

        if self.model_name in LIFELINES_AFT_MODEL_NAMES:
            X_aligned = align_lifelines_predictors(X_df, self._fitted, self.model_name)
            # Longer median survival = lower risk; metrics expect higher score = worse
            # prognosis. The median, unlike the mean, is finite for every AFT fit
            # (the log-logistic mean is infinite when its shape is <= 1), and gives
            # the same ranking because covariates rescale the whole time axis.
            median = self._fitted.predict_median(X_aligned)
            median = median.values if hasattr(median, 'values') else median
            return (-np.asarray(median, dtype=float)).ravel()

        if not self._sksurv_mode:
            raise RuntimeError(f'predict: internal sksurv mode not set for {self.model_name}')

        X_arr = np.asarray(X_df, dtype=float)
        # sksurv: higher predicted value = higher expected event rate (risk score),
        # except SSVM with rank_ratio < 1, which predicts survival time.
        pred = np.asarray(self._fitted.predict(X_arr), dtype=float).ravel()
        if not getattr(self._fitted, '_predict_risk_score', True):
            pred = -pred
        return pred


def build_survival_estimator(
    model_name: str,
    search_budget_profile: Optional[str] = None,
) -> SurvivalEstimator:
    """Build a SurvivalEstimator; DeepSurv gets budget-aware early-stopping settings."""
    estimator = SurvivalEstimator(model_name=model_name)
    if str(model_name) == DEEPSURV_MODEL_NAME:
        settings = deepsurv_fit_settings(search_budget_profile)
        estimator.enable_early_stopping = bool(settings['enable_early_stopping'])
        estimator.val_fraction = float(settings['val_fraction'])
        estimator.early_stopping_patience = int(settings['early_stopping_patience'])
        estimator.early_stopping_min_delta = float(settings['early_stopping_min_delta'])
    return estimator


class SurvivalMainPipeline:
    """Build the survival model Pipeline: [outlier cleaning], [correlation filter], imputation, scaling, FS, DR, survival model."""

    @staticmethod
    def get_pipeline(
        impute_strategy,
        impute_method,
        impute_params,
        scaling_method,
        scaling_params,
        feature_selection,
        fs_params,
        survival_estimator,
        n_features,
        duration_column=None,
        event_column=None,
        memory=None,
        dimensionality_reduction='None',
        dr_params=None,
        dr_n_features=None,
        cleaning_feature_level_method=None,
        cleaning_run_kwargs=None,
        categorical_groups=None,
        correlation=None,
    ):
        impute_params = {
            k: v for k, v in (impute_params or {}).items()
            if k not in ('strategy', 'method')
        }
        from shared.data.data_clean import build_pre_imputation_steps

        cleaning_steps, needs_outlier_sampler = build_pre_imputation_steps(
            method=cleaning_feature_level_method,
            categorical_groups=categorical_groups,
            correlation=correlation,
            **dict(cleaning_run_kwargs or {}),
        )
        steps = list(cleaning_steps) + [
            ('imputation_method', survival_imputation(
                strategy=impute_strategy, method=impute_method, **impute_params,
            )),
            ('scaling_method', survival_scaling(method=scaling_method, **(scaling_params or {}))),
            (
                'feature_selection',
                survival_feature_selection(
                    method=feature_selection,
                    n_features=n_features,
                    duration_column=duration_column,
                    event_column=event_column,
                    **(fs_params or {}),
                ),
            ),
            (
                'dimensionality_reduction',
                survival_feature_selection(
                    method=dimensionality_reduction or 'None',
                    n_features=dr_n_features if dr_n_features is not None else 'max',
                    duration_column=duration_column,
                    event_column=event_column,
                    **(dr_params or {}),
                ),
            ),
            ('survival_model', survival_estimator),
        ]
        if needs_outlier_sampler:
            try:
                from imblearn.pipeline import Pipeline as ImbPipeline
            except ImportError as exc:
                raise ImportError(
                    "Outlier row sampling requires imbalanced-learn. "
                    "Install it with: pip install imbalanced-learn",
                ) from exc
            return ImbPipeline(steps=steps, memory=memory)
        return Pipeline(
            steps=steps,
            # Cache fitted impute/scale/FS across CV x model HP trials.
            memory=memory,
        )
