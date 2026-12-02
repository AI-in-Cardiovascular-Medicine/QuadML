# -*- coding: utf-8 -*-
"""
Classifier catalog and hyperparameter spaces for classification ML search.

``param_grids`` are discrete lists for GridSearchCV.
``param_distributions`` are scipy distributions (and categorical lists) for
RandomizedSearchCV. Bounds are aligned with the curated Grid Search endpoints
so Random Search runtime stays comparable.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Union

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import available_if
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform

from shared.app.random_seed import SEED


# Random Search draw cap (sklearn RandomizedSearchCV default).
CLASSIFICATION_RANDOM_SEARCH_N_ITER = 10

# Classification-only Random Search spaces for auto-optimized imputation.
# Shared IMPUTATION_OPTIMIZATION_GRIDS stay discrete for Grid Search / other tasks.
# Scaling optimization knobs are categorical-only, so they stay as shared lists.
CLASSIFICATION_IMPUTATION_RANDOM_DISTRIBUTIONS: Dict[str, Dict[str, Any]] = {
    'K-Nearest Neighbors Imputation': {
        'imputation_method__n_neighbors': randint(3, 31),
        'imputation_method__weights': ['uniform', 'distance'],
    },
    'Matrix Completion': {
        'imputation_method__method_matrix': ['softimpute'],
        'imputation_method__max_iters': randint(50, 101),
    },
    'Iterative Imputation': {
        'imputation_method__max_iter': randint(5, 11),
    },
}

def count_param_grid_combinations(param_grid: Dict[str, Any]) -> int:
    """
    Count how many hyperparameter combinations a discrete param grid defines.

    Multiplies the length of each parameter's candidate list (Cartesian product).
    Empty grids return ``0``. Used to size Random Search so ``n_iter`` never
    exceeds the number of distinct configurations for discrete-only spaces.
    """
    if not param_grid:
        return 0
    n = 1
    for values in param_grid.values():
        n *= max(len(list(values)), 1)
    return int(n)


def classification_random_search_n_iter(param_grid: Dict[str, Any]) -> int:
    """
    Random Search draws for a discrete classification grid: sklearn default (10),
    capped by grid size.
    """
    n = count_param_grid_combinations(param_grid)
    if n <= 0:
        return 1
    if n <= CLASSIFICATION_RANDOM_SEARCH_N_ITER:
        return n
    return CLASSIFICATION_RANDOM_SEARCH_N_ITER


def _is_scipy_distribution(value: Any) -> bool:
    """True for scipy frozen continuous/discrete distributions (have ``rvs``)."""
    return hasattr(value, 'rvs') and hasattr(value, 'dist') and hasattr(value, 'args')


def is_distributional_search_space(space: Any) -> bool:
    """
    True when ``space`` contains at least one scipy distribution.

    Supports a single dict, or a list of dicts (sklearn list-of-dicts style).
    """
    if isinstance(space, list):
        return any(is_distributional_search_space(item) for item in space)
    if not isinstance(space, Mapping):
        return False
    for value in space.values():
        if _is_scipy_distribution(value):
            return True
        if isinstance(value, list) and value and isinstance(value[0], Mapping):
            if is_distributional_search_space(value):
                return True
    return False


def apply_search_budget_to_param_distributions(
    param_distributions: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    search_budget_profile: Optional[str] = None,
    *,
    fast_max_values: int = 2,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Classification-only: normalize a Random Search space for use in a search.

    Spaces are returned unchanged at every Search Budget, since Random Search
    runtime is set by ``n_iter``, not by range width. Does not mutate the input;
    handles mixed list + scipy distribution spaces and sklearn list-of-dicts
    ``param_distributions``.
    """
    del search_budget_profile, fast_max_values
    if param_distributions is None:
        return {}

    def _normalize(space: Mapping) -> Dict[str, Any]:
        return {
            key: (list(val) if isinstance(val, tuple) else val)
            for key, val in dict(space).items()
        }

    if isinstance(param_distributions, list):
        return [_normalize(item) for item in param_distributions]

    return _normalize(param_distributions)


def format_distribution_for_display(value: Any) -> str:
    """Human-readable summary of one search-space entry (lists or distributions)."""
    if _is_scipy_distribution(value):
        dist_name = getattr(getattr(value, 'dist', None), 'name', '') or 'dist'
        args = tuple(value.args)
        if dist_name in ('reciprocal', 'loguniform') and len(args) >= 2:
            return f'loguniform({args[0]:g}, {args[1]:g})'
        if dist_name == 'uniform' and len(args) >= 2:
            loc, scale = float(args[0]), float(args[1])
            return f'uniform({loc:g}, {loc + scale:g})'
        if dist_name == 'randint' and len(args) >= 2:
            return f'randint({int(args[0])}, {int(args[1]) - 1})'  # inclusive
        return f'{dist_name}{args}'
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], Mapping):
            return ' | '.join(
                '{'
                + ', '.join(f'{k}: {format_distribution_for_display(v)}' for k, v in item.items())
                + '}'
                for item in value
            )
        return ', '.join(repr(v) for v in value)
    return repr(value)


def summarize_param_distributions(
    param_distributions: Union[Dict[str, Any], List[Dict[str, Any]], None],
) -> Dict[str, str]:
    """JSON-friendly string map of a distributional search space."""
    if param_distributions is None:
        return {}
    if isinstance(param_distributions, list):
        return {
            f'branch_{i}': format_distribution_for_display(branch)
            for i, branch in enumerate(param_distributions)
        }
    return {
        key: format_distribution_for_display(val)
        for key, val in dict(param_distributions).items()
    }


SVC_MODEL_NAME = "Support Vector Classifier"
# Training rows above which the SVC switches from exact RBF to Nystroem + LinearSVC
# (same rule as the Support Vector Regressor).
SVC_APPROX_THRESHOLD = 20_000
SVC_NYSTROEM_COMPONENTS = 1000
SVC_VARIANT_EXACT = "Exact"
SVC_VARIANT_NYSTROEM = "Nystroem"
SVC_VARIANT_COLUMN = "SVC Variant"


def svc_variant_for_training_size(n_train: int) -> str:
    """Exact RBF SVC up to SVC_APPROX_THRESHOLD training rows, Nystroem above."""
    return SVC_VARIANT_NYSTROEM if int(n_train) > SVC_APPROX_THRESHOLD else SVC_VARIANT_EXACT


class NystroemSVC(ClassifierMixin, BaseEstimator):
    """RBF SVC approximation for large data: Nystroem features + LinearSVC.

    Same parameters as ``SVC`` (C, gamma incl. 'scale'/'auto', class_weight,
    probability), so search spaces and pins are shared with the exact SVC.
    With ``probability=True``, probabilities come from Platt (sigmoid) scaling on
    internal 5-fold CV, as in ``SVC(probability=True)``.
    """

    def __init__(self, C=1.0, kernel='rbf', gamma='scale', class_weight=None,
                 probability=True, n_components=SVC_NYSTROEM_COMPONENTS,
                 max_iter=10000, random_state=SEED):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.class_weight = class_weight
        self.probability = probability
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state

    def _resolved_gamma(self, X):
        X = np.asarray(X, dtype=float)
        if self.gamma == 'scale':
            var = X.var()
            return 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        if self.gamma == 'auto':
            return 1.0 / X.shape[1]
        return float(self.gamma)

    def fit(self, X, y, sample_weight=None):
        if self.kernel != 'rbf':
            raise ValueError("NystroemSVC supports only kernel='rbf'")
        inner = Pipeline([
            ("nystroem", Nystroem(kernel="rbf", gamma=self._resolved_gamma(X),
                                  n_components=min(self.n_components, len(X)),
                                  random_state=self.random_state)),
            ("svc", LinearSVC(C=self.C, class_weight=self.class_weight, dual="auto",
                              max_iter=self.max_iter, random_state=self.random_state)),
        ])
        if self.probability:
            model = CalibratedClassifierCV(estimator=inner, method="sigmoid", cv=5, ensemble=False)
        else:
            model = inner
        model.fit(X, y, **({'sample_weight': sample_weight} if sample_weight is not None else {}))
        self.model_ = model
        self.classes_ = model.classes_
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def _svm(self):
        return self.model_.calibrated_classifiers_[0].estimator if self.probability else self.model_

    def decision_function(self, X):
        return self._svm().decision_function(X)

    def predict(self, X):
        return self.model_.predict(X)

    def _has_proba(self):
        return bool(self.probability)

    @available_if(_has_proba)
    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class Classifiers:
    """
    Classifier instances plus Grid Search lists and Random Search distributions.
    """

    def __init__(self):
        """Initialize classifiers, discrete grids, and Random Search distributions."""
        self.classifiers = self.initialize_classifiers()
        self.param_grids = self.initialize_param_grids()
        self.param_distributions = self.initialize_param_distributions()

    def initialize_classifiers(self) -> Dict[str, Any]:
        """Return classifier instances with default configurations."""
        # tol is sklearn's 1e-4. A looser stop (tol=0.1) ends lbfgs/saga in a few
        # iterations, so the C grid does not change the fitted model.
        return {
            "Logistic Regression": LogisticRegression(max_iter=10000, tol=1e-4, random_state=SEED),
            "Lasso Regression": LogisticRegression(
                penalty='l1', solver='saga', max_iter=10000, tol=1e-4, random_state=SEED,
            ),
            "Elastic Net": LogisticRegression(
                penalty='elasticnet', l1_ratio=0.5, solver='saga',
                max_iter=10000, tol=1e-4, random_state=SEED,
            ),
            "Decision Tree": DecisionTreeClassifier(random_state=SEED),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Support Vector Classifier": SVC(probability=True, max_iter=1_000_000, random_state=SEED),
            "Random Forest": RandomForestClassifier(max_depth=4, random_state=SEED),
            "AdaBoost": AdaBoostClassifier(random_state=SEED),
            "Extra Trees": ExtraTreesClassifier(random_state=SEED),
            'Bagging': BaggingClassifier(random_state=SEED),
            'Gradient Boosting': GradientBoostingClassifier(random_state=SEED),
            'XGBoost': xgb.XGBClassifier(random_state=SEED),
            'Naive Bayes': GaussianNB(),
            'Multi-Layer Perceptron': MLPClassifier(max_iter=1000, random_state=SEED),
            'Stacking': StackingClassifier(
                estimators=[
                    ('rf', RandomForestClassifier(n_estimators=100, random_state=SEED)),
                    ('gb', GradientBoostingClassifier(random_state=SEED)),
                    ('svc', SVC(probability=True, max_iter=1_000_000, random_state=SEED))
                ],
                final_estimator=LogisticRegression(random_state=SEED)
            )
        }

    def initialize_param_grids(self) -> Dict[str, Dict[str, Any]]:
        """
        Curated large-but-safe Grid Search spaces centered on library defaults.

        Each list includes the typical sklearn / XGBoost default where applicable so
        exhaustive search stays practical (tens to low hundreds of combos, not thousands).
        """
        # Shared ensemble knobs around defaults (RF/ET/Bagging/GBM/XGB defaults = 100 trees).
        n_estimators_ensemble = [50, 100, 200]
        n_estimators_bagging = [10, 50, 100]  # BaggingClassifier default = 10
        n_estimators_adaboost = [50, 100, 200]  # AdaBoost default = 50

        return {
            # LogisticRegression defaults: C=1.0, penalty=l2, solver=lbfgs
            "Logistic Regression": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "classifier__penalty": ['l2'],
                "classifier__solver": ['lbfgs'],
            },
            # L1 logistic via saga (QuadML "Lasso"); C default = 1.0
            "Lasso Regression": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "classifier__solver": ['saga'],
            },
            # Elastic-net logistic: C=1.0, l1_ratio=0.5
            "Elastic Net": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "classifier__l1_ratio": [0.15, 0.5, 0.85],
                "classifier__solver": ['saga'],
            },
            # DecisionTree defaults: max_depth=None, criterion=gini, min_samples_split=2, leaf=1
            "Decision Tree": {
                "classifier__max_depth": [None, 5, 10, 20],
                "classifier__criterion": ['gini', 'entropy'],
                "classifier__min_samples_split": [2, 10],
                "classifier__min_samples_leaf": [1, 4],
            },
            # KNeighbors defaults: n_neighbors=5, weights=uniform, metric=minkowski
            "K-Nearest Neighbors": {
                "classifier__n_neighbors": [3, 5, 7, 11, 15, 20, 25, 30, 35, 40],
                "classifier__weights": ['uniform', 'distance'],
                "classifier__metric": ['minkowski', 'euclidean', 'manhattan'],
            },
            # SVC defaults: C=1.0, gamma='scale', kernel='rbf' (linear kept as safe alternative)
            "Support Vector Classifier": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__gamma": ['scale', 'auto', 0.01, 0.1],
                "classifier__kernel": ['rbf'],
            },
            # RandomForest defaults: n_estimators=100, max_features='sqrt', depth=None, gini, split=2, leaf=1
            "Random Forest": {
                "classifier__n_estimators": n_estimators_ensemble,
                "classifier__max_features": ['sqrt', 'log2'],
                "classifier__min_samples_split": [2, 10],
                "classifier__min_samples_leaf": [1, 4],
                "classifier__max_depth": [None, 10, 20],
                "classifier__criterion": ['gini', 'entropy'],
            },
            # AdaBoost defaults: n_estimators=50, learning_rate=1.0, stump estimator
            "AdaBoost": {
                "classifier__n_estimators": n_estimators_adaboost,
                "classifier__learning_rate": [0.1, 0.5, 1.0],
                "classifier__estimator": [
                    DecisionTreeClassifier(max_depth=1, random_state=SEED),
                    DecisionTreeClassifier(max_depth=2, random_state=SEED),
                ],
            },
            # ExtraTrees: same defaults family as RF
            "Extra Trees": {
                "classifier__n_estimators": n_estimators_ensemble,
                "classifier__max_features": ['sqrt', 'log2'],
                "classifier__max_depth": [None, 10, 20],
                "classifier__min_samples_split": [2, 10],
            },
            # Bagging defaults: n_estimators=10, max_samples=1.0, max_features=1.0
            "Bagging": {
                "classifier__n_estimators": n_estimators_bagging,
                "classifier__max_samples": [0.5, 0.8, 1.0],
                "classifier__max_features": [0.5, 0.8, 1.0],
            },
            # GradientBoosting defaults: n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0
            "Gradient Boosting": {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1, 0.2],
                "classifier__max_depth": [2, 3, 5],
                "classifier__subsample": [0.8, 1.0],
            },
            # XGBClassifier defaults: n_estimators=100, learning_rate=0.3, max_depth=6, subsample=1, colsample=1, gamma=0
            "XGBoost": {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.1, 0.3],
                "classifier__max_depth": [3, 6],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
            # GaussianNB default: var_smoothing=1e-9
            "Naive Bayes": {
                "classifier__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
            },
            # MLPClassifier defaults: hidden=(100,), activation=relu, alpha=1e-4, learning_rate=constant
            "Multi-Layer Perceptron": {
                "classifier__hidden_layer_sizes": [(100,), (50, 50), (100, 50)],
                "classifier__activation": ['relu', 'tanh'],
                "classifier__alpha": [0.0001, 0.001],
                "classifier__learning_rate": ['constant', 'adaptive'],
            },
            # Final estimator is LogisticRegression (lbfgs), so l2 only; C default = 1.0
            "Stacking": {
                "classifier__final_estimator__C": [0.1, 1.0, 10.0],
                "classifier__final_estimator__penalty": ['l2'],
            },
        }

    def initialize_param_distributions(self) -> Dict[str, Any]:
        """
        Random Search spaces: scipy distributions for continuous/integer knobs.

        Bounds match Grid Search endpoints (Balanced). Categoricals stay lists.
        SVC uses a list-of-dicts so symbolic and numeric ``gamma`` are not mixed.
        Depths that include ``None`` stay as discrete lists so unlimited depth
        remains selectable without invalidating ``randint``.
        """
        return {
            "Logistic Regression": {
                "classifier__C": loguniform(0.01, 100.0),
                "classifier__penalty": ['l2'],
                "classifier__solver": ['lbfgs'],
            },
            "Lasso Regression": {
                "classifier__C": loguniform(0.01, 100.0),
                "classifier__solver": ['saga'],
            },
            "Elastic Net": {
                "classifier__C": loguniform(0.01, 100.0),
                # scipy.stats.uniform(loc, scale) on [0.05, 0.95]
                "classifier__l1_ratio": uniform(0.05, 0.90),
                "classifier__solver": ['saga'],
            },
            "Decision Tree": {
                "classifier__max_depth": [None] + list(range(5, 21)),
                "classifier__criterion": ['gini', 'entropy'],
                "classifier__min_samples_split": randint(2, 21),
                "classifier__min_samples_leaf": randint(1, 11),
            },
            "K-Nearest Neighbors": {
                "classifier__n_neighbors": randint(3, 41),
                "classifier__weights": ['uniform', 'distance'],
                "classifier__metric": ['minkowski', 'euclidean', 'manhattan'],
            },
            # Symbolic gamma vs numeric gamma must not share one distribution entry.
            "Support Vector Classifier": [
                {
                    "classifier__C": loguniform(0.1, 10.0),
                    "classifier__gamma": ['scale', 'auto'],
                    "classifier__kernel": ['rbf'],
                },
                {
                    "classifier__C": loguniform(0.1, 10.0),
                    "classifier__gamma": loguniform(0.01, 0.1),
                    "classifier__kernel": ['rbf'],
                },
            ],
            "Random Forest": {
                "classifier__n_estimators": randint(50, 201),
                "classifier__max_features": ['sqrt', 'log2'],
                "classifier__min_samples_split": randint(2, 11),
                "classifier__min_samples_leaf": randint(1, 5),
                "classifier__max_depth": [None] + list(range(5, 21)),
                "classifier__criterion": ['gini', 'entropy'],
            },
            "AdaBoost": {
                "classifier__n_estimators": randint(50, 201),
                "classifier__learning_rate": loguniform(0.1, 1.0),
                "classifier__estimator": [
                    DecisionTreeClassifier(max_depth=1, random_state=SEED),
                    DecisionTreeClassifier(max_depth=2, random_state=SEED),
                ],
            },
            "Extra Trees": {
                "classifier__n_estimators": randint(50, 201),
                "classifier__max_features": ['sqrt', 'log2'],
                "classifier__max_depth": [None] + list(range(5, 21)),
                "classifier__min_samples_split": randint(2, 11),
            },
            "Bagging": {
                "classifier__n_estimators": randint(10, 101),
                "classifier__max_samples": uniform(0.5, 0.5),  # [0.5, 1.0]
                "classifier__max_features": uniform(0.5, 0.5),
            },
            "Gradient Boosting": {
                "classifier__n_estimators": randint(100, 201),
                "classifier__learning_rate": loguniform(0.05, 0.2),
                "classifier__max_depth": randint(2, 6),
                "classifier__subsample": uniform(0.8, 0.2),  # [0.8, 1.0]
            },
            "XGBoost": {
                "classifier__n_estimators": randint(100, 201),
                "classifier__learning_rate": loguniform(0.1, 0.3),
                "classifier__max_depth": randint(3, 7),
                "classifier__subsample": uniform(0.8, 0.2),
                "classifier__colsample_bytree": uniform(0.8, 0.2),
            },
            "Naive Bayes": {
                "classifier__var_smoothing": loguniform(1e-9, 1e-6),
            },
            "Multi-Layer Perceptron": {
                "classifier__hidden_layer_sizes": [(100,), (50, 50), (100, 50)],
                "classifier__activation": ['relu', 'tanh'],
                "classifier__alpha": loguniform(0.0001, 0.001),
                "classifier__learning_rate": ['constant', 'adaptive'],
            },
            "Stacking": {
                "classifier__final_estimator__C": loguniform(0.1, 10.0),
                "classifier__final_estimator__penalty": ['l2'],
            },
        }

    def get_param_distributions(
        self,
        clf_name: str,
        search_budget_profile: Optional[str] = None,
    ) -> Any:
        """Deep-copied, budget-scaled Random Search space for one classifier."""
        raw = self.param_distributions.get(clf_name)
        if raw is None:
            return {}
        return apply_search_budget_to_param_distributions(
            deepcopy(raw),
            search_budget_profile,
        )


def run_classifier_training(input_path, output_path=None, classifier_name='AdaBoost', target_column=None, test_size=0.2, random_state=SEED, **kwargs):
    """
    For GUI: train a classifier and save the model or results.

    input_path is a csv/xlsx file; output_path is optional. test_size is the test
    fraction, random_state seeds the split, kwargs go to the classifier.
    Returns the output path; raises ValueError for an invalid target_column or
    unknown classifier.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split
    import pickle
    df = pd.read_csv(input_path)
    if target_column is None or target_column not in df.columns:
        raise ValueError('You must specify a valid target_column present in the data.')
    X = df.drop(columns=[target_column])
    y = df[target_column]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    clf_manager = Classifiers()
    if classifier_name not in clf_manager.classifiers:
        raise ValueError(f'Classifier {classifier_name} not found. Available: {list(clf_manager.classifiers.keys())}')
    clf = clf_manager.classifiers[classifier_name]
    clf.set_params(**kwargs)
    clf.fit(X_train, y_train)
    # Save the trained model
    if output_path is None:
        output_path = 'GUI/Results/trained_model.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(clf, f)
    return output_path
