# -*- coding: utf-8 -*-
"""Youden decision threshold from out-of-fold Train probabilities."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import recall_score
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    train_test_split,
)

from classification.classification_threshold import (
    DECISION_THRESHOLD_PREVALENCE,
    DECISION_THRESHOLD_YOUDEN,
    oof_cv_splitter,
    oof_effective_prior_threshold,
    oof_youden_threshold,
    youden_threshold_from_scores,
)


def _overfit_split():
    X, y = make_classification(
        n_samples=400, n_features=10, n_informative=4, flip_y=0.15,
        weights=[0.7, 0.3], random_state=0,
    )
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


class TestOofYoudenThreshold(unittest.TestCase):
    def test_extratrees_cut_stays_below_one(self):
        X_tr, X_te, y_tr, y_te = _overfit_split()
        model = ExtraTreesClassifier(n_estimators=100, random_state=0).fit(X_tr, y_tr)
        in_sample = youden_threshold_from_scores(y_tr, model.predict_proba(X_tr)[:, 1], 1)
        self.assertGreaterEqual(in_sample, 0.9)

        p_t, source = oof_youden_threshold(
            ExtraTreesClassifier(n_estimators=100, random_state=0), X_tr, y_tr,
            cv=StratifiedKFold(5, shuffle=True, random_state=0), classes=[0, 1],
        )
        self.assertTrue(source.startswith('out-of-fold'), source)
        self.assertLess(p_t, 0.8)
        recall_oof = recall_score(y_te, (model.predict_proba(X_te)[:, 1] >= p_t).astype(int))
        recall_in = recall_score(y_te, (model.predict_proba(X_te)[:, 1] >= in_sample).astype(int))
        self.assertGreater(recall_oof, recall_in)
        self.assertGreater(recall_oof, 0.5)

    def test_constant_scores_fall_back_to_half(self):
        X_tr, _X_te, y_tr, _y_te = _overfit_split()
        p_t, source = oof_youden_threshold(
            DummyClassifier(strategy='prior'), X_tr, y_tr,
            cv=StratifiedKFold(5, shuffle=True, random_state=0), classes=[0, 1],
        )
        self.assertEqual(p_t, 0.5)
        self.assertTrue(source.startswith('fallback 0.5'), source)

    def test_too_few_per_class_falls_back(self):
        X = np.arange(10, dtype=float).reshape(-1, 1)
        y = np.array([0] * 9 + [1])
        p_t, source = oof_youden_threshold(
            DummyClassifier(), X, y, cv=StratifiedKFold(5), classes=[0, 1],
        )
        self.assertEqual(p_t, 0.5)
        self.assertIn('too few samples', source)


class TestOofCvSplitter(unittest.TestCase):
    def test_partition_splitters_reused(self):
        y = np.array([0, 1] * 20)
        for cv in (KFold(5), StratifiedKFold(5), LeaveOneOut()):
            self.assertIs(oof_cv_splitter(cv, y), cv)

    def test_shuffle_splits_replaced_by_stratified_kfold(self):
        y = np.array([0, 1] * 20)
        for cv in (ShuffleSplit(4, random_state=0), StratifiedShuffleSplit(4, random_state=0)):
            out = oof_cv_splitter(cv, y)
            self.assertIsInstance(out, StratifiedKFold)
            self.assertEqual(out.get_n_splits(), 4)

    def test_folds_capped_by_minority_count(self):
        y = np.array([0] * 20 + [1] * 3)
        out = oof_cv_splitter(ShuffleSplit(5), y)
        self.assertEqual(out.get_n_splits(), 3)


class TestSearchUsesOofThreshold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import Pipeline

        cls.mod = mod
        X_tr, X_te, y_tr, y_te = _overfit_split()
        cls.data = (X_tr, X_te, y_tr, y_te)
        pipe = Pipeline([('classifier', ExtraTreesClassifier(n_estimators=50, random_state=0))])
        cls.search = GridSearchCV(pipe, {'classifier__max_depth': [None]}, cv=ShuffleSplit(5, random_state=0))
        cls.search.fit(X_tr, y_tr)

    def _probe(self, mode):
        X_tr, _X_te, y_tr, _y_te = self.data
        probe = self.mod.SearchMethod.__new__(self.mod.SearchMethod)
        probe.problem_type = 'binary'
        probe.class_names = [0, 1]
        probe.decision_threshold_mode = mode
        probe.decision_threshold_manual = None
        probe.imbalance_handling_active = False
        probe.X_train, probe.y_train = X_tr, y_tr
        probe._combo_decision_threshold = None
        probe._combo_decision_threshold_rule = None
        probe._combo_decision_threshold_source = None
        return probe

    def test_youden_cut_set_before_train_eval_and_not_retuned(self):
        X_tr, _X_te, y_tr, _y_te = self.data
        probe = self._probe(DECISION_THRESHOLD_YOUDEN)
        probe._resolve_oof_decision_threshold(self.search, self.search.cv)
        p_t = probe._combo_decision_threshold
        self.assertLess(p_t, 0.8)
        self.assertIn('StratifiedKFold', probe._combo_decision_threshold_source)

        proba = self.search.predict_proba(X_tr)
        y_pred = probe._apply_binary_hard_labels(
            proba.argmax(axis=1), proba, y_true=y_tr,
            freeze_from_train=False, estimator=self.search,
        )
        self.assertEqual(probe._combo_decision_threshold, p_t)
        np.testing.assert_array_equal(y_pred, (proba[:, 1] >= p_t).astype(int))
        fields = probe._decision_threshold_result_fields()
        self.assertEqual(fields['Decision Threshold'], p_t)
        self.assertTrue(fields['Decision Threshold Source'].startswith('out-of-fold'))

    def test_prevalence_mode_unchanged(self):
        X_tr, _X_te, y_tr, _y_te = self.data
        probe = self._probe(DECISION_THRESHOLD_PREVALENCE)
        probe.imbalance_handling_active = False
        probe._resolve_oof_decision_threshold(self.search, self.search.cv)
        self.assertIsNone(probe._combo_decision_threshold)

        proba = self.search.predict_proba(X_tr)
        probe._apply_binary_hard_labels(
            proba.argmax(axis=1), proba, y_true=y_tr,
            freeze_from_train=False, estimator=self.search,
        )
        self.assertAlmostEqual(probe._combo_decision_threshold, float(np.mean(y_tr == 1)))
        self.assertEqual(probe._combo_decision_threshold_source, 'Train prevalence')

    def test_prevalence_mode_flag_alone_does_not_use_effective_prior(self):
        # imbalance_handling_active is not enough without pipeline rebalancing.
        X_tr, _X_te, y_tr, _y_te = self.data
        probe = self._probe(DECISION_THRESHOLD_PREVALENCE)
        probe.imbalance_handling_active = True
        probe._resolve_oof_decision_threshold(self.search, self.search.cv)
        self.assertIsNone(probe._combo_decision_threshold)

    def test_prevalence_with_class_weight_uses_effective_prior(self):
        # class_weight on the fitted pipeline triggers effective prior even if
        # the global imbalance mode flag is off.
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import Pipeline

        X_tr, _X_te, y_tr, _y_te = self.data
        pipe = Pipeline([
            ('classifier', ExtraTreesClassifier(
                n_estimators=50, random_state=0, class_weight='balanced',
            )),
        ])
        search = GridSearchCV(
            pipe, {'classifier__max_depth': [None]},
            cv=ShuffleSplit(5, random_state=0),
        )
        search.fit(X_tr, y_tr)

        probe = self._probe(DECISION_THRESHOLD_PREVALENCE)
        probe.imbalance_handling_active = False
        probe._resolve_oof_decision_threshold(search, search.cv)
        p_t = probe._combo_decision_threshold
        self.assertIsNotNone(p_t)
        self.assertIn('effective prior', probe._combo_decision_threshold_source)
        # Frozen cut is reused (not retuned to raw prevalence on apply).
        proba = search.predict_proba(X_tr)
        probe._apply_binary_hard_labels(
            proba.argmax(axis=1), proba, y_true=y_tr,
            freeze_from_train=False, estimator=search,
        )
        self.assertAlmostEqual(probe._combo_decision_threshold, p_t)
        label_prev = float(np.mean(y_tr == 1))
        from classification.classification_threshold import resolve_train_decision_threshold
        p_in, _ = resolve_train_decision_threshold(
            DECISION_THRESHOLD_PREVALENCE,
            y_true=y_tr,
            y_score=np.full(len(y_tr), 0.46),
            pos_label=1,
            probabilities_rebalanced=True,
        )
        self.assertAlmostEqual(p_in, 0.46)
        self.assertNotAlmostEqual(p_in, label_prev, places=2)
        p_oof, source = oof_effective_prior_threshold(
            DummyClassifier(strategy='prior'), X_tr, y_tr,
            cv=StratifiedKFold(5, shuffle=True, random_state=0), classes=[0, 1],
        )
        self.assertTrue(0.0 < p_oof < 1.0)
        self.assertTrue(
            'effective prior' in source or 'prevalence' in source,
            source,
        )


if __name__ == '__main__':
    unittest.main()
