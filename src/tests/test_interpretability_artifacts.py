# -*- coding: utf-8 -*-
"""Tests for shared.interpretability.interpretability_artifacts."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.interpretability.interpretability_artifacts import (  # noqa: E402
    EXPLAINER_PREPARE_METHODS,
    SESSION_ON_DEMAND_METHODS,
    build_interpret_session_cache_key,
    build_interpret_session_entry,
    classification_search_export_stem,
    interpret_plot_config_panel,
    is_valid_interpret_session_entry,
    method_requires_explainer_prepare,
    normalize_interpret_path,
    resolve_classification_interpretability_artifacts,
    resolve_interpretability_artifacts_for_stem,
    resolve_survival_interpretability_artifacts,
)


def _sample_row() -> dict:
    return {
        'Classifier': 'KNN',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_median',
    }


def _sample_survival_row() -> dict:
    return {
        'Survival Model': 'Cox PH',
        'Feature Selection': 'Select K Best',
        'Scaling Method': 'Standard Scaler',
        'Imputation Algorithm': 'Simple Imputation_median',
    }


class TestSurvivalArtifactPaths(unittest.TestCase):
    def test_resolves_survival_export_layout(self):
        row = _sample_survival_row()
        with tempfile.TemporaryDirectory() as root:
            from shared.results.abbreviations import safe_pipeline_filename_stem, prepare_pipeline_row_data

            stem = safe_pipeline_filename_stem(prepare_pipeline_row_data(row), 'survival')
            model_dir = os.path.join(root, 'Cox PH')
            os.makedirs(model_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))

            pkl_path = os.path.join(root, 'pkl_files', f'{stem}.pkl')
            train_csv = os.path.join(model_dir, f'{stem} selected features train.csv')
            test_csv = os.path.join(model_dir, f'{stem} selected features test.csv')
            for path in (pkl_path, train_csv, test_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            artifacts = resolve_survival_interpretability_artifacts(root, row)
            self.assertTrue(artifacts.is_complete)
            self.assertEqual(artifacts.pkl_path, pkl_path)
            self.assertEqual(artifacts.train_csv_path, train_csv)
            self.assertEqual(artifacts.test_csv_path, test_csv)

    def test_resolve_survival_by_stem_from_pipeline_results(self):
        row = _sample_survival_row()
        with tempfile.TemporaryDirectory() as root:
            from shared.results.abbreviations import safe_pipeline_filename_stem, prepare_pipeline_row_data

            stem = safe_pipeline_filename_stem(prepare_pipeline_row_data(row), 'survival')
            model_dir = os.path.join(root, 'Cox PH')
            os.makedirs(model_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))
            for path in (
                os.path.join(root, 'pkl_files', f'{stem}.pkl'),
                os.path.join(model_dir, f'{stem} selected features train.csv'),
                os.path.join(model_dir, f'{stem} selected features test.csv'),
            ):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            pipeline_results = [{'type': 'csv', 'data': row, 'pipeline_id': stem}]
            resolved = resolve_interpretability_artifacts_for_stem(
                root, stem, pipeline_results, mode='survival',
            )
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertTrue(resolved.is_complete)


class TestClassificationArtifactPaths(unittest.TestCase):
    def test_resolves_abbreviated_export_layout(self):
        row = _sample_row()
        with tempfile.TemporaryDirectory() as root:
            from shared.results.abbreviations import safe_pipeline_filename_stem, prepare_pipeline_row_data

            stem = safe_pipeline_filename_stem(prepare_pipeline_row_data(row), 'classification')
            clf_dir = os.path.join(root, 'KNN')
            os.makedirs(clf_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))

            pkl_path = os.path.join(root, 'pkl_files', f'{stem}.pkl')
            train_csv = os.path.join(clf_dir, f'{stem} selected features train.csv')
            test_csv = os.path.join(clf_dir, f'{stem} selected features test.csv')
            for path in (pkl_path, train_csv, test_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            artifacts = resolve_classification_interpretability_artifacts(root, row)
            self.assertTrue(artifacts.is_complete)
            self.assertEqual(artifacts.pkl_path, pkl_path)
            self.assertEqual(artifacts.train_csv_path, train_csv)
            self.assertEqual(artifacts.test_csv_path, test_csv)
            self.assertEqual(artifacts.pipeline_stem, stem)
            self.assertIsNone(artifacts.external_csv_path)

    def test_resolves_optional_external_selected_features_csv(self):
        row = _sample_row()
        with tempfile.TemporaryDirectory() as root:
            from shared.results.abbreviations import safe_pipeline_filename_stem, prepare_pipeline_row_data

            stem = safe_pipeline_filename_stem(prepare_pipeline_row_data(row), 'classification')
            clf_dir = os.path.join(root, 'KNN')
            ext_dir = os.path.join(root, 'external_folder', 'KNN')
            os.makedirs(clf_dir)
            os.makedirs(ext_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))

            pkl_path = os.path.join(root, 'pkl_files', f'{stem}.pkl')
            train_csv = os.path.join(clf_dir, f'{stem} selected features train.csv')
            test_csv = os.path.join(clf_dir, f'{stem} selected features test.csv')
            external_csv = os.path.join(ext_dir, f'{stem} selected features external.csv')
            for path in (pkl_path, train_csv, test_csv, external_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            artifacts = resolve_classification_interpretability_artifacts(root, row)
            self.assertTrue(artifacts.is_complete)
            self.assertEqual(artifacts.external_csv_path, external_csv)

    def test_resolves_when_csv_includes_cleaning_but_export_stem_does_not(self):
        """Search saves files without cleaning prefix; Final_Results.csv includes cleaning."""
        row = {
            'Classifier': 'KNN',
            'Cleaning Method': 'Interquartile Range',
            'Feature Selection': 'Select K Best',
            'Scaling Method': 'Standard Scaler',
            'Imputation Algorithm': 'Simple Imputation_median',
        }
        export_stem = classification_search_export_stem(row)
        self.assertNotIn('IQR', export_stem)

        with tempfile.TemporaryDirectory() as root:
            clf_dir = os.path.join(root, 'KNN')
            os.makedirs(clf_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))

            pkl_path = os.path.join(root, 'pkl_files', f'{export_stem}.pkl')
            train_csv = os.path.join(clf_dir, f'{export_stem} selected features train.csv')
            test_csv = os.path.join(clf_dir, f'{export_stem} selected features test.csv')
            for path in (pkl_path, train_csv, test_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            artifacts = resolve_classification_interpretability_artifacts(root, row)
            self.assertTrue(artifacts.is_complete)
            self.assertEqual(artifacts.pkl_path, pkl_path)
            self.assertEqual(artifacts.train_csv_path, train_csv)
            self.assertEqual(artifacts.test_csv_path, test_csv)

    def test_reports_missing_files(self):
        with tempfile.TemporaryDirectory() as root:
            artifacts = resolve_classification_interpretability_artifacts(root, _sample_row())
            self.assertFalse(artifacts.is_complete)
            self.assertEqual(len(artifacts.missing), 3)
            self.assertIn('model (.pkl)', artifacts.missing_message())

    def test_complete_with_train_and_external_without_test(self):
        row = _sample_row()
        with tempfile.TemporaryDirectory() as root:
            export_stem = classification_search_export_stem(row)
            clf_dir = os.path.join(root, 'KNN')
            ext_dir = os.path.join(root, 'external_folder', 'KNN')
            os.makedirs(clf_dir)
            os.makedirs(ext_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))

            pkl_path = os.path.join(root, 'pkl_files', f'{export_stem}.pkl')
            train_csv = os.path.join(clf_dir, f'{export_stem} selected features train.csv')
            external_csv = os.path.join(ext_dir, f'{export_stem} selected features external.csv')
            for path in (pkl_path, train_csv, external_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            artifacts = resolve_classification_interpretability_artifacts(root, row)
            self.assertTrue(artifacts.is_complete)
            self.assertEqual(artifacts.pkl_path, pkl_path)
            self.assertEqual(artifacts.train_csv_path, train_csv)
            self.assertIsNone(artifacts.test_csv_path)
            self.assertEqual(artifacts.external_csv_path, external_csv)

    def test_train_only_without_holdout_is_incomplete(self):
        row = _sample_row()
        with tempfile.TemporaryDirectory() as root:
            export_stem = classification_search_export_stem(row)
            clf_dir = os.path.join(root, 'KNN')
            os.makedirs(clf_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))
            pkl_path = os.path.join(root, 'pkl_files', f'{export_stem}.pkl')
            train_csv = os.path.join(clf_dir, f'{export_stem} selected features train.csv')
            for path in (pkl_path, train_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            artifacts = resolve_classification_interpretability_artifacts(root, row)
            self.assertFalse(artifacts.is_complete)
            self.assertIn('testing or external features CSV', artifacts.missing_message())

    def test_resolve_by_stem_from_pipeline_results(self):
        row = _sample_row()
        with tempfile.TemporaryDirectory() as root:
            from shared.results.abbreviations import safe_pipeline_filename_stem, prepare_pipeline_row_data

            stem = safe_pipeline_filename_stem(prepare_pipeline_row_data(row), 'classification')
            clf_dir = os.path.join(root, 'KNN')
            os.makedirs(clf_dir)
            os.makedirs(os.path.join(root, 'pkl_files'))
            pkl_path = os.path.join(root, 'pkl_files', f'{stem}.pkl')
            train_csv = os.path.join(clf_dir, f'{stem} selected features train.csv')
            test_csv = os.path.join(clf_dir, f'{stem} selected features test.csv')
            for path in (pkl_path, train_csv, test_csv):
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write('')

            pipeline_results = [{'type': 'csv', 'data': row, 'pipeline_id': stem}]
            resolved = resolve_interpretability_artifacts_for_stem(root, stem, pipeline_results)
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertTrue(resolved.is_complete)


class TestSessionCacheContract(unittest.TestCase):
    def test_explainer_vs_on_demand_methods(self):
        self.assertIn('SHAP', EXPLAINER_PREPARE_METHODS)
        self.assertIn('Permutation Importance', SESSION_ON_DEMAND_METHODS)
        self.assertTrue(method_requires_explainer_prepare('Kernel SHAP'))
        self.assertFalse(method_requires_explainer_prepare('ICE'))

    def test_build_and_validate_session_entry(self):
        sentinel = object()
        entry = build_interpret_session_entry(
            sentinel,
            feature_names=['a', 'b'],
            method='SHAP',
            max_features=20,
            gui_mode='classification',
        )
        self.assertTrue(is_valid_interpret_session_entry(entry))
        self.assertIs(entry['interpret'], sentinel)
        self.assertEqual(entry['feature_names'], ['a', 'b'])
        self.assertEqual(entry['method'], 'SHAP')
        self.assertEqual(entry['max_features'], 20)
        self.assertFalse(is_valid_interpret_session_entry({}))

    def test_method_requires_explainer_prepare(self):
        from shared.interpretability.interpretability_artifacts import method_requires_explainer_prepare

        self.assertTrue(method_requires_explainer_prepare('SHAP'))
        self.assertTrue(method_requires_explainer_prepare('Kernel SHAP'))
        self.assertFalse(method_requires_explainer_prepare('Permutation Importance'))

    def test_method_uses_session_on_demand(self):
        from shared.interpretability.interpretability_artifacts import method_uses_session_on_demand

        self.assertTrue(method_uses_session_on_demand('Permutation Importance'))
        self.assertTrue(method_uses_session_on_demand('Partial Dependence Plot'))
        self.assertTrue(method_uses_session_on_demand('ICE'))
        self.assertFalse(method_uses_session_on_demand('SHAP'))
        self.assertFalse(method_uses_session_on_demand('LIME'))


class TestInterpretabilitySessionCacheKey(unittest.TestCase):
    def test_cache_key_normalizes_paths(self):
        with tempfile.TemporaryDirectory() as root:
            pkl = os.path.join(root, 'model.pkl')
            train = os.path.join(root, 'train.csv')
            test = os.path.join(root, 'test.csv')
            key_a = build_interpret_session_cache_key(pkl, train, test, 'SHAP', 'classification')
            key_b = build_interpret_session_cache_key(
                os.path.normpath(pkl),
                os.path.normpath(train),
                os.path.normpath(test),
                'SHAP',
                'classification',
            )
            self.assertEqual(key_a, key_b)

    def test_cache_key_differs_by_method_not_plot_type(self):
        with tempfile.TemporaryDirectory() as root:
            pkl = os.path.join(root, 'model.pkl')
            train = os.path.join(root, 'train.csv')
            test = os.path.join(root, 'test.csv')
            shap_key = build_interpret_session_cache_key(
                pkl, train, test, 'SHAP', 'classification',
            )
            lime_key = build_interpret_session_cache_key(
                pkl, train, test, 'LIME', 'classification',
            )
            self.assertNotEqual(shap_key, lime_key)
            self.assertEqual(len(shap_key), 6)

    def test_cache_key_includes_external_path(self):
        with tempfile.TemporaryDirectory() as root:
            pkl = os.path.join(root, 'model.pkl')
            train = os.path.join(root, 'train.csv')
            test = os.path.join(root, 'test.csv')
            external = os.path.join(root, 'external.csv')
            key_none = build_interpret_session_cache_key(
                pkl, train, test, 'SHAP', 'classification',
            )
            key_ext = build_interpret_session_cache_key(
                pkl, train, test, 'SHAP', 'classification', external,
            )
            self.assertNotEqual(key_none, key_ext)
            self.assertEqual(key_none[5], '')
            self.assertTrue(key_ext[5])

    def test_normalize_interpret_path_empty(self):
        self.assertEqual(normalize_interpret_path(''), '')
        self.assertEqual(normalize_interpret_path('   '), '')


class TestInterpretPlotConfigPanel(unittest.TestCase):
    def test_panel_mapping(self):
        self.assertEqual(interpret_plot_config_panel('SHAP'), 'shap')
        self.assertEqual(interpret_plot_config_panel('Kernel SHAP'), 'shap')
        self.assertEqual(interpret_plot_config_panel('LIME'), 'lime')
        self.assertEqual(interpret_plot_config_panel('Permutation Importance'), 'permutation')
        self.assertEqual(interpret_plot_config_panel('Partial Dependence Plot'), 'pdp_ice')
        self.assertEqual(interpret_plot_config_panel('ICE'), 'pdp_ice')
        self.assertEqual(interpret_plot_config_panel('SurvivalLIME'), 'survival_lime')
        self.assertEqual(interpret_plot_config_panel('SurvSHAP'), 'shap')
        self.assertIsNone(interpret_plot_config_panel('Cox Coefficients'))
        self.assertIsNone(interpret_plot_config_panel('AFT Acceleration Factors'))


class TestMulticlassInterpretabilityMethods(unittest.TestCase):
    def test_multiclass_excludes_pdp_and_ice(self):
        from shared.app.survival_loader import get_interpretability_methods

        binary_methods = get_interpretability_methods('classification', is_multiclass=False)
        multi_methods = get_interpretability_methods('classification', is_multiclass=True)
        self.assertIn('Partial Dependence Plot', binary_methods)
        self.assertIn('ICE', binary_methods)
        self.assertNotIn('Partial Dependence Plot', multi_methods)
        self.assertNotIn('ICE', multi_methods)
        self.assertIn('SHAP', multi_methods)
        self.assertIn('LIME', multi_methods)


class TestInterpretabilityPlotGroupsAllMethods(unittest.TestCase):
    def test_all_classification_methods_have_complete_groups(self):
        from shared.app.survival_loader import (
            get_interpretability_methods,
            get_interpretability_plot_groups,
            get_plot_configs,
        )

        for method in get_interpretability_methods('classification'):
            configs = get_plot_configs(method, 'classification')
            config_ids = {entry[3] for entry in configs}
            grouped_ids = {
                pid for _title, ids in get_interpretability_plot_groups(method, 'classification')
                for pid in ids
            }
            self.assertEqual(config_ids, grouped_ids, msg=method)


class TestInterpretabilityMessages(unittest.TestCase):
    def test_export_default_filename_uses_human_label(self):
        from shared.interpretability.interpretability_messages import interpretability_export_default_filename

        name = interpretability_export_default_filename('SHAP', 'shap_summary', 'classification')
        self.assertIn('SHAP', name)
        self.assertIn('Summary', name)

    def test_session_not_ready_includes_method(self):
        from shared.interpretability.interpretability_messages import msg_session_not_ready

        text = msg_session_not_ready('LIME')
        self.assertIn('LIME', text)
        self.assertIn('Prepare Explainer', text)

    def test_popup_title_uses_human_label(self):
        from shared.interpretability.interpretability_messages import interpretability_popup_title

        title = interpretability_popup_title('SHAP', 'shap_summary', 'classification')
        self.assertEqual(title, 'SHAP — Summary Plot')


class TestInterpretabilityPlotGroups(unittest.TestCase):
    def test_shap_plot_groups_cover_all_plots(self):
        from shared.app.survival_loader import (
            get_interpretability_plot_groups,
            get_plot_configs,
            interpretability_plot_label,
        )

        configs = get_plot_configs('SHAP', 'classification')
        config_ids = {entry[3] for entry in configs}
        grouped_ids = {
            pid for _title, ids in get_interpretability_plot_groups('SHAP', 'classification')
            for pid in ids
        }
        self.assertEqual(config_ids, grouped_ids)
        self.assertEqual(
            interpretability_plot_label('SHAP', 'shap_pdp', 'classification'),
            'Dependence Scatter Plot',
        )
        group_titles = [
            title for title, ids in get_interpretability_plot_groups('SHAP', 'classification')
            if ids
        ]
        self.assertEqual(
            group_titles,
            ['Global Explanations', 'Local Explanations', 'Dependence Scatter Plot'],
        )

    def test_classification_shap_decision_global_and_local_sections(self):
        from shared.app.survival_loader import (
            get_interpretability_plot_groups,
            get_plot_configs,
            interpretability_plot_label,
        )

        config_ids = {entry[3] for entry in get_plot_configs('SHAP', 'classification')}
        self.assertIn('shap_decision_global', config_ids)
        self.assertIn('shap_decision', config_ids)

        groups = dict(get_interpretability_plot_groups('SHAP', 'classification'))
        self.assertIn('shap_decision_global', groups['Global Explanations'])
        self.assertIn('shap_decision', groups['Local Explanations'])
        self.assertEqual(
            interpretability_plot_label('SHAP', 'shap_decision_global', 'classification'),
            'Decision Plot',
        )
        self.assertEqual(
            interpretability_plot_label('SHAP', 'shap_decision', 'classification'),
            'Decision Plot',
        )

    def test_regression_shap_decision_global_and_local_sections(self):
        from shared.app.survival_loader import (
            get_interpretability_plot_groups,
            get_plot_configs,
            interpretability_plot_label,
        )

        config_ids = {entry[3] for entry in get_plot_configs('SHAP', 'regression')}
        self.assertIn('shap_decision_global', config_ids)
        self.assertIn('shap_decision', config_ids)

        groups = dict(get_interpretability_plot_groups('SHAP', 'regression'))
        self.assertIn('shap_decision_global', groups['Global Explanations'])
        self.assertIn('shap_decision', groups['Local Explanations'])
        self.assertEqual(
            interpretability_plot_label('SHAP', 'shap_decision_global', 'regression'),
            'Decision Plot',
        )
        self.assertEqual(
            interpretability_plot_label('SHAP', 'shap_decision', 'regression'),
            'Decision Plot',
        )

        kernel_ids = {entry[3] for entry in get_plot_configs('Kernel SHAP', 'regression')}
        self.assertNotIn('shap_decision_global', kernel_ids)

        self.assertNotIn(
            'shap_decision_global',
            {entry[3] for entry in get_plot_configs('SHAP', 'survival')},
        )
        self.assertNotIn(
            'shap_decision_global',
            groups['Local Explanations'],
        )
        self.assertNotIn(
            'shap_decision',
            groups['Global Explanations'],
        )

    def test_lime_global_explanations_section_is_first(self):
        from shared.app.survival_loader import get_interpretability_plot_groups

        group_titles = [
            title for title, ids in get_interpretability_plot_groups('LIME', 'classification')
            if ids
        ]
        self.assertEqual(group_titles, ['Global Explanations', 'Local Explanations'])
        self.assertNotIn('Aggregated Importance', group_titles)

    def test_permutation_has_single_plot(self):
        from shared.app.survival_loader import get_plot_configs

        plots = get_plot_configs('Permutation Importance', 'classification')
        self.assertEqual(len(plots), 1)
        self.assertEqual(plots[0][3], 'perm_plot')

    def test_pdp_and_ice_use_plots_section_title(self):
        from shared.app.survival_loader import get_interpretability_plot_groups

        for method in ('Partial Dependence Plot', 'ICE'):
            titles = [
                title
                for title, ids in get_interpretability_plot_groups(method, 'classification')
                if ids
            ]
            self.assertEqual(titles, ['Plots'], msg=method)
            self.assertNotIn('Other plots', titles)


class TestInterpretabilityManualChecklist(unittest.TestCase):
    def test_regression_checklist_covers_core_workflow(self):
        from tests.interpretability_manual_checklist import (
            INTERPRETABILITY_MANUAL_REGRESSION_CHECKLIST,
        )

        self.assertGreaterEqual(len(INTERPRETABILITY_MANUAL_REGRESSION_CHECKLIST), 10)
        joined = '\n'.join(INTERPRETABILITY_MANUAL_REGRESSION_CHECKLIST)
        self.assertIn('Prepare Explainer', joined)
        self.assertIn('Load files', joined)
        self.assertIn('multi-class', joined.lower())


if __name__ == '__main__':
    unittest.main()
