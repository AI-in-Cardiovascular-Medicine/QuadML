# -*- coding: utf-8 -*-
"""Tests for shared.results.abbreviations."""
from __future__ import annotations

import os
import sys
import unittest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.results.abbreviations import (  # noqa: E402
    abbreviate,
    abbreviate_imputation_label,
    abbreviate_metric_column,
    abbreviate_pipeline_row,
    abbreviate_results_metric_label,
    canonical_method_from_gui_label,
    format_gui_method_label,
    format_imputation_display_abbrev,
    format_export_stem_display,
    format_json_pipeline_header,
    format_labeled_name,
    format_pipeline_row_labeled,
    format_pipeline_component_display,
    format_results_metric_label_full,
    format_results_pipeline_header,
    is_unused_pipeline_stage_value,
    full_name_from_abbrev,
    legacy_search_export_filename_stem,
    normalize_canonical_name,
    pipeline_display_id_from_row,
    pipeline_row_from_search_combo,
    prepare_pipeline_row_data,
    safe_pipeline_filename_stem,
    validate_abbreviation_table,
)


class TestNormalizeCanonicalName(unittest.TestCase):
    def test_scaling_sklearn_alias(self):
        self.assertEqual(normalize_canonical_name('StandardScaler'), 'Standard Scaler')

    def test_legacy_simple_imputation(self):
        self.assertEqual(
            normalize_canonical_name('simple_median'),
            'Simple Imputation_median',
        )


class TestAbbreviate(unittest.TestCase):
    def test_classifier(self):
        self.assertEqual(abbreviate('Logistic Regression', category='classifier'), 'LR')

    def test_regressor(self):
        self.assertEqual(abbreviate('Linear Regression', category='regressor'), 'LinReg')

    def test_survival_model(self):
        self.assertEqual(abbreviate('Cox Proportional Hazards', category='survival_model'), 'CoxPH')

    def test_scaling(self):
        self.assertEqual(abbreviate('Standard Scaler', category='scaling'), 'StdSc')

    def test_feature_selection(self):
        self.assertEqual(abbreviate('Select K Best', category='feature_selection'), 'SKB')

    def test_simple_imputation_with_strategy(self):
        self.assertEqual(
            abbreviate_imputation_label('Simple Imputation_median'),
            'SimpImp_med',
        )

    def test_changed_abbreviations_from_review(self):
        self.assertEqual(abbreviate('AdaBoost', category='classifier'), 'AdaB')
        self.assertEqual(abbreviate('Extra Trees', category='classifier'), 'ExTr')
        self.assertEqual(abbreviate('Stacking', category='classifier'), 'Stk')
        self.assertEqual(abbreviate('Quantile Transformer', category='scaling'), 'QntTr')
        self.assertEqual(abbreviate('Spectral Clustering', category='clustering_model'), 'SpClust')
        self.assertEqual(abbreviate('Select from Model', category='feature_selection'), 'SelMod')
        self.assertEqual(abbreviate('Isolation Forest', category='cleaning'), 'IsoF')


class TestAbbreviateMetricColumn(unittest.TestCase):
    def test_train_split(self):
        self.assertEqual(abbreviate_metric_column('Accuracy Train'), 'Acc Trn')

    def test_pipe_split(self):
        self.assertEqual(
            abbreviate_metric_column('Harrell C-index | Test'),
            'C-index | Tst',
        )

    def test_regression_new_metric_abbreviations(self):
        self.assertEqual(abbreviate_metric_column('Adjusted R² Train'), 'AdjR² Trn')
        self.assertEqual(abbreviate_metric_column('Explained Variance Test'), 'ExpVar Tst')
        self.assertEqual(abbreviate_metric_column('Pearson Corr External'), 'Pearson Ext')
        self.assertEqual(abbreviate_metric_column('Spearman Corr Train'), 'Spearman Trn')
        self.assertEqual(abbreviate_metric_column('CCC Test'), 'CCC Tst')
        self.assertEqual(
            abbreviate_metric_column('Mean Residual (Bias) External'),
            'Bias Ext',
        )


class TestFormatDisplayAbbrev(unittest.TestCase):
    def test_model_abbrev_only(self):
        self.assertEqual(
            format_labeled_name('Logistic Regression', category='classifier'),
            'LR',
        )

    def test_scaling_abbrev_only(self):
        self.assertEqual(
            format_labeled_name('Standard Scaler', category='scaling'),
            'StdSc',
        )

    def test_simple_imputation_strategy(self):
        self.assertEqual(
            format_imputation_display_abbrev('Simple Imputation_median'),
            'SimpImp(med)',
        )

    def test_knn_imputation_without_duplicate_full_name(self):
        self.assertEqual(
            format_imputation_display_abbrev('K-Nearest Neighbors Imputation'),
            'KNNImp',
        )
        self.assertEqual(
            format_imputation_display_abbrev(
                'K-Nearest Neighbors Imputation_K-Nearest Neighbors Imputation',
            ),
            'KNNImp',
        )

    def test_knn_imputation_filename_stem(self):
        row = {
            'Classifier': 'K-Nearest Neighbors',
            'Feature Selection': 'Variance Threshold',
            'Imputation Algorithm': 'K-Nearest Neighbors Imputation_K-Nearest Neighbors Imputation',
            'Scaling Method': 'Robust Scaler',
        }
        self.assertEqual(
            safe_pipeline_filename_stem(row, 'classification'),
            'KNNImp_RobSc_VarThr_None_KNN',
        )

    def test_combine_imputation_method_strategy_skips_duplicate(self):
        from shared.results.abbreviations import combine_imputation_method_strategy

        self.assertEqual(
            combine_imputation_method_strategy(
                'K-Nearest Neighbors Imputation',
                'K-Nearest Neighbors Imputation',
            ),
            'K-Nearest Neighbors Imputation',
        )

    def test_format_export_stem_display(self):
        self.assertEqual(
            format_export_stem_display('SimpImp_med_StdSc_SKB_LR'),
            'SimpImp(med) | StdSc | SKB | LR',
        )
        self.assertEqual(
            format_export_stem_display('SimpImp_med_StdSc_SKB_PCA_LR'),
            'SimpImp(med) | StdSc | SKB | PCA | LR',
        )
        self.assertEqual(
            format_export_stem_display('SimpImp_med_StdSc_SKB_LDA_LR'),
            'SimpImp(med) | StdSc | SKB | LDA | LR',
        )
        # Legacy stems (model-first) still convert for older saved files.
        self.assertEqual(
            format_export_stem_display('LR_SKB_SimpImp_med_StdSc'),
            'LR | SKB | SimpImp(med) | StdSc',
        )
        self.assertEqual(
            format_export_stem_display('KNN_VarThr_KNNImp_RobSc'),
            'KNN | VarThr | KNNImp | RobSc',
        )
        self.assertEqual(
            format_export_stem_display('LR | SKB | KNNImp | StdSc'),
            'LR | SKB | KNNImp | StdSc',
        )

    def test_legacy_simple_median(self):
        self.assertEqual(
            format_labeled_name('simple_median'),
            'SimpImp(med)',
        )

    def test_results_metric_label(self):
        self.assertEqual(
            abbreviate_results_metric_label('Accuracy (train)'),
            'Acc Trn',
        )
        self.assertEqual(
            format_results_metric_label_full('Accuracy (train)'),
            'Accuracy Train',
        )
        self.assertEqual(
            format_results_metric_label_full('Precision (test)'),
            'Precision Test',
        )
        self.assertEqual(
            format_results_metric_label_full('Precision (PPV) (test)'),
            'Precision (PPV) Test',
        )
        self.assertEqual(
            format_results_metric_label_full('Recall (Sensitivity) (train)'),
            'Recall (Sensitivity) Train',
        )
        self.assertEqual(
            format_results_metric_label_full('Negative Predictive Value (NPV) (train)'),
            'Negative Predictive Value (NPV) Train',
        )
        self.assertEqual(
            abbreviate_results_metric_label('Negative Predictive Value (NPV) (test)'),
            'NPV Tst',
        )


class TestAbbreviatePipelineRow(unittest.TestCase):
    _ROW = {
        'Classifier': 'Logistic Regression',
        'Feature Selection': 'Select K Best',
        'Imputation Algorithm': 'Simple Imputation_median',
        'Scaling Method': 'Standard Scaler',
    }

    def test_display_pipeline_row(self):
        self.assertEqual(
            format_pipeline_row_labeled(self._ROW, 'classification'),
            'SimpImp(med) | StdSc | SKB | No DR | LR',
        )
        row_with_cleaning = {
            **self._ROW,
            'Cleaning Method': 'Interquartile Range',
        }
        self.assertEqual(
            format_pipeline_row_labeled(row_with_cleaning, 'classification'),
            'IQR | SimpImp(med) | StdSc | SKB | No DR | LR',
        )

    def test_results_pipeline_header(self):
        self.assertEqual(
            format_results_pipeline_header(self._ROW, 'classification'),
            'SimpImp(med) | StdSc | SKB | No DR | LR',
        )

    def test_json_pipeline_header(self):
        specific = {
            'cleaning_method': 'Interquartile Range',
            'classifier': 'Logistic Regression',
            'feature_selection': 'Select K Best',
            'imputation_method': 'Simple Imputation',
            'imputation_strategy': 'median',
            'scaling_method': 'Standard Scaler',
        }
        header = format_json_pipeline_header(specific, 'classification')
        self.assertEqual(
            header,
            'IQR | SimpImp(med) | StdSc | SKB | No DR | LR',
        )

    def test_compact_pipeline_row_for_files(self):
        self.assertEqual(
            abbreviate_pipeline_row(self._ROW, 'classification', separator='_'),
            'SimpImp_med_StdSc_SKB_None_LR',
        )

    def test_safe_filename_stem(self):
        self.assertEqual(
            safe_pipeline_filename_stem(self._ROW, 'classification'),
            'SimpImp_med_StdSc_SKB_None_LR',
        )

    def test_feature_selection_none_stem_survives_pandas_nan(self):
        """pandas.read_csv turns CSV 'None' into NaN; stems must stay ..._None_LR."""
        from shared.results.abbreviations import restore_feature_selection_method_name

        row = {
            'Classifier': 'Logistic Regression',
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': float('nan'),
        }
        prepared = prepare_pipeline_row_data(row)
        self.assertEqual(prepared['Feature Selection'], 'None')
        self.assertEqual(
            safe_pipeline_filename_stem(prepared, 'classification'),
            'IQR_SimpImp_med_StdSc_None_None_LR',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(
                prepare_pipeline_row_data({**row, 'Feature Selection': 'None'}),
                'classification',
            ),
            'IQR_SimpImp_med_StdSc_None_None_LR',
        )
        self.assertEqual(restore_feature_selection_method_name(float('nan')), 'None')
        # Display header keeps FS=None as No selection; file stems stay ..._None_None_LR.
        self.assertEqual(
            format_results_pipeline_header(prepared, 'classification'),
            'IQR | SimpImp(med) | StdSc | No selection | No DR | LR',
        )

    def test_survival_pipeline_header_includes_model(self):
        row = {
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'Select K Best',
            'Survival Model': 'Cox Proportional Hazards',
        }
        self.assertEqual(
            format_results_pipeline_header(row, 'survival'),
            'IQR | SimpImp(med) | StdSc | SKB | CoxPH',
        )
        classif = format_results_pipeline_header(row, 'classification')
        self.assertTrue(classif.endswith('N/A'), classif)

    def test_km_na_pipeline_header_omits_unused_steps(self):
        km_row = {
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'N/A (not used)',
            'Scaling Method': 'N/A (not used)',
            'Feature Selection': 'N/A (not used)',
            'Survival Model': 'Kaplan-Meier',
        }
        self.assertEqual(
            format_results_pipeline_header(km_row, 'survival'),
            'Kaplan-Meier',
        )
        na_row = dict(km_row)
        na_row['Survival Model'] = 'Nelson-Aalen'
        self.assertEqual(
            format_results_pipeline_header(na_row, 'survival'),
            'Nelson-Aalen',
        )
        self.assertTrue(is_unused_pipeline_stage_value('N/A (not used)'))
        self.assertFalse(is_unused_pipeline_stage_value('Simple Imputation_mean'))
        self.assertEqual(
            format_pipeline_row_labeled(km_row, 'survival'),
            'IQR | KM',
        )

    def test_survival_model_alias_from_model_column(self):
        prepared = prepare_pipeline_row_data({
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'Select K Best',
            'Model': 'Weibull AFT',
        })
        self.assertEqual(prepared['Survival Model'], 'Weibull AFT')
        self.assertEqual(
            format_results_pipeline_header(prepared, 'survival'),
            'IQR | SimpImp(med) | StdSc | SKB | WbAFT',
        )


class TestExportFilenameStems(unittest.TestCase):
    def test_pipeline_row_from_search_combo(self):
        row = pipeline_row_from_search_combo(
            'classification',
            'Logistic Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'median',
        )
        self.assertEqual(row['Imputation Algorithm'], 'Simple Imputation_median')

    def test_pipeline_display_id_from_row(self):
        self.assertEqual(
            pipeline_display_id_from_row(TestAbbreviatePipelineRow._ROW, 'classification'),
            'SimpImp(med) | StdSc | SKB | No DR | LR',
        )

    def test_clustering_pipeline_header_includes_dr(self):
        row = {
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'Correlation Thresholding',
            'Dimensionality Reduction': 'Principal Component Analysis',
            'Clustering Model': 'K-Means',
        }
        self.assertEqual(
            format_results_pipeline_header(row, 'clustering'),
            'IQR | SimpImp(med) | StdSc | CorrThr | PCA | K-Means',
        )
        none_row = {
            **row,
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'None',
        }
        self.assertEqual(
            format_results_pipeline_header(none_row, 'clustering'),
            'IQR | SimpImp(med) | StdSc | No selection | No DR | K-Means',
        )
        scale_none_row = {
            **none_row,
            'Scaling Method': 'None',
        }
        self.assertEqual(
            format_results_pipeline_header(scale_none_row, 'clustering'),
            'IQR | SimpImp(med) | No scaling | No selection | No DR | K-Means',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(row, 'clustering'),
            'IQR_SimpImp_med_StdSc_CorrThr_PCA_K-Means',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(none_row, 'clustering'),
            'IQR_SimpImp_med_StdSc_None_None_K-Means',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(scale_none_row, 'clustering'),
            'IQR_SimpImp_med_None_None_None_K-Means',
        )

    def test_clustering_kernel_pca_abbreviation(self):
        row = {
            'Cleaning Method': 'None',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'Kernel Principal Component Analysis',
            'Clustering Model': 'K-Means',
        }
        self.assertEqual(
            format_results_pipeline_header(row, 'clustering'),
            'No cleaning | SimpImp(med) | StdSc | No selection | KPCA | K-Means',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(row, 'clustering'),
            'None_SimpImp_med_StdSc_None_KPCA_K-Means',
        )

    def test_regression_pipeline_header_includes_dr(self):
        row = {
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'Select K Best',
            'Dimensionality Reduction': 'Principal Component Analysis',
            'Regressor': 'Ridge Regression',
        }
        self.assertEqual(
            format_results_pipeline_header(row, 'regression'),
            'IQR | SimpImp(med) | StdSc | SKB | PCA | Ridge',
        )
        none_row = {
            **row,
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'None',
        }
        self.assertEqual(
            format_results_pipeline_header(none_row, 'regression'),
            'IQR | SimpImp(med) | StdSc | No selection | No DR | Ridge',
        )
        kpca_row = {
            **row,
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'Kernel Principal Component Analysis',
        }
        self.assertEqual(
            format_results_pipeline_header(kpca_row, 'regression'),
            'IQR | SimpImp(med) | StdSc | No selection | KPCA | Ridge',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(row, 'regression'),
            'IQR_SimpImp_med_StdSc_SKB_PCA_Ridge',
        )

    def test_classification_pipeline_header_includes_dr(self):
        row = {
            'Cleaning Method': 'Interquartile Range',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'Select K Best',
            'Dimensionality Reduction': 'Principal Component Analysis',
            'Classifier': 'Logistic Regression',
        }
        self.assertEqual(
            format_results_pipeline_header(row, 'classification'),
            'IQR | SimpImp(med) | StdSc | SKB | PCA | LR',
        )
        lda_row = dict(row)
        lda_row['Dimensionality Reduction'] = 'Linear Discriminant Analysis'
        self.assertEqual(
            format_results_pipeline_header(lda_row, 'classification'),
            'IQR | SimpImp(med) | StdSc | SKB | LDA | LR',
        )
        kpca_row = dict(row)
        kpca_row['Dimensionality Reduction'] = 'Kernel Principal Component Analysis'
        self.assertEqual(
            format_results_pipeline_header(kpca_row, 'classification'),
            'IQR | SimpImp(med) | StdSc | SKB | KPCA | LR',
        )

    def test_cleaning_none_appears_in_pipeline_name(self):
        row = {
            'Cleaning Method': 'None',
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'None',
            'Dimensionality Reduction': 'None',
            'Clustering Model': 'Agglomerative Clustering',
        }
        self.assertEqual(
            format_results_pipeline_header(row, 'clustering'),
            'No cleaning | SimpImp(med) | StdSc | No selection | No DR | AggClust',
        )
        self.assertEqual(
            safe_pipeline_filename_stem(row, 'clustering'),
            'None_SimpImp_med_StdSc_None_None_AggClust',
        )
        # Unset cleaning (missing / empty) still omits the cleaning stage.
        unset = {
            'Imputation Algorithm': 'Simple Imputation_median',
            'Scaling Method': 'Standard Scaler',
            'Feature Selection': 'Select K Best',
            'Classifier': 'Logistic Regression',
        }
        self.assertEqual(
            format_results_pipeline_header(unset, 'classification'),
            'SimpImp(med) | StdSc | SKB | No DR | LR',
        )

    def test_legacy_search_export_stem(self):
        legacy = legacy_search_export_filename_stem(
            'classification',
            'Logistic Regression',
            'Select K Best',
            'Standard Scaler',
            'Simple Imputation',
            'median',
        )
        self.assertIn('Logistic_Regression', legacy)
        self.assertIn('median', legacy)


class TestGuiMethodLabels(unittest.TestCase):
    def test_cleaning_label(self):
        self.assertEqual(
            format_gui_method_label('Interquartile Range', 'cleaning'),
            'Interquartile Range (IQR)',
        )

    def test_classifier_label(self):
        self.assertEqual(
            format_gui_method_label('Logistic Regression', 'classifier'),
            'Logistic Regression (LR)',
        )

    def test_round_trip_from_gui_label(self):
        display = 'Interquartile Range (IQR)'
        self.assertEqual(
            canonical_method_from_gui_label(display, 'cleaning'),
            'Interquartile Range',
        )

    def test_feature_selection_none_gui_label(self):
        # FS method cards / filter combos keep the plain method name.
        self.assertEqual(
            format_gui_method_label('None', 'feature_selection'),
            'None',
        )
        # Pipeline headers still use No selection; reverse lookup must work.
        self.assertEqual(
            canonical_method_from_gui_label('FS (None)', 'feature_selection'),
            'None',
        )

    def test_scaling_none_gui_and_pipeline_label(self):
        self.assertEqual(format_gui_method_label('None', 'scaling'), 'None')
        self.assertEqual(
            canonical_method_from_gui_label('Scale (None)', 'scaling'),
            'None',
        )
        self.assertFalse(
            is_unused_pipeline_stage_value('None', column='Scaling Method'),
        )
        self.assertEqual(
            format_pipeline_component_display('None', 'Scaling Method', 'clustering'),
            'No scaling',
        )

    def test_simple_imputation_gui_label(self):
        self.assertEqual(
            format_gui_method_label('Simple Imputation_median', 'imputation'),
            'Simple Imputation (SimpImp), median (med)',
        )

    def test_survival_model_label_with_embedded_abbrev(self):
        self.assertEqual(
            format_gui_method_label('Random Survival Forest (RSF)', 'survival_model'),
            'Random Survival Forest (RSF)',
        )
        self.assertEqual(
            format_gui_method_label(
                'Survival Gradient Boosting Machine (SGBM)',
                'survival_model',
            ),
            'Survival Gradient Boosting Machine (SGBM)',
        )


class TestPipelineComponentDisplayHandlesNaN(unittest.TestCase):
    """A missing CSV cell reaches here as float NaN, not None or ''.

    For Cleaning / Scaling / Feature Selection / Dimensionality Reduction,
    that NaN is the literal method name ``None`` (pandas.read_csv turns it
    into NA): a real skip / keep-all choice, not missing data.
    """

    def test_nan_feature_selection_is_the_none_method(self):
        self.assertEqual(
            format_pipeline_component_display(float('nan'), 'Feature Selection'),
            'No selection',
        )

    def test_nan_scaling_method_is_the_none_method(self):
        self.assertEqual(
            format_pipeline_component_display(float('nan'), 'Scaling Method'),
            'No scaling',
        )


class TestValidation(unittest.TestCase):
    def test_no_duplicate_or_ambiguous_abbrevs(self):
        errors = validate_abbreviation_table()
        self.assertEqual(errors, [], msg='\n'.join(errors))

    def test_reverse_lookup(self):
        self.assertEqual(full_name_from_abbrev('LR', category='classifier'), 'Logistic Regression')


if __name__ == '__main__':
    unittest.main()
