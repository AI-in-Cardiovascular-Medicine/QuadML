# -*- coding: utf-8 -*-
"""
Encode cleaned tables to numeric form for ML and write final_file.csv.

Runs after data_clean: categoricals become 0/1, one-hot, or factorized codes via
categorical_preprocessing.prepare_dataframe_for_ml. Protected columns (label,
duration, event) stay a single encoded column, never one-hot. Remaining NaNs
(from outlier masking) are left for imputation.

run_data_identifier also writes class_label_map.json beside the CSV for encoded
protected columns (used by multi-class plots) and
the sample_id sidecar, returns column counts plus the encoding_report, and warns
when a target still has NaNs; those rows are dropped later, before training.
"""
import json
import os
import logging
from typing import Any, Dict

import pandas as pd
from loguru import logger

from shared.data.categorical_preprocessing import (
    encoding_map_from_report,
    labels_by_code_from_encoding,
    prepare_dataframe_for_ml,
)
from shared.data.missing_values import normalize_missing_values, read_csv_normalized, missing_value_report
from shared.data.sample_id import persist_sample_ids_for_ml_output

try:
    from shared.data.data_reading import DataLoader, run_data_reading
except ImportError:
    run_data_reading = None

try:
    from shared.data.data_clean import cleaning_main
except ImportError:
    cleaning_main = None


class DataIdentifier:
    def __init__(self, df=None):
        self._frame = None
        self.data_frame = None
        self.saved_path = None
        self.last_report = {}
        if df is not None:
            self._frame = df

    def _load_previous_data(self, input_path=None):
        if input_path is None:
            logger.error("No input_path provided to _load_previous_data.")
            self._frame = None
            return None
        if not os.path.exists(input_path):
            logger.error(f"Previous data file not found at: {input_path}")
            self._frame = None
            return None
        try:
            self._frame = read_csv_normalized(input_path)
            logger.info(f"Successfully loaded data from: {input_path}")
        except Exception as e:
            logger.error(f"Error loading previous data: {e}")
            self._frame = None
        return self._frame

    def detect_numeric_columns(self):
        if self._frame is None:
            logger.error('No data to clean')
            return None
        self.data_frame = self._frame.copy()
        numeric_cols = self.data_frame.select_dtypes(include=['number', 'bool']).columns.tolist()
        logger.info(f"Detected {len(numeric_cols)} numeric columns")
        return numeric_cols

    def detect_categorical_columns(self, exclude=None):
        if self._frame is None:
            logger.error('No data to clean')
            return None
        from shared.data.categorical_preprocessing import is_categorical_dtype

        exclude_set = set(exclude or [])
        self.data_frame = self._frame.copy()
        categorical_cols = [
            c for c in self.data_frame.columns
            if c not in exclude_set and is_categorical_dtype(self.data_frame[c])
        ]
        logger.info(f"Detected {len(categorical_cols)} categorical columns: {categorical_cols}")
        return categorical_cols

    def get_column_unique_values(self, column_name):
        if self._frame is None:
            return None
        if column_name not in self._frame.columns:
            return None
        return self._frame[column_name].dropna().unique().tolist()

    def get_potential_ordinal_columns(self):
        if self._frame is None:
            return None
        potential_ordinal = {}
        exclude = set()
        for col in self.detect_categorical_columns(exclude=exclude) or []:
            unique_values = self.data_frame[col].nunique()
            if 2 <= unique_values <= 10:
                potential_ordinal[col] = self.data_frame[col].unique().tolist()
        return potential_ordinal

    def transform_categorical_columns(
        self,
        protected_columns=None,
        max_onehot_categories=25,
        drop_identifiers=True,
        record_id_column=None,
        reuse_encoding_spec=None,
        numeric_columns=None,
        event_columns=None,
    ):
        """Encode categoricals; protect label / survival columns from one-hot expansion.

        reuse_encoding_spec: a training-file ``report['encoding_spec']`` to
        replay (e.g. for external/deployment data), instead of independently
        re-deriving the category vocabulary from this data (see
        ``prepare_dataframe_for_ml``).
        """
        if self._frame is None:
            logger.error('No data to clean')
            return None

        self.data_frame, self.last_report = prepare_dataframe_for_ml(
            self._frame.copy(),
            protected_columns=protected_columns,
            max_onehot_categories=max_onehot_categories,
            drop_identifiers=drop_identifiers,
            record_id_column=record_id_column,
            reuse_encoding_spec=reuse_encoding_spec,
            numeric_columns=numeric_columns,
            event_columns=event_columns,
        )
        report = self.last_report or {}
        n_ids = report.get('sample_id_n')
        if n_ids is None:
            n_ids = len(report.get('sample_id_values') or [])
        logger.info(
            "Categorical preprocessing: "
            f"dropped_identifiers={report.get('dropped_identifiers', [])}, "
            f"binary={len(report.get('binary_encoded') or [])}, "
            f"one_hot={len(report.get('one_hot_encoded') or [])}, "
            f"protected={report.get('protected_encoded', [])}, "
            f"skipped_high_cardinality={report.get('skipped_high_cardinality', [])}, "
            f"failed={report.get('failed_columns', [])}, "
            f"sample_id_source={report.get('sample_id_source_column')!r} "
            f"({report.get('sample_id_detection')}, n={n_ids})"
        )
        # Never log sample_id_values (can be tens of thousands of rows) or
        # encoding_spec (carries fitted OneHotEncoder objects, not useful as text).
        log_report = {
            k: v for k, v in report.items()
            if k not in ('sample_id_values', 'encoding_spec')
        }
        logger.debug(f"Categorical preprocessing report (ids omitted): {log_report}")
        unseen = report.get('unseen_categories') or {}
        if unseen:
            total = sum(unseen.values())
            logger.warning(
                f"{total} value(s) not seen in the training-fit encoding "
                f"(reused from the main run) across {len(unseen)} column(s): {unseen}"
            )
        failures = report.get('numeric_coercion_failures') or {}
        if failures:
            logger.warning(
                f"{sum(failures.values())} value(s) could not be read as numbers in "
                f"{len(failures)} column(s) that are numeric in training; they are treated "
                f"as missing: {failures}"
            )
        return self.data_frame

    def transform_ordinal_columns(self, ordinal_mapping):
        """Apply user-defined ordinal mappings (optional)."""
        if self._frame is None and self.data_frame is None:
            return None
        base = self.data_frame if self.data_frame is not None else self._frame.copy()
        for col, mapping in (ordinal_mapping or {}).items():
            if col in base.columns:
                base[col] = base[col].map(mapping)
                logger.info(f"Applied ordinal mapping to: {col}")
        self.data_frame = base

    def save_cleaned_data(self, save_path=None, output_folder=None):
        if self.data_frame is None:
            logger.error('No transformed data to save')
            return None
        if output_folder is not None:
            os.makedirs(output_folder, exist_ok=True)
            if save_path is None:
                save_path = os.path.join(output_folder, 'final_file.csv')
        elif save_path is None:
            save_path = os.path.join('.', 'final_file.csv')
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
        try:
            self.data_frame.to_csv(save_path, index=False)
            logger.info(f'Saved transformed data to: {save_path}')
            self.saved_path = save_path
            return save_path
        except Exception as e:
            logger.error(f'Error saving transformed data: {e}')
            return None


def _persist_class_label_map(save_path: str, protected_columns, report: Dict[str, Any]) -> None:
    """Save target label encoding beside final_file.csv for multi-class visualization."""
    if not save_path or not report:
        return
    out_dir = os.path.dirname(os.path.abspath(save_path))
    if not out_dir:
        return
    columns_payload = {}
    for col in protected_columns or []:
        encoding = encoding_map_from_report(report, col)
        # Persist even a single-class encoding (e.g. external cohort with one
        # diagnosis): label remapping needs the map, otherwise Classification
        # aborts with ExternalLabelRemapError.
        if not encoding:
            continue
        columns_payload[col] = {
            'labels_by_code': labels_by_code_from_encoding(encoding),
            'encoding': encoding,
        }
    if not columns_payload:
        return
    payload: Dict[str, Any] = {'columns': columns_payload}
    if len(columns_payload) == 1:
        only_col = next(iter(columns_payload))
        payload['target_column'] = only_col
        payload.update(columns_payload[only_col])
    map_path = os.path.join(out_dir, 'class_label_map.json')
    try:
        with open(map_path, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        logger.info(f'Saved class label map to: {map_path}')
    except OSError as exc:
        logger.warning(f'Could not save class label map: {exc}')


CATEGORICAL_MISSING_GROUPS_FILENAME = 'categorical_missing_groups.json'


def _persist_categorical_missing_groups(save_path: str, report: Dict[str, Any]) -> None:
    """Save which encoded columns represent each categorical's missing value."""
    groups = (report or {}).get('categorical_missing_groups')
    if not save_path or not groups:
        return
    path = os.path.join(os.path.dirname(os.path.abspath(save_path)), CATEGORICAL_MISSING_GROUPS_FILENAME)
    try:
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(groups, handle, indent=2, ensure_ascii=False)
        logger.info(f'Saved categorical missing groups to: {path}')
    except OSError as exc:
        logger.warning(f'Could not save categorical missing groups: {exc}')


def run_data_identifier(
    input_path=None,
    output_path=None,
    protected_columns=None,
    max_onehot_categories=25,
    record_id_column=None,
    reuse_encoding_spec=None,
    numeric_columns=None,
    event_columns=None,
):
    """
    Load cleaned data, encode categoricals to numeric, save final_file.csv.

    numeric_columns: survival duration / regression target, must be numbers.
    event_columns: survival event column (dictionary event words may be pooled).
    protected_columns: label / duration / event, kept as single encoded columns.
    reuse_encoding_spec: the training run's
    ``result['encoding_report']['encoding_spec']``, for external/deployment files,
    so features use the training-fit category vocabulary instead of a re-fit.
    """
    identifier = DataIdentifier()
    if input_path is not None:
        if not os.path.exists(input_path):
            logger.error(f"Input file not found: {input_path}")
            return None
        identifier._frame = read_csv_normalized(input_path)
    else:
        identifier._load_previous_data()
        if identifier._frame is None:
            logger.error('No data to identify.')
            return None

    numeric_cols = identifier.detect_numeric_columns()
    categorical_cols = identifier.detect_categorical_columns(
        exclude=set(protected_columns or []),
    )
    potential_ordinal = identifier.get_potential_ordinal_columns()

    protected_list = list(protected_columns or [])
    identifier._frame = normalize_missing_values(
        identifier._frame, exclude_columns=protected_list, apply_ambiguous=True,
    )
    identifier.transform_categorical_columns(
        protected_columns=protected_columns,
        max_onehot_categories=max_onehot_categories,
        drop_identifiers=True,
        record_id_column=record_id_column,
        reuse_encoding_spec=reuse_encoding_spec,
        numeric_columns=numeric_columns,
        event_columns=event_columns,
    )
    if identifier.data_frame is not None:
        identifier.data_frame = normalize_missing_values(
            identifier.data_frame, exclude_columns=protected_list, apply_ambiguous=True,
        )
        miss = missing_value_report(identifier.data_frame)
        target_miss = {
            k: v for k, v in miss.get('columns_with_missing', {}).items()
            if k in protected_list
        }
        if target_miss:
            logger.warning(
                f"Target/protected columns still have missing values after encoding: {target_miss}. "
                "Those rows will be dropped before ML training."
            )
        if miss['total_missing']:
            logger.info(
                f"final_file contains {miss['total_missing']} missing cells from outlier removal; "
                "selected imputation methods fill these during ML pipeline execution."
            )

    if output_path is not None:
        identifier.save_cleaned_data(output_path)
        _persist_class_label_map(output_path, protected_list, identifier.last_report)
        if reuse_encoding_spec is None:
            _persist_categorical_missing_groups(output_path, identifier.last_report)
        persist_sample_ids_for_ml_output(
            output_path=output_path,
            dataframe=identifier.data_frame,
            cleaned_input_path=input_path,
            encoding_report=identifier.last_report,
        )
    else:
        saved = os.path.join('.', 'final_file.csv')
        identifier.save_cleaned_data(saved)
        _persist_class_label_map(saved, protected_list, identifier.last_report)
        persist_sample_ids_for_ml_output(
            output_path=saved,
            dataframe=identifier.data_frame,
            cleaned_input_path=input_path,
            encoding_report=identifier.last_report,
        )

    return {
        'numeric_count': len(numeric_cols) if numeric_cols else 0,
        'categorical_count': len(categorical_cols) if categorical_cols else 0,
        'ordinal_count': len(potential_ordinal) if potential_ordinal else 0,
        'encoding_report': identifier.last_report,
    }
