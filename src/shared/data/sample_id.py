# -*- coding: utf-8 -*-
"""
Record / sample identifier preservation across ML prep, search export, and interpretability.

IDs are detected from common column names and data patterns (like target columns), or taken
from a user-selected column in File Selection. Values are stored in a sidecar CSV under the
export name ``sample_id``.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from shared.data.categorical_preprocessing import detect_identifier_columns, is_likely_identifier_column

logger = logging.getLogger(__name__)

SAMPLE_ID_EXPORT_COLUMN = 'sample_id'
SAMPLE_ID_SIDECAR_FILENAME = 'sample_id.csv'
SAMPLE_ID_MANIFEST_FILENAME = 'sample_id_manifest.json'

# Software-generated IDs when the dataset has no record/patient ID column.
# Used for local interpretability (LIME / SurvSHAP) so each instance is labeled
# clearly as sample_1, sample_2, ...
SYNTHETIC_SAMPLE_ID_PREFIX = 'sample_'
DETECTION_SYNTHETIC = 'synthetic'

# Sentinel for a user who opted out of using any dataset ID column. Unlike
# empty / None, it must not fall through to auto-detect.
NO_ID_COLUMN_OPTION = 'No ID Column'


def is_no_id_column_selection(value: Optional[str]) -> bool:
    """True when the user chose ``No ID Column`` (force synthetic sample_1...)."""
    return str(value or '').strip() == NO_ID_COLUMN_OPTION

# Common record-ID column names (case-insensitive exact match), across domains.
RECORD_ID_COMMON_NAMES = (
    'id', 'index', 'sample_id', 'sample id', 'record_id', 'record id',
    'patient_id', 'patient id', 'patientid', 'subject_id', 'subject id',
    'subjectid', 'case_id', 'caseid',
    'user_id', 'user id', 'userid', 'uid', 'uuid', 'identifier',
    'image_id', 'image id', 'image_name', 'image name', 'img_id', 'filename',
    'file_name', 'file name', 'document_id', 'document id', 'doc_id', 'text_id',
    'patient code', 'patient_code', 'patient_number', 'patient number',
    'mrn_number', 'mrn number', 'specimen_id', 'specimenid', 'accession', 'mrn',
    'sampleid', 'recordid',
)


def detect_record_id_columns(
    df: pd.DataFrame,
    exclude: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Suggest columns that identify each row (patient, image, document, etc.).

    Mirrors target-column detection: known names first, then cardinality heuristics.
    """
    if df is None or df.empty:
        return []
    exclude_set = {str(c) for c in (exclude or [])}
    detected: List[str] = []
    common_lower = {n.lower() for n in RECORD_ID_COMMON_NAMES}

    for col in df.columns:
        if col in exclude_set:
            continue
        normalized = str(col).strip().lower().replace('_', ' ')
        if normalized in common_lower or str(col).strip().lower() in common_lower:
            detected.append(col)

    for col in df.columns:
        if col in exclude_set or col in detected:
            continue
        if _is_mostly_numeric_text(df[col]):
            # A lab stored as text ('<0.30', '1.25', ...) is a measurement that
            # preprocessing coerces to numbers, not a high-cardinality ID.
            continue
        if is_likely_identifier_column(col, df[col], len(df)):
            detected.append(col)

    return list(dict.fromkeys(detected))


def _is_mostly_numeric_text(series: pd.Series) -> bool:
    """Text column whose values parse as numbers at the mostly-numeric coercion threshold."""
    from shared.data.categorical_preprocessing import _coerce_numeric_text
    from shared.data.missing_values import MOSTLY_NUMERIC_COERCE_THRESHOLD

    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    n_present = int(series.notna().sum())
    if n_present == 0:
        return False
    try:
        _numeric, n_failed = _coerce_numeric_text(series)
    except Exception:
        return False
    return n_present - n_failed >= MOSTLY_NUMERIC_COERCE_THRESHOLD * n_present


def resolve_record_id_column(
    df: pd.DataFrame,
    exclude: Optional[Sequence[str]] = None,
    user_column: Optional[str] = None,
) -> Optional[str]:
    """Use the user-selected column when valid; otherwise pick the best auto-detected ID.

    ``No ID Column`` skips auto-detect and returns None (caller synthesizes
    ``sample_1``, ``sample_2``, ...). Empty / None ``user_column`` still auto-detects.
    """
    if df is None or df.empty:
        return None
    if is_no_id_column_selection(user_column):
        return None
    chosen = (user_column or '').strip()
    if chosen:
        if chosen in df.columns:
            return chosen
        logger.warning("User record ID column '%s' not found in dataframe.", chosen)
        return None
    candidates = detect_record_id_columns(df, exclude=exclude)
    return choose_primary_identifier_column(candidates, df)


def choose_primary_identifier_column(
    candidates: Sequence[str],
    df: pd.DataFrame,
) -> Optional[str]:
    """Pick the best ID column when several are detected."""
    cols = [c for c in candidates if c in df.columns]
    if not cols:
        return None
    if len(cols) == 1:
        return cols[0]

    def _score(col: str) -> Tuple[int, int]:
        name = str(col).lower().replace('_', ' ').replace('-', ' ')
        name_score = 0
        for hint, weight in (
            ('patient', 12),
            ('subject', 10),
            ('participant', 10),
            ('image', 10),
            ('document', 10),
            ('filename', 9),
            ('file', 8),
            ('user', 8),
            ('sample', 8),
            ('specimen', 8),
            ('case', 6),
            ('code', 6),
            ('mrn', 6),
            ('uid', 5),
            ('id', 4),
            ('index', 3),
        ):
            if hint in name:
                name_score = max(name_score, weight)
        try:
            n_unique = int(df[col].nunique(dropna=True))
        except Exception:
            n_unique = 0
        return name_score, n_unique

    return max(cols, key=_score)


def make_synthetic_sample_id_series(
    index: Union[pd.Index, Sequence[Any], int],
) -> pd.Series:
    """
    Build human-readable IDs ``sample_1`` ... ``sample_n`` for local interpretability.

    Assigned once per uploaded row order (1-based). Cleaning keeps them aligned by
    dataframe index so dropped rows do not renumber remaining IDs.
    """
    if isinstance(index, int):
        n = max(0, int(index))
        idx: pd.Index = pd.RangeIndex(n)
    elif isinstance(index, pd.Index):
        idx = index
        n = len(idx)
    else:
        idx = pd.Index(list(index))
        n = len(idx)
    values = [f'{SYNTHETIC_SAMPLE_ID_PREFIX}{i}' for i in range(1, n + 1)]
    return pd.Series(values, index=idx, name=SAMPLE_ID_EXPORT_COLUMN)


def extract_sample_id_series_from_dataframe(
    df: pd.DataFrame,
    exclude: Optional[Sequence[str]] = None,
    id_column: Optional[str] = None,
    *,
    synthesize_if_missing: bool = True,
) -> Optional[pd.Series]:
    """
    Return a string series of record IDs aligned to ``df`` rows.

    Uses the selected / auto-detected ID column (``No ID Column`` never
    auto-detects). Otherwise synthesizes ``sample_1``, ``sample_2``, ... when
    ``synthesize_if_missing`` is True, so LIME has instance labels, else None.
    """
    if df is None or df.empty:
        return None
    if is_no_id_column_selection(id_column):
        if synthesize_if_missing:
            return make_synthetic_sample_id_series(df.index)
        return None
    primary = resolve_record_id_column(df, exclude=exclude, user_column=id_column)
    if primary is not None:
        values = df[primary].map(_format_sample_id_value)
        return pd.Series(values.values, index=df.index, name=SAMPLE_ID_EXPORT_COLUMN)
    if synthesize_if_missing:
        return make_synthetic_sample_id_series(df.index)
    return None


def sample_id_detection_mode(
    *,
    source_column: Optional[str] = None,
    user_column: Optional[str] = None,
) -> str:
    """Manifest ``detection`` tag for sidecar artifacts."""
    if is_no_id_column_selection(user_column):
        return DETECTION_SYNTHETIC
    if (user_column or '').strip():
        return 'user'
    if source_column:
        return 'auto'
    return DETECTION_SYNTHETIC


def _format_sample_id_value(value: Any) -> str:
    if pd.isna(value):
        return ''
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def subset_sample_id_series(
    sample_ids: Optional[pd.Series],
    df: pd.DataFrame,
) -> Optional[pd.Series]:
    """Keep sample IDs aligned after row drops (index-based, positional fallback)."""
    if sample_ids is None or df is None or df.empty:
        return None
    if len(sample_ids) == len(df) and sample_ids.index.equals(df.index):
        return sample_ids
    aligned = sample_ids.reindex(df.index)
    if aligned.notna().sum() >= len(df):
        return aligned
    if len(sample_ids) >= len(df):
        return pd.Series(
            sample_ids.iloc[: len(df)].values,
            index=df.index,
            name=SAMPLE_ID_EXPORT_COLUMN,
        )
    logger.warning(
        'Could not align sample_id series (%s rows) to dataframe (%s rows).',
        len(sample_ids),
        len(df),
    )
    return None


def save_sample_id_artifacts(
    output_dir: str,
    sample_ids: pd.Series,
    *,
    source_column: Optional[str] = None,
    detection: str = 'heuristic',
) -> Optional[str]:
    """Write ``sample_id.csv`` and manifest beside ``final_file.csv``."""
    if sample_ids is None or len(sample_ids) == 0:
        return None
    os.makedirs(output_dir, exist_ok=True)
    sidecar_path = os.path.join(output_dir, SAMPLE_ID_SIDECAR_FILENAME)
    table = pd.DataFrame({SAMPLE_ID_EXPORT_COLUMN: sample_ids.map(_format_sample_id_value).values})
    table.to_csv(sidecar_path, index=False)

    manifest = {
        'source_column': source_column,
        'export_column': SAMPLE_ID_EXPORT_COLUMN,
        'detection': detection,
        'n_rows': int(len(table)),
    }
    manifest_path = os.path.join(output_dir, SAMPLE_ID_MANIFEST_FILENAME)
    try:
        with open(manifest_path, 'w', encoding='utf-8') as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        logger.warning('Could not write %s: %s', manifest_path, exc)

    logger.info('Saved sample ID sidecar (%s rows) to %s', len(table), sidecar_path)
    return sidecar_path


def load_sample_id_sidecar(
    output_dir: str,
) -> Tuple[Optional[pd.Series], Optional[Dict[str, Any]]]:
    """Load ``sample_id.csv`` from an output directory."""
    sidecar_path = os.path.join(output_dir, SAMPLE_ID_SIDECAR_FILENAME)
    if not os.path.isfile(sidecar_path):
        return None, None
    try:
        table = pd.read_csv(sidecar_path)
    except Exception as exc:
        logger.warning('Could not read %s: %s', sidecar_path, exc)
        return None, None
    if SAMPLE_ID_EXPORT_COLUMN not in table.columns:
        return None, None
    series = table[SAMPLE_ID_EXPORT_COLUMN].map(_format_sample_id_value)
    manifest = None
    manifest_path = os.path.join(output_dir, SAMPLE_ID_MANIFEST_FILENAME)
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, encoding='utf-8') as handle:
                manifest = json.load(handle)
        except Exception:
            manifest = None
    return series, manifest


def align_sample_ids_to_dataframe(
    sample_ids: Optional[pd.Series],
    df: pd.DataFrame,
) -> Optional[pd.Series]:
    """Positionally align a sidecar series to a dataframe row count."""
    if sample_ids is None or df is None:
        return None
    if len(sample_ids) == len(df):
        return pd.Series(sample_ids.values, index=df.index, name=SAMPLE_ID_EXPORT_COLUMN)
    if len(sample_ids) > len(df):
        return pd.Series(
            sample_ids.iloc[: len(df)].values,
            index=df.index,
            name=SAMPLE_ID_EXPORT_COLUMN,
        )
    logger.warning(
        'sample_id sidecar has fewer rows (%s) than dataframe (%s).',
        len(sample_ids),
        len(df),
    )
    return None


def persist_sample_ids_for_ml_output(
    *,
    output_path: str,
    dataframe: pd.DataFrame,
    cleaned_input_path: Optional[str] = None,
    encoding_report: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Ensure ``sample_id.csv`` exists beside ``final_file.csv``.

    Prefers an existing sidecar from cleaning; otherwise uses values captured
    during categorical preprocessing.
    """
    out_dir = os.path.dirname(os.path.abspath(output_path)) or '.'
    sample_ids: Optional[pd.Series] = None
    source_column: Optional[str] = None
    detection = 'heuristic'

    if cleaned_input_path:
        clean_dir = os.path.dirname(os.path.abspath(cleaned_input_path)) or '.'
        loaded, manifest = load_sample_id_sidecar(clean_dir)
        if loaded is not None:
            sample_ids = loaded
            source_column = (manifest or {}).get('source_column')
            detection = (manifest or {}).get('detection', detection)

    report = encoding_report or {}
    if sample_ids is None and report.get('sample_id_values'):
        values = report['sample_id_values']
        if len(values) == len(dataframe):
            sample_ids = pd.Series(values, index=dataframe.index, name=SAMPLE_ID_EXPORT_COLUMN)
            source_column = report.get('sample_id_source_column')
            detection = str(report.get('sample_id_detection') or 'encoding_step')

    sample_ids = align_sample_ids_to_dataframe(sample_ids, dataframe)
    if sample_ids is None and dataframe is not None and len(dataframe) > 0:
        sample_ids = make_synthetic_sample_id_series(dataframe.index)
        source_column = None
        detection = DETECTION_SYNTHETIC

    if sample_ids is None:
        return None
    return save_sample_id_artifacts(
        out_dir,
        sample_ids,
        source_column=source_column,
        detection=detection,
    )


def load_sample_id_series_for_prepared_data(
    output_folder: str,
    prepared_data: pd.DataFrame,
) -> Optional[pd.Series]:
    """Load sidecar IDs aligned to ``prepared_data`` rows (for train/test split)."""
    series, _ = load_sample_id_sidecar(output_folder)
    return align_sample_ids_to_dataframe(series, prepared_data)


def assign_sample_id_train_test_split(
    obj: Any,
    output_folder: str,
    feature_frame: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    prepared_data: Optional[pd.DataFrame] = None,
) -> None:
    """Set ``sample_id_train`` / ``sample_id_test`` on a search object."""
    base = prepared_data if prepared_data is not None else feature_frame
    all_ids = load_sample_id_series_for_prepared_data(output_folder, base)
    obj.sample_id_train = None
    obj.sample_id_test = None
    if all_ids is None:
        return
    try:
        aligned = all_ids.loc[feature_frame.index]
    except Exception:
        aligned = align_sample_ids_to_dataframe(all_ids, feature_frame)
    if aligned is None:
        return
    try:
        obj.sample_id_train = aligned.loc[X_train.index]
        obj.sample_id_test = aligned.loc[X_test.index]
    except Exception:
        train_n = len(X_train)
        obj.sample_id_train = aligned.iloc[:train_n]
        obj.sample_id_test = aligned.iloc[train_n: train_n + len(X_test)]


def assign_sample_id_survival_split(
    obj: Any,
    feature_frame: pd.DataFrame,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
) -> None:
    """Set sample ID splits for survival manual index shuffle."""
    all_ids = load_sample_id_series_for_prepared_data(obj.output_folder, obj.prepared_data)
    obj.sample_id_train = None
    obj.sample_id_test = None
    if all_ids is None:
        return
    try:
        aligned = all_ids.loc[feature_frame.index]
    except Exception:
        aligned = align_sample_ids_to_dataframe(all_ids, feature_frame)
    if aligned is None:
        return
    values = aligned.values
    # Indexed like X_train / X_test so row drops (outlier cleaning) can realign by label.
    obj.sample_id_train = pd.Series(
        [values[i] for i in train_idx],
        index=feature_frame.index[list(train_idx)],
        name=SAMPLE_ID_EXPORT_COLUMN,
    )
    obj.sample_id_test = pd.Series(
        [values[i] for i in test_idx],
        index=feature_frame.index[list(test_idx)],
        name=SAMPLE_ID_EXPORT_COLUMN,
    )


def attach_sample_id_column(
    table: pd.DataFrame,
    sample_ids: Optional[Union[pd.Series, Sequence[str]]],
) -> pd.DataFrame:
    """Prepend the ``sample_id`` column for interpretability CSV export."""
    if table is None or table.empty:
        return table
    if sample_ids is None:
        sample_ids = make_synthetic_sample_id_series(len(table))
    if len(sample_ids) != len(table):
        logger.warning(
            'sample_id length mismatch (%s vs %s); synthesizing sample_1… for export.',
            len(sample_ids),
            len(table),
        )
        sample_ids = make_synthetic_sample_id_series(len(table))
    id_values = (
        sample_ids.values
        if isinstance(sample_ids, pd.Series)
        else list(sample_ids)
    )
    id_df = pd.DataFrame({SAMPLE_ID_EXPORT_COLUMN: id_values})
    return pd.concat([id_df, table.reset_index(drop=True)], axis=1)


def metadata_columns_to_exclude(
    columns: Sequence[str],
    df: Optional[pd.DataFrame] = None,
    *,
    outcome_columns: Optional[Sequence[str]] = None,
) -> List[str]:
    """Columns that must not be treated as model features (IDs + export column)."""
    exclude: List[str] = list(outcome_columns or [])
    if SAMPLE_ID_EXPORT_COLUMN in columns:
        exclude.append(SAMPLE_ID_EXPORT_COLUMN)
    if df is not None and len(df) > 0:
        n_rows = len(df)
        for col in columns:
            if col in exclude:
                continue
            if is_likely_identifier_column(col, df[col], n_rows):
                exclude.append(col)
    return list(dict.fromkeys(exclude))


def is_export_sample_id_column(name: Any) -> bool:
    """True for the export identifier column (``sample_id``)."""
    compact = str(name or '').strip().lower().replace('-', '_').replace(' ', '_')
    return compact == SAMPLE_ID_EXPORT_COLUMN


def filter_model_feature_names(names: Optional[Sequence[Any]]) -> List[str]:
    """Drop ``sample_id`` from feature pickers (PDP / ICE / dependence)."""
    return [str(n) for n in (names or ()) if not is_export_sample_id_column(n)]


def feature_columns_excluding_metadata(
    df: pd.DataFrame,
    outcome_columns: Optional[Sequence[str]] = None,
) -> List[str]:
    """Feature column list for interpretability loaders."""
    exclude = set(metadata_columns_to_exclude(df.columns, df, outcome_columns=outcome_columns))
    return [c for c in df.columns if c not in exclude]


def load_sample_ids_from_export_csv(csv_path: str) -> Optional[List[str]]:
    """Load ``sample_id`` values from an exported train/test features CSV."""
    if not csv_path or not os.path.isfile(csv_path):
        return None
    try:
        header = pd.read_csv(csv_path, nrows=0)
    except Exception:
        return None
    if SAMPLE_ID_EXPORT_COLUMN not in header.columns:
        return None
    try:
        series = pd.read_csv(csv_path, usecols=[SAMPLE_ID_EXPORT_COLUMN])[SAMPLE_ID_EXPORT_COLUMN]
    except Exception as exc:
        logger.warning('Could not read sample_id from %s: %s', csv_path, exc)
        return None
    return [ _format_sample_id_value(v) for v in series.tolist() ]
