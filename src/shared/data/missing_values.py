# -*- coding: utf-8 -*-
"""
Turn spreadsheet sentinels into np.nan so sklearn imputers see real gaps.

Unambiguous tokens (NA, null, blank, ...) are applied at CSV/Excel read and in
normalize_missing_values. Strong ambiguous tokens (unknown, ?, missing, ...)
apply only to feature columns, never to exclude_columns (label / duration /
event), so a class value ``none`` survives. Weak tokens (none, -, --, .) are
mapped only on mostly-numeric features, not categorical ones. A known but
empty protect set (clustering without benchmark) makes every column a feature.

Mostly-numeric object columns are not coerced (``<5``, ``3a`` stay text until
encoding/imputation); in numeric columns only ``+/-inf`` becomes NaN.
read_csv_normalized is the shared CSV loader; prepare_matrix_for_imputation and
fill_remaining_nan are used by Imputation.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger

# Clear missing markers, safe at read time for every column.
_UNAMBIGUOUS_MISSING_STRINGS = frozenset({
    '', ' ', 'na', 'n/a', 'nan', 'null', 'nil', '#n/a', '#na',
    'inf', '-inf',
})

# True holes on features once roles are known; also masked in text labels
# and events at encoding.
_STRONG_AMBIGUOUS_MISSING_STRINGS = frozenset({
    '?', 'missing', 'unknown',
    'not available', 'not_applicable', 'undefined',
})

# Often real category codes (smoking none/former/current) or punctuation that
# only means missing inside numeric text. Features only; numeric-like cols.
_WEAK_AMBIGUOUS_MISSING_STRINGS = frozenset({
    'none', '-', '--', '.',
})

# Full ambiguous set (strong and weak).
_AMBIGUOUS_MISSING_STRINGS = frozenset(
    _STRONG_AMBIGUOUS_MISSING_STRINGS | _WEAK_AMBIGUOUS_MISSING_STRINGS
)

# Union of all markers, still used by some callers and tests.
_MISSING_STRINGS = frozenset(_UNAMBIGUOUS_MISSING_STRINGS | _AMBIGUOUS_MISSING_STRINGS)

# pandas read_csv / read_excel: unambiguous tokens only.
# Do not include ``None``/``none`` here: that token is ambiguous and is applied
# only to feature columns after the target is protected.
_READ_NA_VALUES: list = sorted(
    _UNAMBIGUOUS_MISSING_STRINGS | {'NA', 'NaN', 'NULL'}
)

# pandas' own default NA strings, minus 'None' (a valid class name). Readers
# use keep_default_na=False with this list, since the default list includes 'None'.
_PANDAS_DEFAULT_NA_WITHOUT_NONE = frozenset({
    '', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan',
    '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'n/a', 'nan', 'null',
})
READ_NA_KWARGS: dict = {
    'na_values': sorted(set(_READ_NA_VALUES) | _PANDAS_DEFAULT_NA_WITHOUT_NONE),
    'keep_default_na': False,
}


def normalize_missing_values(
    df: pd.DataFrame,
    exclude_columns: Optional[Sequence[str]] = None,
    *,
    apply_ambiguous: bool = False,
    return_counts: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, int]]]:
    """
    Convert empty ('' from Excel/CSV blanks) / sentinel strings and inf to
    np.nan, since sklearn imputers only treat np.nan as missing.

    exclude_columns:
        Label / survival columns: only inf is cleared, so ``none`` or ``-``
        stay on the target.
    apply_ambiguous:
        True maps strong ambiguous tokens on features and weak tokens
        (none / - / .) only on mostly-numeric features. Leave False only when
        the target is unknown (exclude_columns is None); an empty list means
        every column is a feature (clustering without benchmark).
    return_counts:
        Also return ``{column: n_cells_converted}`` for string conversions on
        feature columns.
    """
    if df is None or df.empty:
        if return_counts:
            return df, {}
        return df

    out = df.copy()
    exclude = {c for c in (exclude_columns or []) if c}
    conversion_counts: Dict[str, int] = {}

    for col in out.columns:
        ser = out[col]
        # Duplicate column labels yield a DataFrame; skip until names are unique.
        if not isinstance(ser, pd.Series):
            continue

        if pd.api.types.is_numeric_dtype(ser):
            out[col] = ser.replace([np.inf, -np.inf], np.nan)
            continue

        if col in exclude:
            # Protected labels: never wipe string sentinels and never coerce
            # mostly-numeric text at read time.
            continue

        if is_categorical_dtype_safe(ser) or ser.dtype == object or _is_string_dtype(ser):
            as_str = ser.astype(str).str.strip()
            lower = as_str.str.lower()
            tokens = missing_marker_token_set_for_series(ser, include_ambiguous=apply_ambiguous)
            mask = lower.isin(tokens) | (as_str == '') | (lower == 'nan')
            # Avoid treating the literal string "nan" from float NaN display twice;
            # only count cells that were non-null before masking.
            n_converted = int((mask & ser.notna()).sum())
            if n_converted:
                conversion_counts[str(col)] = n_converted
            out[col] = ser.mask(mask, np.nan)
            # Do not coerce mostly-numeric object columns here. Censored
            # labs ('<5') and graded codes ('3a') must survive until encoding.

    if apply_ambiguous and conversion_counts:
        total = sum(conversion_counts.values())
        shown = list(conversion_counts.items())[:12]
        more = len(conversion_counts) - len(shown)
        suffix = f' (+{more} more columns)' if more > 0 else ''
        logger.info(
            'Missing-token normalization converted {} cell(s) across {} feature '
            'column(s){}: {}',
            total,
            len(conversion_counts),
            suffix,
            shown,
        )

    if return_counts:
        return out, conversion_counts
    return out


# Same bar as categorical_preprocessing mixed-column numeric promote (not read-time).
MOSTLY_NUMERIC_COERCE_THRESHOLD = 0.9


def _series_mostly_numeric_aside_from_weak_missing(ser: pd.Series) -> bool:
    """True when non-weak cells look numeric enough to treat none/-/. as holes."""
    if ser is None or len(ser) == 0:
        return False
    as_str = ser.astype(str).str.strip()
    lower = as_str.str.lower()
    present = ser.notna() & (as_str != '') & ~lower.isin(_UNAMBIGUOUS_MISSING_STRINGS)
    if not present.any():
        return False
    non_weak = present & ~lower.isin(_WEAK_AMBIGUOUS_MISSING_STRINGS)
    if not non_weak.any():
        # Only weak / blank markers: treat as numeric-like so '-' becomes missing.
        return True
    numeric = pd.to_numeric(ser.where(non_weak), errors='coerce')
    return float(numeric.notna().sum()) / float(non_weak.sum()) >= MOSTLY_NUMERIC_COERCE_THRESHOLD


def missing_marker_token_set_for_series(
    ser: pd.Series,
    *,
    include_ambiguous: bool = True,
) -> Set[str]:
    """Tokens treated as missing for one series (storage wipe or comparison frame)."""
    tokens = set(_UNAMBIGUOUS_MISSING_STRINGS)
    if not include_ambiguous:
        return tokens
    tokens |= set(_STRONG_AMBIGUOUS_MISSING_STRINGS)
    if _series_mostly_numeric_aside_from_weak_missing(ser):
        tokens |= set(_WEAK_AMBIGUOUS_MISSING_STRINGS)
    return tokens


def coerce_mostly_numeric_object_columns(
    df: pd.DataFrame,
    *,
    threshold: float = MOSTLY_NUMERIC_COERCE_THRESHOLD,
) -> pd.DataFrame:
    """
    Promote object/string columns that are mostly parseable as numbers.

    Used after read-time token normalization, never inside
    ``normalize_missing_values``. Logs how many non-numeric cells become NaN.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        ser = out[col]
        if not isinstance(ser, pd.Series):
            continue
        if pd.api.types.is_numeric_dtype(ser):
            continue
        if not (
            is_categorical_dtype_safe(ser)
            or ser.dtype == object
            or _is_string_dtype(ser)
        ):
            continue
        n_present = int(ser.notna().sum())
        if n_present == 0:
            continue
        numeric = pd.to_numeric(ser, errors='coerce')
        # Ratio among non-null cells (missing tokens already NaN) so a single
        # wiped sentinel does not block promoting an otherwise numeric column.
        if numeric.notna().sum() < threshold * n_present:
            continue
        n_lost = int((ser.notna() & numeric.isna()).sum())
        if n_lost:
            logger.info(
                "Numeric coerce on {!r} dropped {} non-numeric value(s) "
                "(e.g. censored labs or graded codes → NaN)",
                col,
                n_lost,
            )
        out[col] = numeric
    return out


def coerce_numeric_for_imputation(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Ensure selected columns are numeric (non-parsable values -> NaN)."""
    if df is None or df.empty:
        return df
    out = df.copy()
    cols = list(columns) if columns is not None else list(out.columns)
    for col in cols:
        if col not in out.columns:
            continue
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors='coerce')
    return out


def prepare_matrix_for_imputation(
    X: Union[pd.DataFrame, np.ndarray],
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Normalize missing tokens and coerce to numeric before sklearn imputation."""
    if isinstance(X, pd.DataFrame):
        # Feature matrix only, so apply ambiguous tokens here.
        X_df = normalize_missing_values(X.copy(), apply_ambiguous=True)
        col_names = list(columns) if columns is not None else list(X_df.columns)
    else:
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        col_names = list(columns) if columns is not None else [f'f{i}' for i in range(arr.shape[1])]
        X_df = pd.DataFrame(arr, columns=col_names[: arr.shape[1]])

    return coerce_numeric_for_imputation(X_df, columns=col_names)


def fill_remaining_nan(
    data: Union[pd.DataFrame, np.ndarray],
    column_fill: Optional[dict] = None,
) -> np.ndarray:
    """
    Fill any NaN left after imputation (e.g. all-NaN column in a fold).

    column_fill: optional {col_index or col_name: value}; unused columns use column median or 0.
    """
    if isinstance(data, pd.DataFrame):
        arr = data.to_numpy(dtype=float, copy=True)
        col_names = list(data.columns)
    else:
        arr = np.asarray(data, dtype=float).copy()
        col_names = None

    if not np.isnan(arr).any():
        return arr

    n_cols = arr.shape[1]
    for j in range(n_cols):
        col = arr[:, j]
        if not np.isnan(col).any():
            continue
        fill_val = 0.0
        if column_fill and col_names and col_names[j] in column_fill:
            fill_val = float(column_fill[col_names[j]])
        elif column_fill and j in column_fill:
            fill_val = float(column_fill[j])
        else:
            med = np.nanmedian(col)
            fill_val = float(med) if not np.isnan(med) else 0.0
        arr[:, j] = np.where(np.isnan(col), fill_val, col)

    return arr


def read_csv_normalized(
    path: str,
    exclude_columns: Optional[Sequence[str]] = None,
    **kwargs,
) -> pd.DataFrame:
    """read_csv with unambiguous na_values; protect exclude_columns from ambiguous tokens.

    ``exclude_columns is None``: target not yet known, so unambiguous only.
    ``exclude_columns`` is a list (possibly empty): apply ambiguous on every
    non-excluded column (an empty list means all columns are features).
    """
    read_kwargs = dict(READ_NA_KWARGS)
    read_kwargs.update(kwargs)
    # Callers may pass exclude_columns via kwargs by mistake; strip it.
    read_kwargs.pop('exclude_columns', None)
    df = pd.read_csv(path, **read_kwargs)
    known = exclude_columns is not None
    exclude = list(exclude_columns) if known else None
    return normalize_missing_values(
        df,
        exclude_columns=exclude,
        apply_ambiguous=known,
    )


def extract_target_series(df: pd.DataFrame, target_column: str) -> pd.Series:
    """Return a 1D target series; raises if column missing or ambiguous duplicates."""
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in data. "
            f"Available columns: {list(df.columns)[:20]}..."
        )
    loc = df.columns.get_loc(target_column)
    if isinstance(loc, slice):
        block = df.iloc[:, loc]
    elif isinstance(loc, np.ndarray):
        block = df.iloc[:, loc]
    else:
        block = df[target_column]

    if isinstance(block, pd.DataFrame):
        if block.shape[1] != 1:
            raise ValueError(
                f"Target column '{target_column}' is duplicated {block.shape[1]} times in the dataset. "
                "Remove duplicate column names before running the pipeline."
            )
        y = block.iloc[:, 0]
    else:
        y = block

    return pd.Series(y, index=df.index, name=target_column).squeeze()


def drop_target_from_features(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Remove every column named target_column from feature matrix X."""
    return df.loc[:, df.columns != target_column].copy()


def sanitize_target_series(y: pd.Series, task_type: str = 'regression') -> pd.Series:
    """Coerce target to numeric (regression) and replace inf with NaN."""
    y = pd.Series(y, copy=True).squeeze()
    if task_type == 'regression':
        y = pd.to_numeric(y, errors='coerce')
        y = y.replace([np.inf, -np.inf], np.nan)
    return y


def drop_external_rows_without_target(X, y, sample_ids=None):
    """Drop external rows whose target is missing or non-finite (they cannot be
    scored), keeping X and sample IDs aligned. Returns (X, y, sample_ids, n_dropped)."""
    numeric = pd.to_numeric(y, errors='coerce')
    invalid = y.isna()
    if numeric.notna().sum() == y.notna().sum():  # numeric target: also drop +/-inf
        invalid = invalid | ~np.isfinite(numeric.astype(float))
    n_dropped = int(invalid.sum())
    if n_dropped:
        keep = ~invalid
        X, y = X.loc[keep], y.loc[keep]
        if sample_ids is not None:
            sample_ids = sample_ids.loc[keep]
        print(
            f'[EXTERNAL] Dropped {n_dropped}/{len(invalid)} external row(s) with a missing '
            f'or non-finite target (they cannot be evaluated).'
        )
    return X, y, sample_ids, n_dropped


def split_features_and_target(
    df: pd.DataFrame,
    target_column: str,
    task_type: str = 'regression',
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Build (X, y) for supervised learning; drop rows with invalid targets.

    Returns (X, y, report) where report describes dropped rows / NaN in target.
    """
    y_raw = extract_target_series(df, target_column)
    y = sanitize_target_series(y_raw, task_type=task_type)
    X = drop_target_from_features(df, target_column)
    # Features only: map ambiguous missing tokens.
    X = normalize_missing_values(X, apply_ambiguous=True)

    invalid = y.isna()
    if task_type == 'regression':
        invalid = invalid | ~np.isfinite(y.astype(float))

    report = {
        'target_column': target_column,
        'rows_before': len(df),
        'target_nan_before_drop': int(y.isna().sum()),
        'rows_dropped_invalid_target': int(invalid.sum()),
    }

    if invalid.any():
        X = X.loc[~invalid].copy()
        y = y.loc[~invalid].copy()

    if len(y) == 0:
        raise ValueError(
            f"Target column '{target_column}' has no valid values after cleaning. "
            f"Original missing/invalid count: {report['target_nan_before_drop']}."
        )

    if report['rows_dropped_invalid_target']:
        logger.warning(
            f"Dropped {report['rows_dropped_invalid_target']} row(s) with missing/invalid "
            f"target '{target_column}' before train/test split."
        )

    return X, y, report


def missing_value_report(df: pd.DataFrame) -> dict:
    """Summary of missing cells per column."""
    if df is None or df.empty:
        return {'total_missing': 0, 'columns_with_missing': {}}
    miss = df.isna().sum()
    cols = {str(k): int(v) for k, v in miss.items() if v > 0}
    return {
        'total_missing': int(miss.sum()),
        'columns_with_missing': cols,
    }


def is_categorical_dtype_safe(series: pd.Series) -> bool:
    if not isinstance(series, pd.Series):
        return False
    if pd.api.types.is_bool_dtype(series):
        return True
    if pd.api.types.is_categorical_dtype(series):
        return True
    if pd.api.types.is_object_dtype(series):
        return True
    if hasattr(pd, 'StringDtype') and isinstance(series.dtype, pd.StringDtype):
        return True
    return False


def _is_string_dtype(series: pd.Series) -> bool:
    if not isinstance(series, pd.Series):
        return False
    return hasattr(pd, 'StringDtype') and isinstance(series.dtype, pd.StringDtype)
