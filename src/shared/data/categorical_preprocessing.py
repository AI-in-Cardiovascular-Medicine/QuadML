# -*- coding: utf-8 -*-
"""
Encode mixed-type tabular columns into numeric form for imputation, scaling and sklearn.

``prepare_dataframe_for_ml`` strips whitespace, normalizes missing markers,
drops identifier columns (keeping their values in the report for
interpretability) and encodes the rest. Protected columns (label, duration,
event) stay a single column (numeric, binary 0/1 or factorized), never one-hot. Feature categoricals become binary
0/1, one-hot, or factorized above ``max_onehot_categories`` levels. Binary uses
float when NaNs exist so imputation still sees the gaps. The report's
``encoding_spec`` replays the same encoding on test, external or deployment data.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import OneHotEncoder

from shared.data.missing_values import (
    MOSTLY_NUMERIC_COERCE_THRESHOLD,
    _MISSING_STRINGS,
    normalize_missing_values,
)

# Whole-token name hints (split on '_', '-', spaces, and camelCase). A hint does
# not by itself remove a continuous numeric column.
ID_NAME_HINTS = (
    'id', 'patient', 'subject', 'sample', 'case', 'mrn', 'accession',
    'record', 'uid', 'uuid', 'identifier', 'participant', 'specimen',
    'user', 'code', 'index',
)

# Strong ID tokens: near-unique integer / whole-number float columns with these
# names are dropped even when stored as float or sparse ints. Weaker
# hints like ``code`` / ``index`` still use the continuous-gate path so
# zip_code and frailty_index are not removed.
_STRONG_ID_NAME_HINTS = frozenset({
    'id', 'patient', 'subject', 'sample', 'mrn', 'accession',
    'record', 'uid', 'uuid', 'identifier', 'participant', 'specimen', 'user',
})

# Text to 0/1 for common binary encodings (lowercase keys)
BINARY_VALUE_MAP: Dict[str, int] = {
    '0': 0, '1': 1, '0.0': 0, '1.0': 1,
    'yes': 1, 'no': 0, 'y': 1, 'n': 0,
    'true': 1, 'false': 0,
    'positive': 1, 'negative': 0, 'pos': 1, 'neg': 0,
    '+': 1, '-': 0, '(+)': 1, '(-)': 0,
    'male': 1, 'female': 0, 'm': 1, 'f': 0,
    'dead': 1, 'death': 1, 'died': 1, 'deceased': 1, 'fatal': 1,
    'event': 1, 'failed': 1, 'failure': 1,
    'live': 0, 'alive': 0, 'living': 0, 'survived': 0, 'survival': 0,
    'censored': 0, 'no event': 0, 'no_event': 0,
    'present': 1, 'absent': 0,
    'malignant': 1, 'benign': 0,
    'relapse': 1, 'relapsed': 1, 'recurrence': 1, 'recurred': 1,
    'progression': 1, 'progressed': 1, 'remission': 0, 'stable': 0,
}

# Spellings of one answer; dictionary words outside a common group keep distinct
# meanings (relapse vs progression, remission vs stable) and must not share a code.
_BINARY_SYNONYM_GROUPS = (
    frozenset({'1', '1.0', 'yes', 'y', 'true'}),
    frozenset({'0', '0.0', 'no', 'n', 'false'}),
    frozenset({'positive', 'pos', '+', '(+)'}), frozenset({'negative', 'neg', '-', '(-)'}),
    frozenset({'male', 'm'}), frozenset({'female', 'f'}),
    frozenset({'dead', 'death', 'died', 'deceased'}),
    frozenset({'live', 'alive', 'living', 'survived'}),
    frozenset({'failed', 'failure'}),
    frozenset({'censored', 'no event', 'no_event'}),
    frozenset({'relapse', 'relapsed'}), frozenset({'recurrence', 'recurred'}),
    frozenset({'progression', 'progressed'}),
)


def dictionary_codes_are_synonyms(mapping: Dict[str, int]) -> bool:
    """True when tokens sharing a 0/1 code are spellings of the same answer."""
    by_code: Dict[int, Set[str]] = {}
    for token, code in mapping.items():
        by_code.setdefault(int(code), set()).add(str(token))
    return all(
        len(tokens) == 1 or any(tokens <= group for group in _BINARY_SYNONYM_GROUPS)
        for tokens in by_code.values()
    )


_ALPHANUM_ID_PATTERN = re.compile(r'^[A-Za-z]+\d+[A-Za-z0-9]*$')
_CAMEL_BOUNDARY = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')


def _normalize_token(val: Any) -> str:
    if pd.isna(val):
        return ''
    return str(val).strip().lower()


def _count_unseen_values(ser: pd.Series, known: Any, *, normalize: bool = False) -> int:
    """Count non-null values in ``ser`` not present in a reused training-fit
    vocabulary/code map ``known``. Missing values are not counted, since
    they are ordinary missing data, not an unrecognized category.
    """
    non_null = ser.dropna()
    if non_null.empty:
        return 0
    keys = non_null.map(_normalize_token) if normalize else non_null.astype(str)
    known_set = known if isinstance(known, (set, frozenset)) else set(known)
    return int((~keys.isin(known_set)).sum())


_US_THOUSANDS = r'^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$'


def _coerce_numeric_text(ser: pd.Series) -> Tuple[pd.Series, int]:
    """Parse a text column that was numeric in training (decimal comma accepted);
    returns the numeric series and how many non-missing values could not be parsed.

    Unambiguous US thousands separators (``1,234,567``, ``1,234.5``) are removed.
    A single comma (``1,234``) stays a decimal comma; a column where every
    such value has exactly 3 digits after the comma gets a warning."""
    text = ser.astype(str).str.strip()
    us = text.str.match(_US_THOUSANDS) & (
        (text.str.count(',') > 1) | text.str.contains('.', regex=False)
    )
    text = text.where(~us, text.str.replace(',', '', regex=False))
    single = text.str.match(r'^[+-]?\d+,\d+$') & ser.notna()
    if single.any() and text[single].str.match(r'^[+-]?[1-9]\d{0,2},\d{3}$').all():
        logger.warning(
            'Column {!r}: values like {!r} were read with a decimal comma; if the comma '
            'is a thousands separator, remove it in the source file.',
            ser.name, text[single].iloc[0],
        )
    text = text.str.replace(r'^([+-]?\d+),(\d+)$', r'\1.\2', regex=True)
    numeric = pd.to_numeric(text.where(ser.notna()), errors='coerce')
    return numeric, int((ser.notna() & numeric.isna()).sum())


def _coerce_mostly_numeric_text_features(
    out: pd.DataFrame,
    protected: Set[str],
    record_id_column: Optional[str],
    report: Dict[str, Any],
) -> None:
    """In place: text feature columns whose non-missing values parse as numbers in
    at least MOSTLY_NUMERIC_COERCE_THRESHOLD of cases become numeric; the other
    values become missing and are counted in ``report['numeric_text_coerced']``."""
    from shared.data.missing_values import MOSTLY_NUMERIC_COERCE_THRESHOLD
    from shared.data.sample_id import resolve_record_id_column

    skip = set(protected)
    try:
        resolved_id = resolve_record_id_column(out, exclude=list(protected), user_column=record_id_column)
    except Exception:
        resolved_id = None
    # Keep the record ID as text so sidecar values (e.g. '000123') are unchanged.
    skip.update(c for c in (record_id_column, resolved_id) if c)
    coerced: Dict[str, int] = {}
    for col in list(out.columns):
        if col in skip:
            continue
        ser = out[col]
        if not isinstance(ser, pd.Series) or not is_categorical_dtype(ser) \
                or pd.api.types.is_bool_dtype(ser):
            continue
        n_present = int(ser.notna().sum())
        if n_present == 0:
            continue
        numeric, n_failed = _coerce_numeric_text(ser)
        if n_present - n_failed >= MOSTLY_NUMERIC_COERCE_THRESHOLD * n_present:
            out[col] = numeric
            coerced[col] = n_failed
            if n_failed:
                logger.info(
                    "Numeric text column {!r}: {} non-numeric value(s) set to missing "
                    "(e.g. censored labs such as '<5')",
                    col,
                    n_failed,
                )
    report['numeric_text_coerced'] = coerced


def _mask_target_missing_markers(ser: pd.Series, *, log: bool = True) -> Tuple[pd.Series, bool]:
    """Missing markers ('?', 'unknown', 'missing', 'n/a', ...) in a label/event column
    become NaN, as in features, so they never form a class. Weak tokens
    ('none', '-', '.') count as missing only when every other value is a number, so a
    'None' class beside 'present'/'absent' stays. Returns (series, flag); the flag
    is True only when some marker was masked and every other value is a number."""
    from shared.data.missing_values import _MISSING_STRINGS, _WEAK_AMBIGUOUS_MISSING_STRINGS

    if pd.api.types.is_numeric_dtype(ser) or pd.api.types.is_bool_dtype(ser):
        return ser, False
    tokens = ser.astype(str).str.strip().str.lower()
    weak = ser.notna() & tokens.isin(_WEAK_AMBIGUOUS_MISSING_STRINGS)
    strong = ser.notna() & tokens.isin(_MISSING_STRINGS) & ~weak
    rest = ser[ser.notna() & ~strong & ~weak]
    numeric_rest = not rest.empty and bool(pd.to_numeric(rest, errors='coerce').notna().all())
    masked = strong | weak if numeric_rest else strong
    if not masked.any():
        return ser, False
    if log:
        counts = tokens[masked].value_counts().to_dict()
        print(f'[PREPROCESS] Label {ser.name!r}: missing markers {counts} treated as missing target')
    return ser.mask(masked), numeric_rest


def coerce_numeric_outcome(ser: pd.Series, col: str) -> pd.Series:
    """Survival duration / regression target as numbers. Missing markers become
    missing; any other text raises instead of being factorized into arbitrary codes."""
    if pd.api.types.is_numeric_dtype(ser):
        return pd.to_numeric(ser, errors='coerce')
    text = ser.astype(str).str.strip()
    is_missing = ser.isna() | text.str.lower().isin(_MISSING_STRINGS)
    numeric = pd.to_numeric(text.where(~is_missing), errors='coerce')
    bad = ~is_missing & numeric.isna()
    if bad.any():
        examples = list(dict.fromkeys(text[bad].tolist()))[:5]
        raise ValueError(
            f'Column "{col}" is used as a numeric outcome (survival duration or regression '
            f'target) but {int(bad.sum())} value(s) are not numbers, e.g. {examples}. '
            'Remove units or text from these values (or leave them empty) and run again.'
        )
    return numeric


def is_categorical_dtype(series: pd.Series) -> bool:
    """True if column should be treated as categorical for encoding."""
    # Duplicate column names make df[col] a DataFrame; never treat that as categorical.
    if not isinstance(series, pd.Series):
        return False
    if pd.api.types.is_bool_dtype(series):
        return True
    if pd.api.types.is_categorical_dtype(series):
        return True
    if pd.api.types.is_object_dtype(series):
        return True
    # pandas StringDtype
    if hasattr(pd, 'StringDtype') and isinstance(series.dtype, pd.StringDtype):
        return True
    return False


def _strip_categorical_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip leading/trailing whitespace (incl. tabs) on object/string columns.

    Dirty CSVs often have values like 'ckd\\t' or '\\tno' that look distinct to
    pandas but should be the same category; without this, one-hot name
    sanitization can create duplicate columns and break later dtype checks.
    """
    out = df
    for col in list(out.columns):
        ser = out[col]
        if not isinstance(ser, pd.Series):
            continue
        if not (pd.api.types.is_object_dtype(ser) or _is_pandas_string_dtype(ser)):
            continue
        stripped = ser.map(lambda v: v.strip() if isinstance(v, str) else v)
        if not stripped.equals(ser):
            out = out.copy() if out is df else out
            out[col] = stripped
    return out


def _is_pandas_string_dtype(series: pd.Series) -> bool:
    return hasattr(pd, 'StringDtype') and isinstance(series.dtype, pd.StringDtype)


def _unique_feature_names(names: Sequence[str]) -> List[str]:
    """Ensure one-hot output column names are unique."""
    seen: Dict[str, int] = {}
    unique: List[str] = []
    for name in names:
        base = name or 'missing'
        if base not in seen:
            seen[base] = 0
            unique.append(base)
            continue
        seen[base] += 1
        unique.append(f'{base}_{seen[base]}')
    return unique


def _identifier_name_tokens(col_name: str) -> Set[str]:
    """Split a column name into lowercase whole tokens."""
    text = _CAMEL_BOUNDARY.sub(' ', str(col_name).strip())
    return {part.lower() for part in re.split(r'[^A-Za-z0-9]+', text) if part}


def _name_has_identifier_token(col_name: str) -> bool:
    """True when a hint is a whole token, not a substring (``id`` in ``width``)."""
    return bool(_identifier_name_tokens(col_name) & {hint.lower() for hint in ID_NAME_HINTS})


def _name_has_strong_identifier_token(col_name: str) -> bool:
    """Strong ID tokens (patient/id/mrn/...) including glued names like ``patientid``."""
    tokens = _identifier_name_tokens(col_name)
    if tokens & _STRONG_ID_NAME_HINTS:
        return True
    compact = (
        str(col_name).strip().lower()
        .replace('_', '')
        .replace('-', '')
        .replace(' ', '')
    )
    if len(compact) > 2 and compact.endswith('id'):
        # Avoid casual words that merely end in "id" (paid, solid, ...) unless
        # they also carry an ID stem.
        stems = (
            'patient', 'subject', 'sample', 'record', 'specimen', 'user',
            'image', 'doc', 'document', 'case', 'mrn',
        )
        if any(compact == f'{stem}id' or compact.startswith(stem) for stem in stems):
            return True
        if compact in {'patientid', 'subjectid', 'sampleid', 'recordid', 'specimenid',
                       'userid', 'caseid', 'imageid', 'docid'}:
            return True
    return False


_ENTITY_ID_TOKENS = frozenset({
    'patient', 'subject', 'sample', 'record', 'participant', 'specimen', 'user',
})
_ID_TYPE_TOKENS = frozenset({'no', 'nr', 'num', 'number', 'code', 'key', 'index'})


def _name_is_id_for_integer_rule(col_name: str) -> bool:
    """Strong ID name for the near-unique integer rule: an entity word alone
    (``patient_age``, ``subject_weight``) is not enough; it needs an ID-type token
    (``patient_id``, ``subject_no``) or to be the bare entity name (``Patient``)."""
    if not _name_has_strong_identifier_token(col_name):
        return False
    tokens = _identifier_name_tokens(col_name)
    if (tokens & _STRONG_ID_NAME_HINTS) - _ENTITY_ID_TOKENS:
        return True  # id, mrn, uid, accession, ...
    if tokens <= _ENTITY_ID_TOKENS or tokens & _ID_TYPE_TOKENS:
        return True
    compact = str(col_name).strip().lower().replace('_', '').replace('-', '').replace(' ', '')
    return compact.endswith('id')


def _is_continuous_numeric(series: pd.Series) -> bool:
    """
    True for float columns, and for integer columns that don't look like an
    auto-increment-style key. A real record ID densely fills a contiguous
    range (e.g. 0..n-1); a measurement stored as int (zip code, severity
    score) usually repeats across rows and spans a much wider range than its
    number of distinct values, so it stays eligible for name-hint protection.
    """
    if not isinstance(series, pd.Series):
        return False
    if pd.api.types.is_float_dtype(series):
        return True
    if not pd.api.types.is_integer_dtype(series):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    n_unique = non_null.nunique()
    span = int(non_null.max()) - int(non_null.min()) + 1
    looks_sequential = span > 0 and (n_unique / span) >= 0.8
    return not (looks_sequential and n_unique >= 3)


def _looks_like_integer_id_values(series: pd.Series) -> bool:
    """Integer dtype, or float dtype whose non-null values are all whole numbers."""
    if pd.api.types.is_integer_dtype(series):
        return True
    if not pd.api.types.is_float_dtype(series):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    values = non_null.to_numpy(dtype=float)
    return bool(np.allclose(values, np.round(values)))


def _is_exact_record_id_name(col_name: str) -> bool:
    from shared.data.sample_id import RECORD_ID_COMMON_NAMES

    low = str(col_name).strip().lower()
    common = {n.lower() for n in RECORD_ID_COMMON_NAMES}
    compact_common = {n.replace('_', '').replace(' ', '') for n in common}
    compact = low.replace('_', '').replace('-', '').replace(' ', '')
    return (
        low in common
        or low.replace('_', ' ') in common
        or compact in compact_common
    )


def is_likely_identifier_column(col_name: str, series: pd.Series, n_rows: int) -> bool:
    """
    Detect ID / record keys (e.g. p0010, PAT-12) that should not be one-hot encoded.

    Exact ID names (``id``, ``patient_id``, ...) count even with repeated values.
    Strong name hints plus near-unique whole-number values count even as float.
    Weak hints (``code``, ``index``) also need the non-continuous gate, so
    zip_code / frailty_index stay features.
    """
    if n_rows < 2:
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    if _is_exact_record_id_name(col_name):
        return True

    name_has_id_hint = _name_has_identifier_token(col_name)
    strong_id_name = _name_has_strong_identifier_token(col_name)

    n_unique = non_null.nunique()
    unique_ratio = n_unique / max(n_rows, 1)

    # Very high cardinality text is likely an ID
    if is_categorical_dtype(series) and unique_ratio > 0.85 and n_unique > 20:
        return True
    # Nearly one unique value per row (common for patient/sample IDs)
    if is_categorical_dtype(series) and n_rows > 3 and unique_ratio >= 0.95 and n_unique >= max(3, n_rows - 2):
        return True

    # PatientID / MRN_number as float or sparse ints: ID name plus near-unique
    # integer-like values, without requiring the continuous gate.
    if (
        _name_is_id_for_integer_rule(col_name)
        and _looks_like_integer_id_values(series)
        and unique_ratio >= 0.95
        and n_unique >= 3
    ):
        return True

    if name_has_id_hint and not _is_continuous_numeric(series):
        if pd.api.types.is_numeric_dtype(series):
            if unique_ratio >= 0.95:
                return True
        elif unique_ratio >= 0.9 and n_unique >= 3:
            return True

    # Values look like p0010, ABC123, etc.
    as_str = non_null.astype(str).str.strip()
    if len(as_str) >= 5:
        match_ratio = as_str.str.match(_ALPHANUM_ID_PATTERN, na=False).mean()
        if match_ratio >= 0.8 and n_unique > 10 and unique_ratio >= 0.9:
            return True

    return False


def _factorize_keep_missing(ser: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    """Integer codes for the text labels; missing values stay NaN (never a class)."""
    present = ser.notna()
    codes, uniques = pd.factorize(ser[present].astype(str))
    encoded = pd.Series(np.nan, index=ser.index)
    encoded[present] = codes
    if not (~present).any():
        encoded = encoded.astype(int)
    return encoded, {str(u): int(i) for i, u in enumerate(uniques)}


def encode_binary_text_series(
    series: pd.Series,
    *,
    custom_map: Optional[Dict[str, int]] = None,
) -> Tuple[pd.Series, bool, Dict[str, int]]:
    """
    Map a binary text/bool column to integers 0/1.

    Returns (encoded_series, success, mapping_used).
    """
    mapping: Dict[str, int] = dict(BINARY_VALUE_MAP)
    if custom_map:
        mapping.update({str(k).strip().lower(): int(v) for k, v in custom_map.items()})

    if pd.api.types.is_bool_dtype(series):
        # Lowercase keys so reuse lookups via _normalize_token match.
        return series.astype(int), True, {'true': 1, 'false': 0}

    raw = series.copy()
    # Preserve original missingness; only require non-null values to map.
    mapped = raw.map(
        lambda v: np.nan if pd.isna(v) else mapping.get(_normalize_token(v), np.nan)
    )
    unmapped_non_null = raw.notna() & mapped.isna()

    if unmapped_non_null.any():
        # Try numeric coercion for values already 0/1
        numeric = pd.to_numeric(raw, errors='coerce')
        if numeric.notna().all() and set(numeric.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
            return numeric.astype(int), True, {}

    if unmapped_non_null.any():
        uniq = sorted({_normalize_token(v) for v in raw.dropna().unique()})
        return mapped, False, {u: mapping.get(u, -1) for u in uniq}

    used = {
        _normalize_token(v): int(mapped.iloc[i])
        for i, v in enumerate(raw)
        if pd.notna(v)
    }
    # Keep NaN for missing inputs; use float to allow NA, else int when complete.
    if mapped.isna().any():
        return mapped.astype(float), True, used
    return mapped.astype(int), True, used


def _encode_two_level_series(
    series: pd.Series, *, orient_by_dictionary: bool = False,
) -> Tuple[pd.Series, bool, Dict[str, int]]:
    """0/1 for any two-level column outside ``BINARY_VALUE_MAP`` (alphabetical
    order: first level -> 0). Missing values stay NaN.

    With ``orient_by_dictionary`` (targets/events), a pair where exactly one level is
    a dictionary word keeps that word's meaning (e.g. dead=1, so lost=0)."""
    tokens = sorted({_normalize_token(v) for v in series.dropna().unique()})
    if len(tokens) != 2:
        return series, False, {}
    mapping = {tok: code for code, tok in enumerate(tokens)}
    if orient_by_dictionary:
        known = [t for t in tokens if t in BINARY_VALUE_MAP]
        if len(known) == 1:
            other = tokens[1] if known[0] == tokens[0] else tokens[0]
            mapping = {known[0]: BINARY_VALUE_MAP[known[0]], other: 1 - BINARY_VALUE_MAP[known[0]]}
    encoded = series.map(lambda v: np.nan if pd.isna(v) else mapping[_normalize_token(v)])
    if encoded.isna().any():
        return encoded.astype(float), True, mapping
    return encoded.astype(int), True, mapping


def _first_display_labels(series: pd.Series) -> Dict[str, str]:
    """Map each normalized token to the first original string seen (for File Selection messages)."""
    display: Dict[str, str] = {}
    for value in series.dropna():
        token = _normalize_token(value)
        if token and token not in display:
            display[token] = str(value).strip()
    return display


def _strip_series_strings(series: pd.Series) -> pd.Series:
    """Match ``_strip_categorical_strings`` so File Selection preview agrees with encoding."""
    ser = pd.Series(series)
    if ser.empty:
        return ser
    if not (
        is_categorical_dtype(ser)
        or pd.api.types.is_object_dtype(ser)
        or pd.api.types.is_string_dtype(ser)
    ):
        return ser
    return ser.map(lambda v: v.strip() if isinstance(v, str) else v)


def resolve_binary_label_encoding_preview(
    series: pd.Series,
) -> Optional[Dict[str, Any]]:
    """
    How a binary target would be mapped to 0/1 in preprocessing.

    Returns ``{'zero': display, 'one': display, 'mapping': {...}}``, or ``None``
    when the column is not a 0/1-encoded two-class label. Strips trailing tabs
    (e.g. ``'ckd\\t'``) like ``prepare_dataframe_for_ml``.
    """
    if series is None:
        return None
    # Duplicate column names make df[col] a DataFrame; reject it.
    if isinstance(series, pd.DataFrame):
        return None
    ser = _strip_series_strings(pd.Series(series))
    # Same marker masking as the label encoder, so '?' is not counted as a level.
    ser, _ = _mask_target_missing_markers(ser, log=False)
    non_null = ser.dropna()
    if non_null.empty:
        return None

    display = _first_display_labels(ser)

    if pd.api.types.is_bool_dtype(ser):
        return {
            'zero': display.get('false', 'False'),
            'one': display.get('true', 'True'),
            'mapping': {'false': 0, 'true': 1},
        }

    encoded, ok, mapping = encode_binary_text_series(ser)
    if ok and mapping and not dictionary_codes_are_synonyms(mapping):
        return None  # distinct dictionary words: multiclass, not 0/1
    if ok and mapping:
        # Pure 0/1 (or 0.0/1.0) columns are already encoded; no File Selection alarm.
        tokens = set(mapping.keys())
        if tokens <= {'0', '1', '0.0', '1.0'}:
            return None
        by_code = {int(code): tok for tok, code in mapping.items()}
        if 0 in by_code and 1 in by_code:
            return {
                'zero': display.get(by_code[0], by_code[0]),
                'one': display.get(by_code[1], by_code[1]),
                'mapping': dict(mapping),
            }
        return None

    if ok and not mapping:
        # Already numeric 0/1; nothing useful to alarm about in File Selection.
        return None

    # Count levels after normalization (tabs/case), not raw nunique.
    tokens = {_normalize_token(v) for v in non_null.unique()}
    tokens.discard('')
    if len(tokens) != 2:
        return None

    # Same orientation as the label encoder (dictionary word keeps its meaning).
    _encoded, ok2, mapping2 = _encode_two_level_series(ser, orient_by_dictionary=True)
    if not ok2 or not mapping2:
        return None
    by_code = {int(code): tok for tok, code in mapping2.items()}
    return {
        'zero': display.get(by_code[0], by_code[0]),
        'one': display.get(by_code[1], by_code[1]),
        'mapping': dict(mapping2),
    }


def format_binary_label_encoding_message(
    series: pd.Series,
    *,
    column_name: Optional[str] = None,
) -> Optional[str]:
    """User-facing File Selection alarm for binary 0/1 target mapping."""
    preview = resolve_binary_label_encoding_preview(series)
    if not preview:
        return None
    col = str(column_name or 'target').strip() or 'target'
    zero = preview['zero']
    one = preview['one']
    return (
        f'⚠ Binary label encoding for {col!r}: '
        f'{zero!r} → 0 (negative class), {one!r} → 1 (positive class). '
        f'Sensitivity, precision, F1, and related metrics use the positive class.'
    )


def _one_hot_column(
    df: pd.DataFrame,
    col: str,
    max_categories: int,
) -> Tuple[pd.DataFrame, OneHotEncoder]:
    """One-hot encode a single column; returns (expanded dataframe, fitted encoder).

    The encoder is returned so training data's vocabulary can be reused on other
    data via ``_apply_fitted_one_hot_column``. Missing values become
    ``__MISSING__`` before string cast and rare-level collapse, so NaN never
    becomes ``'nan'`` or ``__OTHER__`` (cardinality counts observed levels only).
    """
    raw = df[col]
    missing_mask = raw.isna()
    # fillna before astype(str): otherwise NaN becomes 'nan' and fillna is a no-op.
    series = raw.fillna('__MISSING__').astype(str)
    observed = series.loc[~missing_mask]
    n_observed = int(observed.nunique()) if len(observed) else 0
    if n_observed > max_categories:
        top = observed.value_counts().head(max_categories - 1).index
        keep = set(top) | {'__MISSING__'}
        series = series.where(series.isin(keep), other='__OTHER__')

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    transformed = encoder.fit_transform(series.values.reshape(-1, 1))
    out = _one_hot_result_frame(df, col, encoder, transformed)
    return out, encoder


def _apply_fitted_one_hot_column(df: pd.DataFrame, col: str, encoder: OneHotEncoder) -> pd.DataFrame:
    """Transform one column through an already-fitted OneHotEncoder.

    Unseen levels map to ``__OTHER__`` if it was created at fit time, else to an
    all-zero row. Missing values use training's missing category if any, else
    stay missing so the training imputer fills them.
    """
    missing = df[col].isna().to_numpy()
    series = df[col].astype(str)
    categories = [str(c) for c in encoder.categories_[0]]
    known = set(categories)
    missing_category = next((c for c in categories if c in _MISSING_CATEGORY_TOKENS), None)
    if missing_category is not None:
        series = series.where(~missing, missing_category)
    if '__OTHER__' in known:
        # Remap non-vocabulary levels (incl. fit-time rare levels) to OTHER;
        # do not pull true missing into OTHER when training had no missing cat.
        unknown = ~series.isin(known)
        if missing_category is None:
            unknown = unknown & ~missing
        series = series.where(~unknown, other='__OTHER__')
    transformed = encoder.transform(series.values.reshape(-1, 1))
    if missing_category is None and missing.any():
        transformed = np.asarray(transformed, dtype=float)
        transformed[missing, :] = np.nan
    return _one_hot_result_frame(df, col, encoder, transformed)


def _one_hot_result_frame(
    df: pd.DataFrame,
    col: str,
    encoder: OneHotEncoder,
    transformed: np.ndarray,
) -> pd.DataFrame:
    categories = encoder.categories_[0]
    new_names = _unique_feature_names(
        [f'{col}_{_safe_feature_name(cat)}' for cat in categories]
    )
    out = pd.DataFrame(transformed, columns=new_names, index=df.index)
    return pd.concat([df.drop(columns=[col]), out], axis=1)


# String forms a missing categorical takes once cast with ``astype(str)``.
_MISSING_CATEGORY_TOKENS = frozenset({'nan', 'None', '<NA>', 'NaT', '__MISSING__'})


def _one_hot_missing_group(df: pd.DataFrame, col: str, encoder: OneHotEncoder) -> Dict[str, Any]:
    """Dummy columns of ``col`` and the one marking a missing value (if any)."""
    categories = [str(c) for c in encoder.categories_[0]]
    names = _unique_feature_names(
        [f'{col}_{_safe_feature_name(cat)}' for cat in categories]
    )
    missing_column = next(
        (name for cat, name in zip(categories, names) if cat in _MISSING_CATEGORY_TOKENS),
        None,
    )
    return {
        'columns': [n for n in names if n in df.columns],
        'missing_column': missing_column,
    }


def _factorized_missing_group(col: str, code_map: Dict[str, int]) -> Dict[str, Any]:
    """Factorized ``col`` and the code standing for a missing value (if any)."""
    missing_value = next(
        (code for value, code in code_map.items() if value in _MISSING_CATEGORY_TOKENS),
        None,
    )
    return {'columns': [col], 'missing_value': missing_value}


def _safe_feature_name(cat: Any) -> str:
    s = str(cat).strip()
    s = re.sub(r'[^\w]+', '_', s)
    return s[:60] if s else 'missing'


def prepare_dataframe_for_ml(
    df: pd.DataFrame,
    protected_columns: Optional[Sequence[str]] = None,
    *,
    max_onehot_categories: int = 25,
    drop_identifiers: bool = True,
    record_id_column: Optional[str] = None,
    reuse_encoding_spec: Optional[Dict[str, Any]] = None,
    numeric_columns: Optional[Sequence[str]] = None,
    event_columns: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convert categorical columns to numeric form for imputation / scaling / ML.

    Parameters
    ----------
    df : input dataframe (after cleaning)
    protected_columns : label, duration, event; encoded in place, never one-hot
    numeric_columns : protected columns that must be numbers (survival duration,
        regression target); text raises instead of being factorized
    event_columns : survival event columns, where several dictionary event words may share
        code 1 (composite event); other labels need distinct codes
    drop_identifiers : remove detected ID columns
    reuse_encoding_spec : ``report['encoding_spec']`` from an earlier training
        call. Replays every feature encoding decision (dropped IDs, binary /
        one-hot / factorized) instead of re-deriving it, so unseen categories read
        as unknown and factorized codes match across files. Protected binary
        labels outside BINARY_VALUE_MAP and multiclass labels reuse training code
        maps too, so a single-class external cohort keeps the right codes.

    Returns
    -------
    (transformed_df, report). ``report['encoding_spec']`` is only filled when
    ``reuse_encoding_spec`` is not given.
    """
    if df is None or df.empty:
        return df, {'error': 'empty dataframe'}

    is_reuse = reuse_encoding_spec is not None
    spec: Dict[str, Any] = reuse_encoding_spec or {}

    protected: Set[str] = {c for c in (protected_columns or []) if c and c in df.columns}
    composite_event: Set[str] = {c for c in (event_columns or []) if c}
    out = _strip_categorical_strings(df.copy())
    out = normalize_missing_values(out, exclude_columns=list(protected))
    n_rows = len(out)
    report: Dict[str, Any] = {
        'dropped_identifiers': [],
        'binary_encoded': [],
        'one_hot_encoded': [],
        # Fit only: {source_col: {'columns': [...], 'missing_column'|'missing_value': ...}}
        # so a post-split missing-rate rule can see categorical missingness
        # that encoding turned into its own category.
        'categorical_missing_groups': {},
        'protected_encoded': [],
        'skipped_high_cardinality': [],
        'failed_columns': [],
        # Populated only when reuse_encoding_spec is given: {col: count} of
        # values not present in the training-fit vocabulary/code map (e.g. a
        # category only an external file has). A column absent here had
        # none.
        'unseen_categories': {},
        # Reuse only: {col: count} of values that could not be parsed as numbers
        # in a column that was numeric in training (they become missing).
        'numeric_coercion_failures': {},
    }
    # Built only while fitting (not is_reuse); carries everything needed to
    # replay this call's FEATURE-column decisions on another dataframe.
    new_spec: Dict[str, Any] = {
        'binary': {},
        'one_hot': {},
        'high_cardinality_factorize': {},
        'mixed_numeric_coerce': [],
        'mixed_factorize': {},
        'protected_binary_factorize': {},
        'protected_multiclass_factorize': {},
        'protected_binary_dictionary': {},
    }

    # 0) Mostly numeric text features (e.g. lab values with '<5') become numeric
    #    before ID detection and categorical encoding, which would otherwise drop
    #    or one-hot them. Fit only; the external file follows 'numeric_features'.
    if not is_reuse:
        _coerce_mostly_numeric_text_features(out, protected, record_id_column, report)

    # 1) Drop identifier columns from features (never encode as dummy variables)
    #    Always capture sample_id values for local interpretability (LIME, etc.).
    if drop_identifiers:
        from shared.data.sample_id import (
            DETECTION_SYNTHETIC,
            is_no_id_column_selection,
            resolve_record_id_column,
        )

        resolved_id = resolve_record_id_column(
            out,
            exclude=list(protected),
            user_column=record_id_column,
        )
        explicit_id = (record_id_column or '').strip()
        no_id = is_no_id_column_selection(record_id_column)
        to_drop: List[str] = []
        if is_reuse:
            to_drop = [c for c in spec.get('dropped_identifiers', []) if c in out.columns]
        elif (not no_id) and explicit_id and explicit_id in out.columns:
            # Other standard ID names (mrn, accession, ...) go too, as without a selection.
            to_drop = [explicit_id] + [
                c for c in out.columns
                if c != explicit_id and c not in protected and _is_exact_record_id_name(c)
            ]
        else:
            for col in list(out.columns):
                if col in protected:
                    continue
                if is_likely_identifier_column(col, out[col], n_rows):
                    to_drop.append(col)
        if resolved_id and resolved_id in out.columns:
            report['sample_id_source_column'] = resolved_id
            # Keep values only for sidecar persistence (never for console logging).
            report['sample_id_values'] = [
                str(v).strip() if pd.notna(v) else ''
                for v in out[resolved_id].tolist()
            ]
            report['sample_id_n'] = len(report['sample_id_values'])
            report['sample_id_detection'] = (
                'user' if explicit_id else 'auto'
            )
        else:
            # Synthetic sample_1...sample_n are rebuilt at persist time, so the
            # full list is not stored in the report (it could flood the console
            # if the report is logged).
            report['sample_id_source_column'] = None
            report['sample_id_n'] = int(len(out))
            report['sample_id_detection'] = DETECTION_SYNTHETIC
        if to_drop:
            out = out.drop(columns=to_drop)
            report['dropped_identifiers'] = to_drop
            print(f"[PREPROCESS] ID column(s) removed from features: {', '.join(map(str, to_drop))}")
        new_spec['dropped_identifiers'] = to_drop
    else:
        from shared.data.sample_id import DETECTION_SYNTHETIC

        report['sample_id_source_column'] = None
        report['sample_id_n'] = int(len(out))
        report['sample_id_detection'] = DETECTION_SYNTHETIC

    # 2) Protected columns: binary text to 0/1, numeric strings to numbers.
    #
    # Binary labels outside BINARY_VALUE_MAP and multiclass labels both store
    # their training code map and reuse it for external/deployment data, as
    # feature columns do. remap_external_multiclass_labels is a safety net
    # when an external file was encoded without reuse_encoding_spec.
    reuse_protected_binary = spec.get('protected_binary_factorize', {}) if is_reuse else {}
    reuse_protected_multiclass = (
        spec.get('protected_multiclass_factorize', {}) if is_reuse else {}
    )
    reuse_protected_dictionary = (
        spec.get('protected_binary_dictionary', {}) if is_reuse else {}
    )

    def _apply_protected_label_map(
        ser: pd.Series, code_map: Dict[str, int], col_name: str,
    ) -> pd.Series:
        # Legacy factorize maps used original strings; alphabetical two-level
        # maps use normalized tokens; accept either key form.
        known = set(code_map.keys()) | {_normalize_token(k) for k in code_map}
        unseen = int(sum(
            1 for v in ser.dropna()
            if str(v) not in known and _normalize_token(v) not in known
        ))
        if unseen:
            report['unseen_categories'][col_name] = unseen

        def _lookup(v, _map=code_map):
            if pd.isna(v):
                return np.nan
            if str(v) in _map:
                return _map[str(v)]
            return _map.get(_normalize_token(v), np.nan)

        return ser.map(_lookup)

    numeric_required = {c for c in (numeric_columns or []) if c}
    for col in list(protected):
        if col not in out.columns:
            continue
        ser = out[col]
        if col not in numeric_required:
            ser, numeric_rest = _mask_target_missing_markers(ser)
            if numeric_rest:
                ser = pd.to_numeric(ser, errors='coerce')
            out[col] = ser
        if col in numeric_required:
            out[col] = coerce_numeric_outcome(ser, col)
            report['protected_encoded'].append({col: 'numeric_coerce'})
            continue
        if is_reuse and col in reuse_protected_binary:
            code_map = reuse_protected_binary[col]
            out[col] = _apply_protected_label_map(ser, code_map, col)
            report['protected_encoded'].append({col: code_map})
            continue
        if is_reuse and col in reuse_protected_multiclass:
            code_map = reuse_protected_multiclass[col]
            out[col] = _apply_protected_label_map(ser, code_map, col)
            report['protected_encoded'].append({col: code_map})
            continue
        if is_reuse and col in reuse_protected_dictionary and not pd.api.types.is_numeric_dtype(ser):
            # Dictionary binary label (yes/no, ...): replay the training map; other
            # values become missing and are counted, never re-factorized.
            code_map = reuse_protected_dictionary[col]
            out[col] = _apply_protected_label_map(ser, code_map, col)
            report['protected_encoded'].append({col: 'binary_dictionary'})
            continue
        if pd.api.types.is_numeric_dtype(ser):
            out[col] = pd.to_numeric(ser, errors='coerce')
            report['protected_encoded'].append({col: 'numeric_coerce'})
            continue
        if is_categorical_dtype(ser) or ser.nunique(dropna=True) <= 10:
            encoded, ok, mapping = encode_binary_text_series(ser)
            # A survival event may pool event words (dead/relapse = 1); a label may not.
            ok = ok and (col in composite_event or dictionary_codes_are_synonyms(mapping))
            if ok:
                out[col] = encoded
                report['protected_encoded'].append({col: mapping})
                if not is_reuse:
                    new_spec['protected_binary_dictionary'][col] = {**BINARY_VALUE_MAP, **mapping}
            elif len({_normalize_token(v) for v in ser.dropna().unique()} - {''}) == 2:
                # Alphabetical 0/1 like feature columns, but a known dictionary
                # word keeps its meaning. Levels are counted after case/space
                # normalization, as in the File Selection preview.
                encoded, ok, mapping = _encode_two_level_series(ser, orient_by_dictionary=True)
                if ok:
                    out[col] = encoded
                    report['protected_encoded'].append({col: mapping})
                    new_spec['protected_binary_factorize'][col] = mapping
                    ordered = sorted(mapping.items(), key=lambda kv: kv[1])
                    if len(ordered) == 2:
                        neg, pos = ordered[0][0], ordered[1][0]
                        print(
                            f'[PREPROCESS] Binary label {col!r}: '
                            f'{neg!r}=0 (negative), {pos!r}=1 (positive)'
                        )
                else:
                    out[col], code_map = _factorize_keep_missing(ser)
                    report['protected_encoded'].append({col: code_map})
            else:
                # Multi-class label: factorize; persist map for external reuse.
                out[col], code_map = _factorize_keep_missing(ser)
                report['protected_encoded'].append({col: code_map})
                new_spec['protected_multiclass_factorize'][col] = code_map
        else:
            out[col] = pd.to_numeric(ser, errors='coerce')

    # Columns numeric in training stay numeric here, even when this file has them
    # as text (e.g. '<5', decimal comma), instead of being re-encoded as categories.
    if is_reuse:
        for col in spec.get('numeric_features', []):
            if col in out.columns and col not in protected and is_categorical_dtype(out[col]) \
                    and not pd.api.types.is_bool_dtype(out[col]):
                out[col], failures = _coerce_numeric_text(out[col])
                if failures:
                    report['numeric_coercion_failures'][col] = failures
    else:
        new_spec['numeric_features'] = [
            c for c in out.columns if c not in protected and not is_categorical_dtype(out[c])
        ]

    # 3) Feature categoricals (not protected)
    feature_cat_cols = [
        c for c in out.columns
        if c not in protected and is_categorical_dtype(out[c])
    ]
    reuse_binary = spec.get('binary', {}) if is_reuse else {}
    reuse_one_hot = spec.get('one_hot', {}) if is_reuse else {}
    reuse_high_card = spec.get('high_cardinality_factorize', {}) if is_reuse else {}

    for col in feature_cat_cols:
        ser = out[col]

        # Replay this column's training-fit decision instead of re-deciding from
        # this dataframe's cardinality, so a column's meaning (which dummy is
        # which, which code is which category) is the same in training and
        # test/external.
        if is_reuse and (col in reuse_binary or col in reuse_one_hot or col in reuse_high_card):
            if pd.api.types.is_bool_dtype(ser):
                out[col] = ser.astype(int)
            elif col in reuse_binary:
                mapping = reuse_binary[col]
                # Accept legacy capitalized keys ('True'/'False') from older specs.
                mapping = {_normalize_token(k): int(v) for k, v in mapping.items()}
                unseen = _count_unseen_values(ser, mapping.keys(), normalize=True)
                if unseen:
                    report['unseen_categories'][col] = unseen
                out[col] = ser.map(
                    lambda v: np.nan if pd.isna(v) else mapping.get(_normalize_token(v), np.nan)
                )
            elif col in reuse_one_hot:
                encoder = reuse_one_hot[col]
                # When fit collapsed rare levels into __OTHER__, unknowns go there;
                # only report unseen values when they would become all-zero dummies.
                oh_cats = [str(c) for c in encoder.categories_[0]]
                if '__OTHER__' not in oh_cats:
                    unseen = _count_unseen_values(ser, oh_cats)
                    if unseen:
                        report['unseen_categories'][col] = unseen
                try:
                    out = _apply_fitted_one_hot_column(out, col, encoder)
                except Exception as exc:
                    report['failed_columns'].append({col: str(exc)})
            else:
                code_map = reuse_high_card[col]
                unseen = _count_unseen_values(ser, code_map.keys())
                if unseen:
                    report['unseen_categories'][col] = unseen
                out[col] = ser.astype(str).map(code_map).astype(float)
            continue

        n_unique = ser.nunique(dropna=True)
        if n_unique <= 0:
            out = out.drop(columns=[col])
            continue

        if n_unique == 2 or (n_unique <= 5 and ser.dtype == object):
            encoded, ok, mapping = encode_binary_text_series(ser)
            if not ok and n_unique == 2:
                encoded, ok, mapping = _encode_two_level_series(ser)
            if ok and n_unique == 2:
                out[col] = encoded
                report['binary_encoded'].append({col: mapping})
                new_spec['binary'][col] = mapping
                continue

        if n_unique <= max_onehot_categories:
            try:
                out, encoder = _one_hot_column(out, col, max_onehot_categories)
                report['one_hot_encoded'].append(col)
                new_spec['one_hot'][col] = encoder
                if not is_reuse:
                    report['categorical_missing_groups'][col] = _one_hot_missing_group(
                        out, col, encoder,
                    )
            except Exception as exc:
                report['failed_columns'].append({col: str(exc)})
        else:
            # High cardinality non-ID: factorize to keep pipeline running
            codes, uniques = pd.factorize(ser.astype(str))
            out[col] = codes.astype(float)
            report['skipped_high_cardinality'].append({
                col: f'factorized {n_unique} levels (>{max_onehot_categories})',
            })
            new_spec['high_cardinality_factorize'][col] = {
                str(u): int(i) for i, u in enumerate(uniques)
            }
            if not is_reuse:
                report['categorical_missing_groups'][col] = _factorized_missing_group(
                    col, new_spec['high_cardinality_factorize'][col],
                )

    # 4) Coerce remaining object columns (mixed types): try numeric, else factorize
    reuse_mixed_numeric = set(spec.get('mixed_numeric_coerce', [])) if is_reuse else set()
    reuse_mixed_factorize = spec.get('mixed_factorize', {}) if is_reuse else {}
    for col in list(out.columns):
        if col in protected:
            continue
        ser = out[col]
        if not isinstance(ser, pd.Series):
            continue
        if not is_categorical_dtype(ser):
            continue

        if is_reuse and (col in reuse_mixed_numeric or col in reuse_mixed_factorize):
            if col in reuse_mixed_numeric:
                out[col], failures = _coerce_numeric_text(ser)
                if failures:
                    report['numeric_coercion_failures'][col] = failures
            else:
                code_map = reuse_mixed_factorize[col]
                unseen = _count_unseen_values(ser, code_map.keys())
                if unseen:
                    report['unseen_categories'][col] = unseen
                out[col] = ser.astype(str).map(code_map).astype(float)
            continue

        numeric = pd.to_numeric(ser, errors='coerce')
        if numeric.notna().sum() >= MOSTLY_NUMERIC_COERCE_THRESHOLD * len(out):
            n_lost = int((ser.notna() & numeric.isna()).sum())
            if n_lost:
                logger.info(
                    "Numeric coerce on {!r} dropped {} non-numeric value(s) "
                    "(e.g. censored labs or graded codes → NaN)",
                    col,
                    n_lost,
                )
            out[col] = numeric
            new_spec['mixed_numeric_coerce'].append(col)
        else:
            codes, uniques = pd.factorize(ser.astype(str))
            out[col] = codes.astype(float)
            report.setdefault('factorized_mixed', []).append(col)
            new_spec['mixed_factorize'][col] = {str(u): int(i) for i, u in enumerate(uniques)}
            report['categorical_missing_groups'][col] = _factorized_missing_group(
                col, new_spec['mixed_factorize'][col],
            )

    # 5) Final pass: all columns should be numeric for downstream sklearn steps
    for col in list(out.columns):
        if col in protected:
            continue
        ser = out[col]
        if not isinstance(ser, pd.Series):
            continue
        if not pd.api.types.is_numeric_dtype(ser):
            out[col] = pd.to_numeric(ser, errors='coerce')

    if not is_reuse:
        report['encoding_spec'] = new_spec

    return out, report


def encoding_map_from_report(
    report: Dict[str, Any],
    column: str,
) -> Optional[Dict[str, int]]:
    """Return {original_label: encoded_code} for a protected target column."""
    for entry in report.get('protected_encoded', []):
        if isinstance(entry, dict) and column in entry:
            mapping = entry[column]
            if isinstance(mapping, dict) and mapping and mapping != 'numeric_coerce':
                try:
                    return {str(k): int(v) for k, v in mapping.items()}
                except (TypeError, ValueError):
                    return None
    return None


def labels_by_code_from_encoding(encoding: Dict[str, int]) -> List[str]:
    """Ordered human-readable labels where index matches encoded integer code."""
    if not encoding:
        return []
    max_code = max(int(v) for v in encoding.values())
    labels = [f'Class {i}' for i in range(max_code + 1)]
    for original, code in encoding.items():
        idx = int(code)
        if 0 <= idx <= max_code:
            labels[idx] = str(original)
    return labels


def detect_identifier_columns(df: pd.DataFrame, exclude: Optional[Sequence[str]] = None) -> List[str]:
    """Return column names recommended for removal before ML."""
    exclude_set = set(exclude or [])
    n_rows = len(df)
    found = []
    for col in df.columns:
        if col in exclude_set:
            continue
        if is_likely_identifier_column(col, df[col], n_rows):
            found.append(col)
    if found:
        logger.info(
            'Identifier columns flagged for exclusion from predictors: {}',
            found,
        )
    return found
