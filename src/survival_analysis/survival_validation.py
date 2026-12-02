# -*- coding: utf-8 -*-
"""
Validate survival datasets and build duration/event arrays for any user-provided table.

No GUI or search engine dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import os
import warnings
import re
import sys

import numpy as np
import pandas as pd

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

try:
    from shared.data.categorical_preprocessing import (
        _mask_target_missing_markers,
        encode_binary_text_series,
    )
except ImportError:
    _mask_target_missing_markers = None  # type: ignore
    encode_binary_text_series = None  # type: ignore

try:
    from .survival_config import (
        CENSOR_NAME_HINTS,
        DEFAULT_EVENT_POSITIVE,
        EVENT_POSITIVE_NAME_HINTS,
        TIME_NAME_HINTS,
    )
except ImportError:
    from survival_config import (
        CENSOR_NAME_HINTS,
        DEFAULT_EVENT_POSITIVE,
        EVENT_POSITIVE_NAME_HINTS,
        TIME_NAME_HINTS,
    )


@dataclass(frozen=True)
class SurvivalColumnRoles:
    """User-selected column roles (stored in mode state / collect_configuration later)."""
    duration_column: str
    event_column: str
    event_positive: int = DEFAULT_EVENT_POSITIVE
    # Recorded follow-up unit: 'days' / 'weeks' / 'months' / 'years', or None/'auto' to
    # fall back to normalize_duration_to_days's magnitude heuristic (which
    # can misfire for genuinely short, month-scale follow-up).
    duration_unit: Optional[str] = None


def _column_name_has_any_hint(column_name: str, hints: Sequence[str]) -> bool:
    """
    True if *column_name* matches any hint.

    Short hints (<= 2 chars, e.g. ``os``) require a token match after splitting on
    non-alphanumerics so ``os`` does not match ``hospital`` / ``cost``.
    Longer hints may match as a substring or as a whole token.
    """
    import re

    low = (column_name or '').strip().lower()
    if not low:
        return False
    tokens = {t for t in re.split(r'[^a-z0-9]+', low) if t}
    for raw in hints:
        h = str(raw or '').strip().lower()
        if not h:
            continue
        if len(h) <= 2:
            if h in tokens:
                return True
            continue
        if h in low or h in tokens:
            return True
    return False


_NEGATED_CENSOR_NAME = re.compile(r'(?:^|[^a-z])(?:un|non|not)[\s_-]?censor')


# Yes/no-type codes are encoded 1/0 like numeric codes, and their meaning depends on
# the column name ("censored = yes" means censored), so the name rule applies.
_YES_NO_CODES = frozenset({
    'yes', 'no', 'y', 'n', 'true', 'false', 't', 'f',
    'positive', 'negative', 'pos', 'neg', '+', '-', '(+)', '(-)', 'present', 'absent',
    '0', '1', '0.0', '1.0',
})


def _event_values_are_words(values) -> bool:
    """True when the raw event values include outcome words (dead/alive, event/censored,
    ...): encoding maps those by meaning, so the column name must not invert them.
    Yes/no-type codes are not outcome words: like 0/1, they follow the column name."""
    if values is None:
        return False
    s = pd.Series(values).dropna()
    if s.empty or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    from shared.data.missing_values import _MISSING_STRINGS

    tokens = s.astype(str).str.strip().str.lower()
    # Stray missing markers ('?', '-', 'missing', ...) are not outcome words.
    tokens = tokens[~tokens.isin(_MISSING_STRINGS)]
    return bool((~tokens.isin(_YES_NO_CODES)).any())


def infer_event_positive_for_column(column_name: str, values=None) -> int:
    """
    Map a user-selected event/censor column to the pipeline convention (1 = event observed).

    ``censor``-like names usually mean 1 = censored, so event_positive=0; negated
    names (``uncensored``, ``non_censored``, ``not_censored``) and ``event`` /
    ``status`` / ``death`` mean 1 = event. Outcome-word values (dead/alive,
    event/censored) are mapped by meaning regardless of the name; yes/no and
    true/false follow the name like 1/0.
    """
    if not column_name or not str(column_name).strip():
        return DEFAULT_EVENT_POSITIVE
    if _event_values_are_words(values):
        return DEFAULT_EVENT_POSITIVE
    if _NEGATED_CENSOR_NAME.search(str(column_name).strip().lower()):
        return 1
    if (
        _column_name_has_any_hint(column_name, CENSOR_NAME_HINTS)
        and not _column_name_has_any_hint(column_name, EVENT_POSITIVE_NAME_HINTS)
    ):
        return 0
    if _column_name_has_any_hint(column_name, EVENT_POSITIVE_NAME_HINTS):
        return 1
    # No known hint: trust user's selected column and default coding.
    return DEFAULT_EVENT_POSITIVE


def event_column_coding_description(column_name: str, event_positive: int) -> str:
    """Short label for GUI / logs explaining how the event column is interpreted."""
    if not column_name:
        return 'event: 1 = observed event, 0 = censored'
    if event_positive == 0:
        return (
            f'"{column_name}": 0 = event observed, 1 = censored '
            '(censor-indicator column)'
        )
    return f'"{column_name}": 1 = event observed, 0 = censored'


def _hint_match_score(column_name: str, hints: Sequence[str], *, base: int = 0) -> int:
    """Higher score = stronger name match against *hints* (0 = no match)."""
    import re

    low = (column_name or '').strip().lower()
    if not low:
        return 0
    tokens = {t for t in re.split(r'[^a-z0-9]+', low) if t}
    best = 0
    for raw in hints:
        h = str(raw or '').strip().lower()
        if not h:
            continue
        if len(h) <= 2:
            if h in tokens:
                best = max(best, base + 10 + len(h))
            continue
        if h == low:
            best = max(best, base + 50 + len(h))
        elif h in tokens or h in low:
            best = max(best, base + 20 + len(h))
    return best


def suggest_time_column(df: pd.DataFrame, exclude: Optional[Sequence[str]] = None) -> Optional[str]:
    """Suggest a duration column (Survival File Selection): a numeric column whose name
    looks like a follow-up time, with no negative values and not all zero (zeros are
    valid durations). None when no column name matches, so an unrelated numeric
    column (e.g. age) is never auto-selected."""
    exclude = set(exclude or [])
    scored = []
    for col in df.columns:
        if col in exclude:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        if len(s) < max(3, int(0.5 * len(df))):
            continue
        if (s < 0).any() or (s == 0).all():
            continue
        if s.nunique() <= 2:
            # 0/1 status columns (e.g. survival_status) are never follow-up times.
            continue
        score = _hint_match_score(col, TIME_NAME_HINTS)
        if score > 0:
            scored.append((score, col))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[0][1]


_NULL_TOKENS = {
    '', 'nan', 'NaN', 'NAN', '<NA>', 'None', 'none', 'NULL', 'null', '#N/A', 'NA',
}


def _normalize_event_input(event_raw: pd.Series) -> pd.Series:
    """Normalize event column to numeric-coercible values (NaN allowed)."""
    if pd.api.types.is_bool_dtype(event_raw):
        return event_raw.astype(float)

    s = event_raw.copy()
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)

    if not pd.api.types.is_numeric_dtype(s):
        try:
            s = s.astype(str).str.strip()
            s = s.replace({tok: np.nan for tok in _NULL_TOKENS})
            # String forms of floats/ints from Excel exports
            s = s.replace({'0.0': '0', '1.0': '1', '0.00': '0', '1.00': '1'})
        except Exception:
            s = s.map(
                lambda v: (
                    np.nan
                    if v is None or (isinstance(v, float) and np.isnan(v))
                    else str(v).strip()
                )
            )
            s = s.replace({tok: np.nan for tok in _NULL_TOKENS})

    return pd.to_numeric(s, errors='coerce')


def _coerce_binary_event_series(event_raw: pd.Series) -> Tuple[pd.Series, bool]:
    """
    Coerce event/censor column toward 0/1.

    Returns (numeric series, ok). ``ok`` is True when every *non-missing* value is
    0 or 1 (missing rows are allowed and handled later by row dropping).
    """
    if event_raw is None or len(event_raw) == 0:
        return pd.Series(dtype=float), False

    numeric = _normalize_event_input(event_raw)

    if numeric.notna().empty:
        return numeric, False

    if numeric.isna().any() and encode_binary_text_series is not None:
        # '?' / 'unknown' are missing events, as at encoding.
        masked, _ = _mask_target_missing_markers(event_raw, log=False)
        encoded, enc_ok, _ = encode_binary_text_series(masked)
        if enc_ok:
            return encoded.astype(float), True

    non_null = numeric.dropna()
    if non_null.empty:
        return numeric, False

    # Only values that are 0 or 1 (up to float noise): a 0.71 score is not an event code.
    values = non_null.to_numpy(dtype=float)
    if not np.all(np.isclose(values, 0.0) | np.isclose(values, 1.0)):
        return numeric, False

    out = numeric.copy()
    valid_idx = out.notna()
    out.loc[valid_idx] = out.loc[valid_idx].round()
    return out, True


# Lifelines / survival models require strictly positive follow-up times.
# Observed zeros (same-day events) are mapped to this small positive duration.
ZERO_DURATION_REPLACEMENT = 0.1


def replace_zero_durations(duration: pd.Series) -> Tuple[pd.Series, int]:
    """Replace duration values of exactly 0 with ``ZERO_DURATION_REPLACEMENT``."""
    d = pd.to_numeric(duration, errors='coerce').astype(float).copy()
    zero_mask = d.notna() & (d == 0)
    n_zero = int(zero_mask.sum())
    if n_zero:
        d.loc[zero_mask] = float(ZERO_DURATION_REPLACEMENT)
    return d, n_zero


def _survival_row_mask(
    df: pd.DataFrame,
    duration_column: str,
    event_column: str,
) -> Tuple[pd.Series, pd.Series, pd.Series, int]:
    """
    Duration, event (float, NaN where invalid), and boolean mask of usable rows.

    Duration values of 0 are replaced with ``ZERO_DURATION_REPLACEMENT`` so they
    remain usable for survival models that require strictly positive time.
    """
    duration, _n_zero = replace_zero_durations(df[duration_column])
    event, ok = _coerce_binary_event_series(df[event_column])
    if not ok:
        raise ValueError('event_not_binary')
    mask = duration.notna() & (duration > 0) & event.notna()
    n_drop = int((~mask).sum())
    return duration, event, mask, n_drop


def suggest_event_column(df: pd.DataFrame, exclude: Optional[Sequence[str]] = None) -> Optional[str]:
    """Suggest a binary event/censor column (Survival File Selection auto-detect): only
    columns whose values are 0/1 (or known yes/no-style words) and whose name looks like
    an event or censor indicator. None otherwise, so a 0/1 predictor (e.g. sex) is never
    auto-selected."""
    exclude = set(exclude or [])
    candidates: List[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            candidates.append(col)
            continue
        coerced, ok = _coerce_binary_event_series(s)
        if ok and set(coerced.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
            candidates.append(col)

    scored: List[Tuple[int, str]] = []
    for col in candidates:
        score = max(
            _hint_match_score(col, EVENT_POSITIVE_NAME_HINTS, base=100),
            _hint_match_score(col, CENSOR_NAME_HINTS, base=50),
        )
        if score > 0:
            scored.append((score, col))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[0][1]


def validate_survival_dataframe(
    df: pd.DataFrame,
    duration_column: str,
    event_column: str,
    *,
    event_positive: int = DEFAULT_EVENT_POSITIVE,
    min_rows: int = 10,
    min_events: int = 1,
) -> Tuple[bool, str]:
    """
    Validate that the dataframe supports survival modeling.

    Returns (ok, message). Message is empty when ok is True.
    """
    if df is None or df.empty:
        return False, 'Dataset is empty.'

    if len(df) < min_rows:
        return False, f'Need at least {min_rows} rows for survival analysis (found {len(df)}).'

    if not duration_column or duration_column not in df.columns:
        return False, f'Duration column "{duration_column}" is missing from the data.'

    if not event_column or event_column not in df.columns:
        return False, f'Event column "{event_column}" is missing from the data.'

    if duration_column == event_column:
        return False, 'Duration and event columns must be different.'

    duration_raw = pd.to_numeric(df[duration_column], errors='coerce')
    if duration_raw.isna().all():
        return False, f'Duration column "{duration_column}" is not numeric.'
    try:
        from shared.data.categorical_preprocessing import coerce_numeric_outcome
        coerce_numeric_outcome(df[duration_column], duration_column)
    except ValueError as exc:
        return False, str(exc)

    if (duration_raw.dropna() < 0).any():
        return False, (
            f'Duration column "{duration_column}" must not contain negative values.'
        )

    n_zero = int((duration_raw.dropna() == 0).sum())

    try:
        duration, event, mask, n_drop = _survival_row_mask(df, duration_column, event_column)
    except ValueError:
        event_raw = df[event_column]
        uniq_raw = sorted({str(v) for v in event_raw.dropna().unique()})[:15]
        return False, (
            f'Event column "{event_column}" has values that are not 0/1. '
            f'Use 0/1 (or 0.0/1.0), or text like live/dead. Unique values seen: {uniq_raw}'
        )

    n_complete = int(mask.sum())
    if n_complete < min_rows:
        return False, (
            f'Only {n_complete} rows have valid time and event after removing missing values '
            f'({n_drop} row(s) dropped). Need at least {min_rows}.'
        )

    event_complete = event.loc[mask].round().astype(int)
    unique_events = set(event_complete.unique())
    allowed = {0, 1, float(event_positive)}
    if event_positive not in (0, 1):
        allowed.add(float(event_positive))
    if not unique_events.issubset(allowed) and not unique_events.issubset({0, 1}):
        return False, (
            f'Event column "{event_column}" must be binary (0 = censored, 1 = event). '
            f'Found values: {sorted(unique_events)}'
        )

    n_events = int((event_complete == event_positive).sum())
    if n_events < min_events:
        return False, (
            f'Need at least {min_events} observed event(s) (column "{event_column}" == {event_positive}). '
            f'Found {n_events} among complete rows.'
        )

    if int((event_complete != event_positive).sum()) < 1:
        return False, 'All subjects are events (no censored observations). Check the event column coding.'

    notes: List[str] = []
    if n_zero > 0:
        notes.append(
            f'{n_zero} duration value(s) of 0 will be replaced with '
            f'{ZERO_DURATION_REPLACEMENT}'
        )
    if n_drop > 0:
        notes.append(
            f'{n_drop} row(s) with missing/invalid time or "{event_column}" will be '
            f'excluded from survival analysis ({n_complete} rows kept)'
        )
    if notes:
        return True, 'Note: ' + '; '.join(notes) + '.'

    return True, ''


def build_survival_frame(
    df: pd.DataFrame,
    roles: SurvivalColumnRoles,
    feature_columns: Optional[Sequence[str]] = None,
    *,
    validate: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Extract feature matrix X, duration, and event indicator for modeling.

    Parameters
    ----------
    df : dataframe after cleaning / identification
    feature_columns : if None, all columns except duration/event
    validate : run ``validate_survival_dataframe`` first (default True). Set
        False when the caller already validated the frame (e.g. GUI pre-checked
        ``final_file.csv``).

    Returns
    -------
    X, duration, event, feature_names
    """
    if validate:
        ok, msg = validate_survival_dataframe(
            df, roles.duration_column, roles.event_column, event_positive=roles.event_positive
        )
        if not ok:
            raise ValueError(msg)
        if msg:
            print(f'[SURVIVAL] {msg}')

    n_zero_raw = int(
        (pd.to_numeric(df[roles.duration_column], errors='coerce').dropna() == 0).sum()
    )
    try:
        duration, event, mask, n_drop = _survival_row_mask(
            df, roles.duration_column, roles.event_column,
        )
    except ValueError:
        raise ValueError(
            f'Could not encode event column "{roles.event_column}". '
            'Use 0/1 (or 0.0/1.0), or values like live/dead, yes/no.'
        )

    if n_zero_raw > 0:
        print(
            f'[SURVIVAL] Replaced {n_zero_raw} duration value(s) of 0 with '
            f'{ZERO_DURATION_REPLACEMENT} in "{roles.duration_column}".'
        )
    if n_drop > 0:
        print(
            f'[SURVIVAL] Dropping {n_drop} row(s) with missing/invalid '
            f'"{roles.duration_column}" or "{roles.event_column}".'
        )

    df = df.loc[mask].copy()
    duration = duration.loc[mask].astype(float)
    event = event.loc[mask].round().astype(int)
    if roles.event_positive != 1:
        event = (event == roles.event_positive).astype(int)

    coding = event_column_coding_description(roles.event_column, roles.event_positive)
    print(f'[SURVIVAL] Event coding: {coding}')

    exclude = {roles.duration_column, roles.event_column}
    if feature_columns is None:
        feature_columns = [c for c in df.columns if c not in exclude]

    feature_columns = [c for c in feature_columns if c not in exclude]
    if not feature_columns:
        raise ValueError('No feature columns available after excluding duration and event.')

    user_unit = getattr(roles, 'duration_unit', None)
    resolved_unit = user_unit
    if resolved_unit in (None, 'auto'):
        resolved_unit = infer_duration_unit(duration, column_name=roles.duration_column) or DURATION_UNIT_DAYS
    duration, converted = normalize_duration_to_days(duration, unit=resolved_unit)
    if converted:
        source = 'user-selected' if user_unit not in (None, 'auto') else 'auto-detected'
        factor = _DAYS_PER_UNIT.get(resolved_unit, _DAYS_PER_YEAR)
        print(
            f'[SURVIVAL] Duration treated as {resolved_unit} ({source}); converted to days '
            f'(x {factor:g}) for modeling and for 1y-5y IPCW metrics.',
        )

    X = df[list(feature_columns)].copy()
    return X, duration, event, list(feature_columns)


DURATION_UNIT_DAYS = 'days'
DURATION_UNIT_WEEKS = 'weeks'
DURATION_UNIT_MONTHS = 'months'
DURATION_UNIT_YEARS = 'years'

_DAYS_PER_YEAR = 365.25
_DAYS_PER_MONTH = 365.25 / 12.0
_DAYS_PER_UNIT = {
    DURATION_UNIT_WEEKS: 7.0,
    DURATION_UNIT_MONTHS: _DAYS_PER_MONTH,
    DURATION_UNIT_YEARS: _DAYS_PER_YEAR,
}

_DURATION_UNIT_NAME_HINTS: Dict[str, Tuple[str, ...]] = {
    DURATION_UNIT_DAYS: ('day', 'days'),
    DURATION_UNIT_WEEKS: ('week', 'weeks', 'wk', 'wks'),
    DURATION_UNIT_MONTHS: ('month', 'months', 'mo', 'mos'),
    DURATION_UNIT_YEARS: ('year', 'years', 'yr', 'yrs'),
}


def duration_unit_from_column_name(column_name: Optional[str]) -> Optional[str]:
    """
    Token match on the duration column's own name (e.g. 'fu_months',
    'os_years'): whole tokens only, split on non-alphanumerics, so 'day'
    does not match inside 'today'.
    """
    import re

    low = (column_name or '').strip().lower()
    if not low:
        return None
    tokens = {t for t in re.split(r'[^a-z0-9]+', low) if t}
    for unit, hints in _DURATION_UNIT_NAME_HINTS.items():
        if tokens & set(hints):
            return unit
    return None


def infer_duration_unit(
    duration: pd.Series,
    column_name: Optional[str] = None,
) -> Optional[str]:
    """
    Guess the recorded follow-up unit from the column name (e.g. 'fu_months',
    'os_years'), else from magnitude: 'years' when year-scaled (max <= 50,
    median <= 25), else ``None`` (assumed days).

    The magnitude guess misreads short month-scale follow-up (e.g. max 24,
    median 12) as years, so prefer an explicit
    ``SurvivalColumnRoles.duration_unit`` when the unit is known. This only offers
    a guess for user confirmation and the fallback when the selector is on Auto.
    """
    name_unit = duration_unit_from_column_name(column_name)
    if name_unit is not None:
        return name_unit
    d = pd.to_numeric(duration, errors='coerce').astype(float)
    finite = d[np.isfinite(d) & (d > 0)]
    if finite.empty:
        return None
    mx = float(finite.max())
    med = float(finite.median())
    if mx <= 50.0 and med <= 25.0:
        return DURATION_UNIT_YEARS
    return None


def resolve_roles_duration_unit(
    roles: 'SurvivalColumnRoles',
    training_duration: pd.Series,
) -> 'SurvivalColumnRoles':
    """
    Fix an 'auto'/None duration_unit once from the training set, so external
    data reuses this same unit instead of guessing independently from its
    own magnitude (which could disagree with the training-set guess).

    Returns roles unchanged if a unit was already set explicitly.
    """
    if roles.duration_unit not in (None, 'auto'):
        return roles
    resolved = infer_duration_unit(training_duration, column_name=roles.duration_column) or DURATION_UNIT_DAYS
    return replace(roles, duration_unit=resolved)


def normalize_duration_to_days(
    duration: pd.Series,
    unit: Optional[str] = None,
    column_name: Optional[str] = None,
) -> Tuple[pd.Series, bool]:
    """
    Convert recorded follow-up duration to days.

    unit : 'days' / 'weeks' / 'months' / 'years' from the user's selection.
        ``None`` or 'auto' falls back to ``infer_duration_unit`` (name match, then
        magnitude); pass the real unit whenever known.
    column_name : forwarded to ``infer_duration_unit`` for its name check.
    """
    d = pd.to_numeric(duration, errors='coerce').astype(float)
    if unit in (None, 'auto'):
        unit = infer_duration_unit(d, column_name=column_name) or DURATION_UNIT_DAYS
    factor = _DAYS_PER_UNIT.get(unit)
    if factor is None:
        return d, False
    return d * factor, True


def resolve_event_positive(
    event_column: str,
    *,
    override: Optional[int] = None,
    values=None,
) -> int:
    """Resolve which raw column value counts as an observed event (0 or 1)."""
    if override in (0, 1):
        return int(override)
    if not event_column:
        return DEFAULT_EVENT_POSITIVE
    return infer_event_positive_for_column(event_column, values)


def _stratify_labels(
    event_observed: np.ndarray,
    *,
    min_per_class: int = 2,
) -> Optional[np.ndarray]:
    """Return stratification labels when each class has enough samples."""
    labels = np.asarray(event_observed, dtype=int).ravel()
    if labels.size == 0:
        return None
    unique = np.unique(labels)
    if unique.size < 2:
        return None
    counts = np.bincount(labels, minlength=int(unique.max()) + 1)
    present = counts[unique]
    if present.min() < min_per_class:
        return None
    return labels


def can_stratify_on_events(
    event_observed: Union[pd.Series, np.ndarray],
    *,
    n_splits: int = 2,
) -> bool:
    """True when binary event labels support sklearn stratified splitting."""
    return _stratify_labels(
        np.asarray(event_observed, dtype=int),
        min_per_class=max(2, int(n_splits)),
    ) is not None


class EventStratifiedCV:
    """
    Cross-validator that stratifies on binary event indicators.

    GridSearchCV passes structured survival ``y`` into ``cv.split``; this wrapper
    ignores that target and uses precomputed event/censor labels instead.
    """

    def __init__(self, event_labels: Union[pd.Series, np.ndarray], base_cv) -> None:
        self.event_labels = np.asarray(event_labels, dtype=int).ravel()
        self.base_cv = base_cv

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.base_cv.get_n_splits(X, y, groups)

    def split(self, X, y=None, groups=None):
        n = len(self.event_labels)
        if X is not None and len(X) != n:
            n = min(n, len(X))
        dummy_x = np.zeros((n, 1))
        labels = self.event_labels[:n]
        # Fewer events than folds is allowed: StratifiedKFold still spreads them.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore', message='The least populated class', category=UserWarning,
            )
            splits = list(self.base_cv.split(dummy_x, labels, groups))
        yield from splits


def stratified_train_test_indices(
    n_samples: int,
    event_observed: Union[pd.Series, np.ndarray],
    test_frac: float,
    *,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Event-stratified train/test indices.

    Returns (train_idx, test_idx, used_stratify). Falls back to shuffled split
    when stratification is not possible (single class or too few samples).
    """
    idx = np.arange(n_samples)
    if test_frac <= 0.0:
        return idx.copy(), np.array([], dtype=idx.dtype), False
    if test_frac >= 1.0:
        return np.array([], dtype=idx.dtype), idx.copy(), False
    labels = _stratify_labels(np.asarray(event_observed, dtype=int))
    if labels is None:
        rng = np.random.RandomState(random_state)
        shuffled = idx.copy()
        rng.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * test_frac))
        n_test = min(n_test, len(shuffled) - 1)
        return shuffled[n_test:], shuffled[:n_test], False

    from sklearn.model_selection import train_test_split

    try:
        train_idx, test_idx = train_test_split(
            idx,
            test_size=test_frac,
            random_state=random_state,
            stratify=labels,
        )
        return np.asarray(train_idx), np.asarray(test_idx), True
    except ValueError:
        rng = np.random.RandomState(random_state)
        shuffled = idx.copy()
        rng.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * test_frac))
        n_test = min(n_test, len(shuffled) - 1)
        return shuffled[n_test:], shuffled[:n_test], False


def train_test_frac_from_pcts(train_pct: float, test_pct: float) -> float:
    """Normalize train/test percentages to a test fraction (same rules as search)."""
    train_pct = float(min(max(float(train_pct), 0.0), 100.0))
    test_pct = float(min(max(float(test_pct), 0.0), 100.0))
    total_pct = train_pct + test_pct
    if total_pct <= 0:
        raise ValueError(
            'Invalid Data Splitting configuration: train/test percentages cannot both be zero.'
        )
    return test_pct / total_pct


def _train_indices_for_eval_horizons(
    d: np.ndarray,
    e: np.ndarray,
    train_pct: float,
    test_pct: float,
    random_state: int,
) -> np.ndarray:
    if d.size < 2:
        return np.arange(d.size)
    try:
        test_pct_value = float(test_pct)
    except (TypeError, ValueError):
        test_pct_value = 20.0
    if test_pct_value <= 0.0:
        return np.arange(d.size)
    test_frac = train_test_frac_from_pcts(train_pct, test_pct)
    train_idx, _test_idx, _used = stratified_train_test_indices(
        d.size,
        e,
        test_frac,
        random_state=random_state,
    )
    return np.asarray(train_idx)


def train_duration_for_eval_horizons(
    duration: Union[pd.Series, np.ndarray],
    event: Union[pd.Series, np.ndarray],
    train_pct: float = 80,
    test_pct: float = 20,
    *,
    random_state: int = 42,
) -> np.ndarray:
    """
    Duration values for the train partition used by search horizon clipping.

    Matches ``SearchMethodSurvival.split_data`` (event-stratified, SURVIVAL_RANDOM_STATE).
    """
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    if d.size != e.size:
        raise ValueError('duration and event must have the same length.')
    idx = _train_indices_for_eval_horizons(d, e, train_pct, test_pct, random_state)
    return d[idx]


def train_event_for_eval_horizons(
    duration: Union[pd.Series, np.ndarray],
    event: Union[pd.Series, np.ndarray],
    train_pct: float = 80,
    test_pct: float = 20,
    *,
    random_state: int = 42,
) -> np.ndarray:
    """Event indicator for the same train partition as ``train_duration_for_eval_horizons``."""
    d = np.asarray(duration, dtype=float).ravel()
    e = np.asarray(event, dtype=int).ravel()
    if d.size != e.size:
        raise ValueError('duration and event must have the same length.')
    idx = _train_indices_for_eval_horizons(d, e, train_pct, test_pct, random_state)
    return e[idx]


def survival_split_event_summary(
    event_train: Union[pd.Series, np.ndarray],
    event_test: Optional[Union[pd.Series, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Counts and censoring rates for normalized event indicators (1 = observed)."""
    e_tr = np.asarray(event_train, dtype=int).ravel()
    if event_test is None:
        e_te = np.array([], dtype=int)
    else:
        e_te = np.asarray(event_test, dtype=int).ravel()
    n_train = int(e_tr.size)
    n_test = int(e_te.size)
    events_train = int(e_tr.sum())
    events_test = int(e_te.sum())
    return {
        'n_train': n_train,
        'n_test': n_test,
        'events_train': events_train,
        'events_test': events_test,
        'censoring_pct_train': round(100.0 * (1.0 - events_train / max(n_train, 1)), 1),
        'censoring_pct_test': round(100.0 * (1.0 - events_test / max(n_test, 1)), 1),
    }


def split_event_summary_result_columns(
    summary: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train/test column dicts for ``Final_Results.csv``."""
    train_cols = {
        'N subjects | Train': summary['n_train'],
        'Observed events | Train': summary['events_train'],
        'Censoring % | Train': summary['censoring_pct_train'],
    }
    test_cols: Dict[str, Any] = {}
    if int(summary.get('n_test') or 0) > 0:
        test_cols = {
            'N subjects | Test': summary['n_test'],
            'Observed events | Test': summary['events_test'],
            'Censoring % | Test': summary['censoring_pct_test'],
        }
    return train_cols, test_cols


def log_survival_split_warnings(
    summary: Dict[str, Any],
    *,
    min_events: int,
    context: str = 'train/test split',
) -> List[str]:
    """Print and return warnings when a partition has very few observed events."""
    notes: List[str] = []
    for split_name, n_events, n_subjects in (
        ('train', summary['events_train'], summary['n_train']),
        ('test', summary['events_test'], summary['n_test']),
    ):
        if n_subjects < 1:
            continue
        if n_events < min_events:
            msg = (
                f'{context} {split_name} set has only {n_events} '
                f'observed event(s) among {n_subjects} subject(s) '
                f'(recommended >= {min_events}). Concordance / CV selection may be unstable.'
            )
            notes.append(msg)
            print(f'[SURVIVAL] WARNING: {msg}')
    return notes


def collect_cv_fold_event_warnings(
    cv,
    event_observed: Union[pd.Series, np.ndarray],
    *,
    min_events: int,
) -> List[str]:
    """Return notes when any CV fold train/test partition has very few events."""
    labels = np.asarray(event_observed, dtype=int).ravel()
    notes: List[str] = []
    if labels.size == 0:
        return notes
    try:
        dummy_x = np.zeros((labels.size, 1))
        for fold_i, (train_ix, test_ix) in enumerate(cv.split(dummy_x)):
            for part_name, part_ix in (('train', train_ix), ('test', test_ix)):
                n_events = int(labels[part_ix].sum())
                if n_events < min_events:
                    notes.append(
                        f'CV fold {fold_i + 1} {part_name} set has only '
                        f'{n_events} observed event(s) (recommended >= {min_events}).'
                    )
    except Exception:
        return notes
    return notes


def log_cv_fold_event_warnings(
    cv,
    event_observed: Union[pd.Series, np.ndarray],
    *,
    min_events: int,
) -> List[str]:
    """Warn when any CV fold train or test partition has very few events."""
    notes = collect_cv_fold_event_warnings(
        cv, event_observed, min_events=min_events,
    )
    for msg in notes:
        print(f'[SURVIVAL] WARNING: {msg}')
    return notes
