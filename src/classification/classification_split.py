# -*- coding: utf-8 -*-
"""Train/Test split vs optional train-on-all-data for Classification, Regression, and Survival.

Default remains an internal Train/Test split of the uploaded file (80/20).
``train_on_all_data`` is an extra opt-in: fit on 100% of that file and use a
labeled External file as the only hold-out. External metrics stay in
``* External`` columns; they are never copied into ``* Test``.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_TRAIN_PCT = 80.0
DEFAULT_TEST_PCT = 20.0
NORMAL_TRAIN_MIN_PCT = 1.0
NORMAL_TRAIN_MAX_PCT = 99.0

TRAIN_ON_ALL_DATA_CHECKBOX_LABEL = (
    'Train on all data (evaluate on External only)'
)
TRAIN_ON_ALL_DATA_HINT = (
    '<b>Note</b>:The default is a Train/Test split of the uploaded '
    'file (80/20). \n When this is checked, the model is trained on 100% of that '
    'file (cross-validation still uses folds inside Train) and External is the '
    'only unseen set. \n A labeled External file is required. Uncheck to return to '
    'a normal Train/Test split.'
)
MISSING_EXTERNAL_FOR_TRAIN_ON_ALL_MESSAGE = (
    'Train on all data is selected. Upload a labeled External Test Data file '
    'on File Selection before starting the search. External is the hold-out '
    'in this mode; there is no internal Test split.'
)
MISSING_EXTERNAL_LABELS_FOR_TRAIN_ON_ALL_MESSAGE = (
    'Train on all data requires External labels. The External file must include '
    'the same target column as the main dataset so pipelines can be scored.'
)
MISSING_EXTERNAL_SURVIVAL_OUTCOMES_FOR_TRAIN_ON_ALL_MESSAGE = (
    'Train on all data requires External duration and event columns. The External '
    'file must include the same duration and event columns as the main dataset '
    'so pipelines can be scored. There is no internal Test split in this mode.'
)


def train_on_all_data_enabled(flag: Any) -> bool:
    """True only when the extra option is explicitly on."""
    return bool(flag)


def has_internal_test_split(train_on_all_data: Any) -> bool:
    """Default path: an internal Test split exists unless the extra option is on."""
    return not train_on_all_data_enabled(train_on_all_data)


def resolve_split_percentages(
    train_on_all_data: Any,
    train_pct: Any,
    test_pct: Any = None,
) -> Tuple[float, float]:
    """Return (train_pct, test_pct) for search.

    With the extra option on, the split is 100/0. Otherwise clamp Train so Test is at least 1%.
    """
    if train_on_all_data_enabled(train_on_all_data):
        return 100.0, 0.0
    try:
        train = float(train_pct)
    except (TypeError, ValueError):
        train = DEFAULT_TRAIN_PCT
    train = min(max(train, NORMAL_TRAIN_MIN_PCT), NORMAL_TRAIN_MAX_PCT)
    return train, 100.0 - train


def holdout_split_name(train_on_all_data: Any) -> str:
    """Split used for ranking and 'best pipeline' (never Train)."""
    return 'External' if train_on_all_data_enabled(train_on_all_data) else 'Test'


_TEST_METRIC_COLUMNS = (
    'Accuracy Test',
    'F1-score Test',
    'MAE Test',
    'R² Test',
    'R2 Test',
    'Harrell C-index | Test',
    'C-index | Test',
    'Uno C-index | Test',
)
_EXTERNAL_METRIC_COLUMNS = (
    'Accuracy External',
    'F1-score External',
    'MAE External',
    'R² External',
    'R2 External',
    'Harrell C-index | External',
    'C-index | External',
    'Uno C-index | External',
)


def holdout_split_name_from_metrics(data: Optional[Mapping[str, Any]]) -> str:
    """Infer hold-out split from a results row (Test if present, else External)."""
    if not data:
        return 'Test'
    if any(_metric_present(data, column) for column in _TEST_METRIC_COLUMNS):
        return 'Test'
    if any(_metric_present(data, column) for column in _EXTERNAL_METRIC_COLUMNS):
        return 'External'
    return 'Test'


def metric_column(base: str, split: str) -> str:
    return f'{base} {split}'.strip()


def visualization_split_options(
    *,
    has_internal_test: bool = True,
    has_external: bool = False,
) -> List[Tuple[str, str]]:
    """(label, key) pairs for Visualization 'Results to display'."""
    options: List[Tuple[str, str]] = [('Train', 'train')]
    if has_internal_test:
        options.append(('Test', 'test'))
    if has_external:
        options.append(('External', 'external'))
    if has_internal_test:
        options.append(('Train & Test', 'train_test'))
    if has_internal_test and has_external:
        options.append(('Test & External', 'test_external'))
        options.append(('Train & Test & External', 'train_test_external'))
    if has_external and not has_internal_test:
        options.append(('Train & External', 'train_external'))
    return options


def default_visualization_split_key(
    *,
    has_internal_test: bool = True,
    has_external: bool = False,
) -> str:
    if has_internal_test:
        return 'test'
    if has_external:
        return 'external'
    return 'train'


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN
        return True
    text = str(value).strip().lower()
    return text in ('', 'nan', 'n/a', 'none', 'null')


def _metric_present(data: Mapping[str, Any], column: str) -> bool:
    if column not in data:
        return False
    return not _is_missing(data.get(column))


def row_has_internal_test(data: Optional[Mapping[str, Any]]) -> bool:
    if not data:
        return False
    return any(_metric_present(data, column) for column in _TEST_METRIC_COLUMNS)


def row_has_external(data: Optional[Mapping[str, Any]]) -> bool:
    if not data:
        return False
    return any(_metric_present(data, column) for column in _EXTERNAL_METRIC_COLUMNS)


def frames_have_internal_test(rows: Optional[Iterable[Mapping[str, Any]]]) -> bool:
    if not rows:
        return False
    for row in rows:
        if row_has_internal_test(row):
            return True
    return False


def frames_have_external(rows: Optional[Iterable[Mapping[str, Any]]]) -> bool:
    if not rows:
        return False
    for row in rows:
        if row_has_external(row):
            return True
    return False
