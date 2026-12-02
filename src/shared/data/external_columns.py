# -*- coding: utf-8 -*-
"""
Compare the external test set's columns with the training file's.

Used by main_window on external upload (warning dialog) and at run start (a
missing target stops the run; the rest is logged). Training columns are the
screened training table minus Column Removal and the record ID; external columns are read unscreened, minus
those the training import screen removed (the pipeline drops them too).

Before the search, align_external_to_training only reindexes the encoded
external file to the training columns (missing ones empty, extras dropped).
Added / dropped columns are saved next to it and copied into the run config.
"""
from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Tuple

RENAME_SIMILARITY_CUTOFF = 0.85
MAX_LISTED_COLUMNS = 15
ALIGNMENT_REPORT_FILENAME = 'external_column_alignment.json'


@dataclass
class ExternalColumnReport:
    missing_targets: List[str] = field(default_factory=list)
    missing_features: List[str] = field(default_factory=list)
    extra_columns: List[str] = field(default_factory=list)
    likely_renames: List[Tuple[str, str]] = field(default_factory=list)  # (training, external)

    @property
    def has_mismatch(self) -> bool:
        return bool(self.missing_targets or self.missing_features or self.extra_columns)


def _name_key(name: str) -> str:
    return re.sub(r'[^0-9a-z]', '', str(name).lower())


def _likely_renames(missing: List[str], extra: List[str]) -> List[Tuple[str, str]]:
    """Pair each missing training column with an unused extra external column
    whose name matches ignoring case/punctuation, or is very similar."""
    pairs = []
    unused = list(extra)
    for name in missing:
        key = _name_key(name)
        match = next((e for e in unused if _name_key(e) == key), None)
        if match is None:
            close = difflib.get_close_matches(
                key, [_name_key(e) for e in unused], n=1, cutoff=RENAME_SIMILARITY_CUTOFF,
            )
            if close:
                match = next(e for e in unused if _name_key(e) == close[0])
        if match is not None:
            pairs.append((name, match))
            unused.remove(match)
    return pairs


def compare_external_columns(
    train_columns: Iterable,
    external_columns: Iterable,
    *,
    target_columns: Iterable = (),
    ignore_columns: Iterable = (),
    screen_removed_columns: Iterable = (),
) -> ExternalColumnReport:
    ignore = {str(c) for c in ignore_columns if c}
    removed = {str(c) for c in screen_removed_columns}
    targets = [str(c) for c in target_columns if c]
    train = [str(c) for c in train_columns if str(c) not in ignore]
    external = [str(c) for c in external_columns if str(c) not in ignore and str(c) not in removed]
    train_set, external_set = set(train), set(external)
    missing_targets = [t for t in targets if t not in external_set]
    missing_features = [c for c in train if c not in external_set and c not in targets]
    extra = [c for c in external if c not in train_set]
    return ExternalColumnReport(
        missing_targets=missing_targets,
        missing_features=missing_features,
        extra_columns=extra,
        likely_renames=_likely_renames(missing_targets + missing_features, extra),
    )


def _listed(columns) -> str:
    shown = ', '.join(columns[:MAX_LISTED_COLUMNS])
    more = len(columns) - MAX_LISTED_COLUMNS
    return shown + (f', … (+{more} more)' if more > 0 else '')


def format_external_column_report(report: ExternalColumnReport) -> str:
    """Plain-text summary for a dialog or the run log ('' when columns match)."""
    parts = []
    if report.missing_targets:
        parts.append(
            f"Target column(s) missing from the external test set: {_listed(report.missing_targets)}.\n"
            "The run cannot start until the external file contains them."
        )
    if report.missing_features:
        n = len(report.missing_features)
        parts.append(
            f"{n} feature(s) used in training are missing from the external test set: "
            f"{_listed(report.missing_features)}.\n"
            "Their values will be imputed from the training data for every external sample, "
            "so the model is evaluated without real information on these features: external "
            "performance may be underestimated and not representative of the model."
        )
    if report.extra_columns:
        n = len(report.extra_columns)
        parts.append(
            f"{n} column(s) in the external test set are not in the training data and will be "
            f"dropped: {_listed(report.extra_columns)}."
        )
    if report.likely_renames:
        pairs = [f"{train} → {ext}" for train, ext in report.likely_renames]
        parts.append(
            "Possibly renamed columns (training → external): "
            f"{_listed(pairs)}.\n"
            "If they are the same variable, rename the column in one file so the names match."
        )
    return '\n\n'.join(parts)


def align_external_to_training(external_csv: str, training_csv: str) -> dict:
    """Rewrite the encoded external file with exactly the training file's columns, in
    training order: missing ones added empty (filled later by the training-fitted
    imputer), extra ones dropped. Nothing is fitted on external rows.

    Returns {'added': [...], 'dropped': [...]}, also saved as
    ``external_column_alignment.json`` next to the external file.
    """
    import pandas as pd

    from shared.data.missing_values import read_csv_normalized

    train_columns = list(pd.read_csv(training_csv, nrows=0).columns)
    external = read_csv_normalized(external_csv)
    added = [c for c in train_columns if c not in external.columns]
    dropped = [c for c in external.columns if c not in train_columns]
    if added or dropped or list(external.columns) != train_columns:
        external.reindex(columns=train_columns).to_csv(external_csv, index=False)
    alignment = {'added': [str(c) for c in added], 'dropped': [str(c) for c in dropped]}
    with open(os.path.join(os.path.dirname(external_csv), ALIGNMENT_REPORT_FILENAME), 'w', encoding='utf-8') as handle:
        json.dump(alignment, handle, indent=2)
    return alignment


def read_external_alignment(output_folder) -> dict | None:
    """Added / dropped external columns of a run, or None without an external file."""
    path = os.path.join(str(output_folder or ''), 'external_folder', ALIGNMENT_REPORT_FILENAME)
    try:
        with open(path, encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None
