# -*- coding: utf-8 -*-
"""
Save search metrics per combination so a crash mid-run does not lose finished combos.

Writes one JSON per finished combination to
{output_folder}/combo_results/<sanitized_id>.json, from which Final_Results.csv is
rebuilt at the end or after a crash. Envelope: {mode, combo_id, saved_at, metrics},
metrics being one row with train/test/external merged. Writes are atomic
(tempfile, fsync, os.replace) so parallel workers are safe. IDs are sanitized
(non-word chars to _, max 180 chars) for Windows paths. CSVs are fully quoted UTF-8.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import tempfile
import time
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import pandas as pd

from shared.results.results_format import format_best_parameters, to_json_serializable

COMBO_RESULTS_DIRNAME = 'combo_results'
FINAL_RESULTS_FILENAME = 'Final_Results.csv'
_MAX_COMBO_ID_LEN = 180


def combo_results_dir(output_folder: str) -> str:
    return os.path.join(output_folder, COMBO_RESULTS_DIRNAME)


def final_results_csv_path(output_folder: str) -> str:
    return os.path.join(output_folder, FINAL_RESULTS_FILENAME)


def sanitize_combo_id(combo_id: str) -> str:
    """Filesystem-safe id (underscore-separated, length-limited)."""
    raw = (combo_id or '').strip() or 'pipeline'
    safe = re.sub(r'[^\w\-]+', '_', raw)
    safe = re.sub(r'_+', '_', safe).strip('_')
    if len(safe) > _MAX_COMBO_ID_LEN:
        safe = safe[:_MAX_COMBO_ID_LEN]
    return safe or 'pipeline'


def combo_result_path(output_folder: str, combo_id: str) -> str:
    return os.path.join(
        combo_results_dir(output_folder),
        f'{sanitize_combo_id(combo_id)}.json',
    )


def merge_combo_metric_dicts(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    external: Optional[Mapping[str, Any]] = None,
    *,
    common_keys: Sequence[str],
    shared_keep_from_first: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Merge train/test/(external) slim metric dicts into one Final_Results-style row.

    ``common_keys`` identify the pipeline (merge keys). Columns listed in
    ``shared_keep_from_first`` are taken from train only (avoids Problem Type_train
    style duplication).
    """
    shared = set(shared_keep_from_first or ())
    keys = set(common_keys or ())
    row: Dict[str, Any] = dict(train)

    for source in (test, external):
        if not source:
            continue
        for key, value in source.items():
            if key in keys:
                continue
            if key in shared and key in row:
                continue
            row[key] = value
    return row


def _json_safe_metrics(metrics_row: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert metrics for json.dump; fall back to ``str`` for unknown objects."""
    converted = to_json_serializable(dict(metrics_row))

    def _scrub(value: Any) -> Any:
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, dict):
            return {str(k): _scrub(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_scrub(v) for v in value]
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError, OverflowError):
            return str(value)

    return _scrub(converted) if isinstance(converted, dict) else {'value': _scrub(converted)}


def write_combo_result(
    output_folder: str,
    combo_id: str,
    metrics_row: Mapping[str, Any],
    *,
    mode: str,
) -> str:
    """
    Atomically write one combination's slim metrics to ``combo_results/<id>.json``.

    Returns the final JSON path. Safe for parallel workers (each writes its own file).
    """
    if not output_folder:
        raise ValueError('output_folder is required')
    if not metrics_row:
        raise ValueError('metrics_row must be a non-empty mapping')

    directory = combo_results_dir(output_folder)
    os.makedirs(directory, exist_ok=True)
    safe_id = sanitize_combo_id(combo_id)
    final_path = os.path.join(directory, f'{safe_id}.json')
    payload = {
        'mode': str(mode or ''),
        'combo_id': safe_id,
        'saved_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'metrics': _json_safe_metrics(metrics_row),
    }

    fd, tmp_path = tempfile.mkstemp(
        prefix=f'.{safe_id}.',
        suffix='.tmp.json',
        dir=directory,
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, final_path)
    except Exception:
        try:
            if os.path.isfile(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise

    print(f'[COMBO RESULTS] Saved {safe_id}.json')
    return final_path


def list_combo_result_files(output_folder: str) -> List[str]:
    """Sorted paths of readable ``*.json`` combo result files (excludes temp files)."""
    directory = combo_results_dir(output_folder)
    if not output_folder or not os.path.isdir(directory):
        return []
    paths: List[str] = []
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    for name in sorted(names):
        if not name.endswith('.json'):
            continue
        if name.startswith('.'):
            continue
        if name.endswith('.tmp.json'):
            continue
        paths.append(os.path.join(directory, name))
    return paths


def load_combo_result_payload(path: str) -> Optional[Dict[str, Any]]:
    """Load one combo JSON; returns None if unreadable or incomplete."""
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def load_combo_result_rows(output_folder: str) -> List[Dict[str, Any]]:
    """Load metrics rows from all combo JSON files under ``combo_results/``."""
    rows: List[Dict[str, Any]] = []
    for path in list_combo_result_files(output_folder):
        payload = load_combo_result_payload(path)
        if payload is None:
            print(f'[COMBO RESULTS] Skipping unreadable file: {os.path.basename(path)}')
            continue
        metrics = payload.get('metrics')
        if isinstance(metrics, dict) and metrics:
            rows.append(dict(metrics))
            continue
        # Bare row dict (no envelope), accepted for tests and recovery tools.
        if 'metrics' not in payload and payload:
            rows.append(dict(payload))
    return rows


FINAL_RESULTS_STATUS_FILENAME = 'Final_Results_status.json'


def write_final_results_status(output_folder: str, status: str, n_finished: int, reason: str = '') -> None:
    """Mark Final_Results.csv as partial (Stop / failed search) so a reopened folder
    is not read as a complete run."""
    payload = {'status': status, 'configurations_finished': int(n_finished), 'reason': reason}
    with open(os.path.join(output_folder, FINAL_RESULTS_STATUS_FILENAME), 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2)


def read_final_results_status(output_folder: str) -> Optional[Dict[str, Any]]:
    try:
        with open(os.path.join(output_folder, FINAL_RESULTS_STATUS_FILENAME), encoding='utf-8') as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def combo_results_count(output_folder: str) -> int:
    return len(list_combo_result_files(output_folder))


def dataframe_from_combo_results(output_folder: str) -> Optional[pd.DataFrame]:
    """Build a DataFrame from durable combo JSON files, or None if none exist."""
    rows = load_combo_result_rows(output_folder)
    if not rows:
        return None
    return pd.DataFrame(rows)


def _cell_for_csv(value: Any) -> Any:
    """Flatten list/dict cells so Python repr commas cannot become extra columns."""
    if value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        return ' | '.join(str(v) for v in value)
    if isinstance(value, dict):
        formatted = format_best_parameters(value)
        return formatted if formatted else json.dumps(value, ensure_ascii=False)
    return value


def _prepare_final_results_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy *df* with object list/dict cells stringified for CSV export."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(_cell_for_csv)
    return out


def write_results_dataframe_csv(df: pd.DataFrame, path: str) -> str:
    """
    Write a results table that Excel / LibreOffice open without shifting columns.

    Cells may contain ``;``, which LibreOffice on Linux often treats as a
    separator when unquoted. So quote all fields, use a UTF-8 BOM for Excel, and
    keep comma as the only delimiter.
    """
    prepared = _prepare_final_results_frame(df)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    prepared.to_csv(
        path,
        index=False,
        encoding='utf-8-sig',
        quoting=csv.QUOTE_ALL,
        lineterminator='\n',
    )
    return path


def write_final_results_csv(df: pd.DataFrame, output_folder: str) -> str:
    """Write ``Final_Results.csv`` under ``output_folder``; return its path."""
    os.makedirs(output_folder, exist_ok=True)
    return write_results_dataframe_csv(df, final_results_csv_path(output_folder))


def rebuild_final_results_csv(
    output_folder: str,
    *,
    postprocess: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> Optional[str]:
    """
    Rebuild ``Final_Results.csv`` from ``combo_results/*.json``.

    Returns the CSV path, or None when no combo results exist.
    ``postprocess`` may enrich/reorder/drop columns (mode-specific cleanup).
    """
    df = dataframe_from_combo_results(output_folder)
    if df is None or df.empty:
        return None
    if postprocess is not None:
        df = postprocess(df)
    existing = final_results_csv_path(output_folder)
    if os.path.isfile(existing):
        # The search-written table has notes/metadata a rebuild may not restore.
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        shutil.copy2(existing, os.path.join(output_folder, f'Final_Results_before_rebuild_{stamp}.csv'))
    return write_final_results_csv(df, output_folder)


def drop_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Drop listed columns when present."""
    if df is None or df.empty:
        return df
    drop = [c for c in columns if c in df.columns]
    return df.drop(columns=drop) if drop else df
