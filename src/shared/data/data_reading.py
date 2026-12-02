# -*- coding: utf-8 -*-
"""
Load a CSV/Excel file (or an in-memory DataFrame) into a cleaned DataFrame;
the first step after file selection.

Unambiguous missing tokens are normalized at read time; ambiguous ones (none,
unknown, ?, ...) only in feature columns once protected columns are known (an
empty list means all are features). Optional cleanup drops blank/Unnamed or
exact index-like headers, empty or constant columns and content duplicates. Numeric
headers (wavelengths, gene IDs, years) are kept unless their values are a
0..n-1 or 1..n row index. drop_duplicate_content=False (preview loads, outcome
not known yet) keeps content copies.

DataLoader caches the frame on _frame and returns None and logs on failure.
run_data_reading writes first_checked.csv (or first_checked_external.csv, which
drops exactly the columns removed from the training file); main_window keeps it
as first_checked_path.
"""
import json
import os
import pandas as pd
from loguru import logger
import numpy as np

from shared.data.missing_values import normalize_missing_values, READ_NA_KWARGS

# Import openpyxl up front so a missing package is logged at startup.
try:
    import openpyxl
    logger.info("openpyxl library loaded successfully")
except ImportError:
    logger.warning("openpyxl library not found - Excel files may not work properly")

REMOVED_COLUMNS_FILENAME = 'first_checked_removed_columns.json'


def _normalized_header_key(name):
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ''
    return str(name).strip()


def _group_positions_by_name(headers):
    """Map each stripped header name to the (possibly single) positions sharing it."""
    groups = {}
    for index, name in enumerate(headers):
        key = _normalized_header_key(name)
        groups.setdefault(key, []).append(index)
    return groups


def _read_raw_header_row(path):
    """Header cells as stored in the file, before pandas renames duplicates."""
    try:
        if str(path).endswith('.csv'):
            raw = pd.read_csv(
                path,
                header=None,
                nrows=1,
                dtype=str,
                keep_default_na=False,
            )
            if raw.empty or raw.shape[1] == 0:
                return None
            return raw.iloc[0].tolist()
        if str(path).endswith('.xlsx'):
            workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                sheet = workbook.worksheets[0]
                row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), None)
            finally:
                workbook.close()
            if row is None:
                return None
            return list(row)
    except Exception as exc:
        logger.warning(f'Could not read the raw header row from {path}: {exc}')
        return None
    return None


def _warn_same_name_different_content(df, headers):
    """Log (without dropping) columns that share a raw file header but hold
    different data. Dropping redundant columns is handled separately, by
    content, in DataLoader._drop_duplicate_content_columns; this only
    flags the cases that step will *not* remove.
    """
    if not headers:
        return
    if len(headers) != df.shape[1]:
        logger.warning(
            'Raw header count does not match loaded columns; '
            'skipping same-name/different-content check.'
        )
        return
    for key, positions in _group_positions_by_name(headers).items():
        if not key or len(positions) <= 1:
            continue
        columns = [df.iloc[:, i] for i in positions]
        if all(columns[0].equals(col) for col in columns[1:]):
            continue
        labels = [df.columns[i] for i in positions]
        logger.warning(
            f"Columns {labels} share the header '{key}' but have different "
            f"content; keeping all of them."
        )


def _is_pure_numeric_header(name) -> bool:
    """True when the header is only digits after stripping _, :, and ."""
    compact = str(name).lower().strip().replace('_', '').replace(':', '').replace('.', '')
    return bool(compact) and compact.isdigit()


def _is_index_like_series(series: pd.Series) -> bool:
    """True when values look like a leftover row index (0..n-1 or 1..n)."""
    if series is None or len(series) == 0:
        return False
    numeric = pd.to_numeric(series, errors='coerce')
    if numeric.isna().any():
        return False
    n = len(numeric)
    if int(numeric.nunique(dropna=False)) != n:
        return False
    values = np.sort(numeric.to_numpy(dtype=float))
    if np.allclose(values, np.arange(n, dtype=float)):
        return True
    if np.allclose(values, np.arange(1, n + 1, dtype=float)):
        return True
    return False


def _comparison_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy used only to compare column contents: missing-value markers count as
    missing and numeric text is parsed, so 'age' written with '?' equals 'years'
    left blank. Category-like tokens (none / - / .) match the storage rule:
    only treated as missing on mostly-numeric columns. Stored values are unchanged."""
    from shared.data.missing_values import missing_marker_token_set_for_series

    out = df.copy()
    for i in range(out.shape[1]):
        col = out.iloc[:, i]
        if not (pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col)):
            continue
        tokens = missing_marker_token_set_for_series(col, include_ambiguous=True)
        is_marker = col.astype(str).str.strip().str.lower().isin(tokens) & col.notna()
        col = col.where(~is_marker)
        numeric = pd.to_numeric(col, errors='coerce')
        out.iloc[:, i] = numeric if numeric.notna().sum() == col.notna().sum() else col
    return out


def _same_comparison_content(cmp: pd.DataFrame, earlier: int, later: int) -> bool:
    """True when two comparison-frame columns match under DataFrame.duplicated.

    That is the check that built the drop mask. Series.equals is stricter: it
    rejects int versus float, and a numeric column versus the same values still
    held as object after marker normalization.
    """
    pair = cmp.iloc[:, [earlier, later]].T
    return bool(pair.duplicated(keep=False).all())


class DataLoader:
    """Reads Excel, CSV, or DataFrame and returns a DataFrame."""
    def __init__(self, file_path, clean_unwanted_columns=True, protected_columns=None,
                 drop_duplicate_content=True):
        self.file = file_path
        self._frame = None
        self.saved_path = None
        self.clean_unwanted_columns = clean_unwanted_columns
        self.drop_duplicate_content = drop_duplicate_content
        self.removed_columns = []
        # None means the target is not known yet; an empty list means all
        # columns are features.
        self._protected_columns_specified = protected_columns is not None
        self.protected_columns = {str(c) for c in (protected_columns or []) if c}
    
    def __call__(self):
        return self.read_file()

    def _normalize_loaded_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Unambiguous always; ambiguous on features once protect set is known."""
        if not self._protected_columns_specified:
            return normalize_missing_values(frame, apply_ambiguous=False)
        return normalize_missing_values(
            frame,
            exclude_columns=list(self.protected_columns),
            apply_ambiguous=True,
        )

    def _set_frame(self, frame: pd.DataFrame):
        if not isinstance(frame, pd.DataFrame):
            logger.error(f'Input is not a DataFrame: {type(frame)}') 
            return
        # The caller normalizes via _normalize_loaded_frame before cleanup and before this.
        self._frame = frame
        logger.trace(f'Frame set -> {type(frame)}')

    def _clean_unwanted_columns(self, df, raw_headers=None):
        """
        Remove unwanted columns while keeping data columns.

        Args:
            raw_headers: source-file header cells before pandas renamed
                duplicates (name, name.1, ...); used only to warn about
                same-name/different-content columns.
        """
        original_shape = df.shape

        logger.debug(f"Column clean: shape={df.shape}, n_columns={df.shape[1]}")

        # Columns that share a raw file header but hold different data are
        # kept; flag the collision before anything else changes column
        # positions relative to raw_headers.
        if raw_headers is not None:
            _warn_same_name_different_content(df, raw_headers)

        # Drop a later column whose content exactly duplicates an earlier
        # column's, regardless of name. This removes repeated file headers
        # (when the content also matches) and any other identical column pair.
        df = self._drop_duplicate_content_columns(df)

        # Safety net for a DataFrame passed in directly (e.g. via pd.concat):
        # literal duplicate column labels can reach us already, which later
        # code (df[col] lookups) cannot handle unambiguously.
        df = self._ensure_unique_labels(df)

        columns_to_remove = []
        for col in df.columns:
            col_str = str(col).strip()

            if self._is_unwanted_column(col_str):
                columns_to_remove.append(col)
                logger.debug(f"Marking column for removal: '{col}' (unwanted pattern)")
                continue

            # Numeric headers are features (spectra, gene IDs, years) unless the
            # values themselves are a leftover 0..n-1 or 1..n row index.
            if _is_pure_numeric_header(col_str) and _is_index_like_series(df[col]):
                columns_to_remove.append(col)
                logger.debug(
                    f"Marking column for removal: '{col}' "
                    f"(numeric header with index-like values)"
                )

        columns_to_remove.extend(self._find_empty_columns(df))
        columns_to_remove.extend(self._find_constant_columns(df))

        # Deduplicate the removal list, preserving order, and never remove protected columns.
        columns_to_remove = [
            c for c in dict.fromkeys(columns_to_remove) if str(c) not in self.protected_columns
        ]

        self.removed_columns.extend(columns_to_remove)
        if columns_to_remove:
            df_cleaned = df.drop(columns=columns_to_remove)
            logger.info(
                f"Removed {len(columns_to_remove)} unwanted column(s); "
                f"kept {df_cleaned.shape[1]} of {original_shape[1]} "
                f"(shape {original_shape} -> {df_cleaned.shape})"
            )
            logger.debug(f"Removed columns: {columns_to_remove}")
        else:
            df_cleaned = df
            logger.debug("No unwanted columns found; all columns preserved.")

        return df_cleaned

    def _drop_duplicate_content_columns(self, df):
        """Drop a later column whose values exactly match an earlier column's,
        regardless of name. NaN-safe (two columns with matching missing-value
        patterns compare equal). The stored frame is not rewritten.
        """
        if not self.drop_duplicate_content or df.shape[1] <= 1:
            return df
        try:
            cmp = _comparison_frame(df)
            dup_mask = cmp.T.duplicated(keep='first').to_numpy()
        except Exception as exc:
            logger.warning(f"Skipping content-based duplicate-column check: {exc}")
            return df
        if not dup_mask.any():
            return df
        dup_mask = self._keep_protected_duplicates(cmp, dup_mask)
        if not dup_mask.any():
            return df
        dropped_labels = [df.columns[i] for i, is_dup in enumerate(dup_mask) if is_dup]
        self.removed_columns.extend(dropped_labels)
        logger.info(
            f"Removed {len(dropped_labels)} column(s) with content identical "
            f"to an earlier column: {dropped_labels}"
        )
        return df.loc[:, ~dup_mask].copy()

    def _keep_protected_duplicates(self, cmp, dup_mask):
        """When a protected (target) column duplicates an earlier column, keep the
        target and drop that earlier copy instead; never drop a protected column.

        ``cmp`` is the comparison frame. The earlier copy is the column
        duplicated() matched, including int/float and marker spelling.
        """
        if not self.protected_columns:
            return dup_mask
        dup_mask = np.array(dup_mask, dtype=bool)
        cols = list(cmp.columns)
        for i, is_dup in enumerate(list(dup_mask)):
            if not is_dup or str(cols[i]) not in self.protected_columns:
                continue
            dup_mask[i] = False
            for j in range(i):
                if not dup_mask[j] and _same_comparison_content(cmp, j, i):
                    if str(cols[j]) not in self.protected_columns:
                        dup_mask[j] = True
                    break
        return dup_mask

    def _ensure_unique_labels(self, df):
        """Disambiguate literal duplicate column labels, if any survived this
        far. This only happens for a DataFrame passed in directly, since
        pandas already renames duplicate headers when reading a file.
        """
        cols = list(df.columns)
        if len(cols) == len(set(cols)):
            return df
        seen = {}
        new_cols = []
        for col in cols:
            if col not in seen:
                seen[col] = 0
                new_cols.append(col)
                continue
            seen[col] += 1
            candidate = f"{col}_{seen[col]}"
            while candidate in seen:
                seen[col] += 1
                candidate = f"{col}_{seen[col]}"
            seen[candidate] = 0
            new_cols.append(candidate)
        out = df.copy()
        out.columns = new_cols
        logger.warning(
            f"Duplicate column labels found; disambiguated: {cols} -> {new_cols}"
        )
        return out

    def _find_empty_columns(self, df):
        """Find columns that are completely empty or have only NaN values."""
        empty_columns = []
        
        for col in df.columns:
            if df[col].isna().all() or df[col].isnull().all():
                empty_columns.append(col)
                logger.debug(f"Marking empty column for removal: '{col}'")
        
        return empty_columns
    
    def _find_constant_columns(self, df):
        """Find columns that have only one unique value (constant columns).

        Uses ``nunique(dropna=False)`` so presence/absence indicators
        (``yes``/blank, ``1``/blank) are kept: NaN counts as a second value.
        """
        constant_columns = []
        
        for col in df.columns:
            n_unique = df[col].nunique(dropna=False)
            if n_unique <= 1:
                constant_columns.append(col)
                logger.debug(
                    f"Marking constant column for removal: '{col}' "
                    f"(unique values: {n_unique})"
                )
        
        return constant_columns
    
    def _is_unwanted_column(self, col_name):
        """
        True only for obvious non-feature junk (Excel Unnamed, blank names, etc.).

        Do NOT drop real features/targets whose names contain words like median,
        mean, value, total, count; those are common in ML datasets
        (e.g. median_house_value, mean_radius, total_bedrooms).
        """
        col_lower = col_name.lower().strip()

        if not col_lower or col_lower.isspace():
            return True

        # Excel / pandas placeholder headers
        if col_lower == 'unnamed' or col_lower.startswith('unnamed:'):
            return True

        # Exact junk / index-like headers only (not prefix matches on real names)
        exact_junk = {
            'index',
            'row_number',
            'row_num',
            'rownumber',
            's.no',
            's_no',
            'sno',
            'unnamed: 0',
        }
        if col_lower in exact_junk:
            return True

        # Pure numeric headers are not junk by name alone. Cleanup drops
        # them only when the column values are index-like (see
        # _is_index_like_series in _clean_unwanted_columns).

        # Single punctuation / placeholder tokens
        if col_lower in {
            '-', '_', '.', ':', ';', ',', '|', '\\', '/', '?', '!',
            '@', '#', '$', '%', '^', '&', '*', '(', ')', '+', '=',
            '[', ']', '{', '}', '<', '>', '~', '`',
        }:
            return True

        return False

    def read_file(self):

        """Read file with different formats and returns a DataFrame."""
        if self._frame is not None:
            return self._frame

        try:
            if isinstance(self.file, pd.DataFrame):
                frame = self._normalize_loaded_frame(self.file)
                if self.clean_unwanted_columns:
                    frame = self._clean_unwanted_columns(frame)
                self._set_frame(frame)
                logger.info('DataFrame provided directly')
                return self._frame

            if isinstance(self.file, str):
                if self.file.endswith(".csv"):
                    raw_headers = (
                        _read_raw_header_row(self.file)
                        if self.clean_unwanted_columns else None
                    )
                    frame = pd.read_csv(self.file, **READ_NA_KWARGS)
                    frame = self._normalize_loaded_frame(frame)
                    if self.clean_unwanted_columns:
                        frame = self._clean_unwanted_columns(frame, raw_headers=raw_headers)
                    self._set_frame(frame)

                elif self.file.endswith(".xlsx"):
                    try:
                        raw_headers = (
                            _read_raw_header_row(self.file)
                            if self.clean_unwanted_columns else None
                        )
                        frame = pd.read_excel(self.file, engine='openpyxl', **READ_NA_KWARGS)
                        frame = self._normalize_loaded_frame(frame)
                        if self.clean_unwanted_columns:
                            frame = self._clean_unwanted_columns(frame, raw_headers=raw_headers)
                        self._set_frame(frame)
                    except ImportError as e:
                        if "openpyxl" in str(e).lower():
                            logger.error(f'openpyxl library not found. Please install it using: pip install openpyxl')
                        else:
                            logger.error(f'Missing Excel dependency: {e}')
                        return None
                    except Exception as e:
                        logger.error(f'Error reading Excel file: {e}')
                        return None

                else:
                    logger.error(f'Invalid file type. Allowed types are .csv and .xlsx. Check -> {self.file}')
                    return None

                logger.info(f'Loaded file: {self.file}')
                return self._frame

            logger.error(f'Invalid input type. Expected a file path or DataFrame, got {type(self.file)}.')
            return None

        except FileNotFoundError:
            logger.error(f'File not found: {self.file}')
            return None
        except pd.errors.EmptyDataError:
            logger.error(f'No data: {self.file} is empty')
            return None
        except pd.errors.ParserError:
            logger.error(f'Parsing error: Could not parse {self.file}')
            return None
        except Exception as e:
            logger.error(f'Error reading file: {e}')
            return None

    def save_to_path(self, save_path=None, output_folder=None):
        if self._frame is None:
            logger.error('No DataFrame to save.')
            return None
        # Always use user-provided path if given
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        elif output_folder is not None:
            os.makedirs(output_folder, exist_ok=True)
            save_path = os.path.join(output_folder, 'first_checked.csv')
        else:
            # As a last resort, use current directory
            save_path = os.path.join('.', 'first_checked.csv')
            os.makedirs('.', exist_ok=True)
        try:
            self._frame.to_csv(save_path, index=False)
            logger.info(f'Saved DataFrame to {save_path}')
            self.saved_path = save_path
            return save_path
        except Exception as e:
            logger.error(f'Error saving file: {e}')
            return None


def _save_removed_columns(saved_path, removed_columns):
    path = os.path.join(os.path.dirname(os.path.abspath(saved_path)), REMOVED_COLUMNS_FILENAME)
    try:
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump([str(c) for c in removed_columns], handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        logger.warning(f'Could not save removed columns list: {exc}')


def load_removed_columns(first_checked_path):
    """Columns the training import screen removed (saved beside first_checked.csv), or None."""
    if not first_checked_path:
        return None
    path = os.path.join(os.path.dirname(os.path.abspath(first_checked_path)), REMOVED_COLUMNS_FILENAME)
    try:
        with open(path, encoding='utf-8') as handle:
            columns = json.load(handle)
    except (OSError, ValueError):
        return None
    return columns if isinstance(columns, list) else None


def run_data_reading(input_path, output_path=None, output_folder=None, clean_unwanted_columns=True,
                     drop_columns=None, protected_columns=None):
    """Load, screen and save a table. With ``drop_columns`` (external file) the
    screen is skipped and only those columns (the training screen's removals)
    are dropped. ``protected_columns`` (target / duration / event) are never
    dropped by the screen."""
    screen = clean_unwanted_columns and drop_columns is None
    loader = DataLoader(input_path, clean_unwanted_columns=screen, protected_columns=protected_columns)
    df = loader()
    if df is None:
        return None
    if drop_columns is not None:
        drop_set = {str(c) for c in drop_columns}
        present = [c for c in df.columns if str(c) in drop_set]
        if present:
            loader._frame = df.drop(columns=present)
        logger.info(f"Dropped {len(present)} column(s) removed by the training import screen: {present}")

    if output_path is not None:
        save_path = output_path
    elif output_folder is not None:
        save_path = os.path.join(output_folder, 'first_checked.csv')
    else:
        save_path = os.path.join('.', 'first_checked.csv')
    loader.save_to_path(save_path)
    if screen:
        _save_removed_columns(save_path, loader.removed_columns)
    return save_path
