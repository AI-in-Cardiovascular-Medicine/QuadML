# -*- coding: utf-8 -*-
"""
Native SurvSHAP(t) engine for Survival Interpretability (QuadML).

Reference-aligned compute helpers for Survival only, with no GUI code; the
Interpretability GUI reaches it through survival_interpretability. Adapted from
the external reference SurvivalSHAPExplainer (loky + RAM-capped workers,
background predict cache, auto background shrink, warm-up/probe ETA). Defaults
to ``calculation_method='shap_kernel'``; a Survival-owned orientation patch
normalizes shap>=0.45 multi-output layouts before survshap builds DataFrames.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import pickle
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parallel / memory constants (from reference shap_explainer)
# ---------------------------------------------------------------------------

_WORKER_BASE_RSS_BYTES = 400 * 1024 ** 2
_MODEL_RSS_MULTIPLIER = 2.5
_REDUCED_BACKGROUND_SIZE = 50
_SLOW_MODEL_PICKLE_BYTES = 20 * 1024 ** 2
_SLOW_TIME_THRESHOLD_SEC = 10 * 60
SURVSHAP_DEFAULT_N_PATIENTS = 100
SURVSHAP_DEFAULT_N_TRAIN_SAMPLES = 100
SURVSHAP_DEFAULT_N_JOBS = 10
# KernelExplainer coalition budget: 10 per feature, at most 300 (shap's "auto",
# 2p + 2048, is far too slow for survival curves). shap evaluates at most the
# 2^p - 2 coalitions that exist, so small feature sets use all of them.
SURVSHAP_COALITIONS_PER_FEATURE = 10
SURVSHAP_MAX_COALITIONS = 300


def survshap_coalition_budget(n_features: int) -> int:
    """KernelExplainer ``nsamples`` for SurvSHAP(t)."""
    return max(1, min(SURVSHAP_COALITIONS_PER_FEATURE * int(n_features), SURVSHAP_MAX_COALITIONS))


def survshap_method_description(n_features: int, n_background: int, n_explained: int) -> str:
    """One line stating how SurvSHAP(t) was computed (coalitions, background, patients)."""
    p = int(n_features)
    available = 2 ** p - 2 if p < 63 else float('inf')
    used = min(survshap_coalition_budget(p), available)
    if p <= 1:
        coalitions = 'a single feature (no coalitions needed)'
    elif used >= available:
        coalitions = f'all {int(available):,} coalitions'
    else:
        total = f'{int(available):,}' if available < 1e9 else f'{float(available):.1e}'
        coalitions = f'{int(used):,} of {total} coalitions (sampled)'
    return (
        f'SurvSHAP(t): KernelSHAP using {coalitions}, with a background of '
        f'{int(n_background):,} training patients; {int(n_explained):,} patients explained.'
    )
SURVSHAP_CACHE_SCHEMA_VERSION = 'quadml-survshap-v5'
# User-facing Save/Load archive (JSON metadata stored inside the npz; no sidecar, no pickle).
SURVSHAP_NPZ_SCHEMA_VERSION = 'quadml-survshap-npz-v1'

# Idempotent marker on patched survshap.prepare_result_df (shap 0.45+ orientation).
_SURVSHAP_ORIENTATION_PATCH_ATTR = '_quadml_shap_kernel_orientation_patched'
# Idempotent marker on patched survshap.shap_kernel_explainer (matrix + nsamples).
_SURVSHAP_MATRIX_PREDICT_PATCH_ATTR = '_quadml_shap_kernel_matrix_predict_patched'
_SURVSHAP_SHAP_KERNEL_PATCH_VERSION = 3

_tls = threading.local()


class SurvSHAPCancelled(Exception):
    """Raised when SurvSHAP(t) Compute is stopped by the user."""


def kernel_shap_feature_time_matrix(res: Any) -> np.ndarray:
    """``(n_features, n_timestamps)`` SHAP matrix for one explained observation, built
    from the known KernelExplainer layout (no shape guessing, which fails when the
    feature count equals the number of time points):

    - shap >= 0.45: array ``(1, n_features, n_outputs)``;
    - older shap: list of ``n_outputs`` arrays ``(1, n_features)``.
    """
    if isinstance(res, list):
        arr = np.stack([np.asarray(r, dtype=float) for r in res], axis=-1)
    else:
        arr = np.asarray(res, dtype=float)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f'Expected SHAP values for one observation; got shape {arr.shape}.')
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f'Unexpected SurvSHAP KernelExplainer output shape {arr.shape}.')
    return arr


def normalize_survshap_kernel_shap_matrix(
    shap_values: Any,
    n_features: int,
    n_timestamps: int,
) -> np.ndarray:
    """
    Ensure SurvSHAP KernelExplainer matrices are ``(n_features, n_timestamps)``.

    survshap builds a DataFrame from ``np.vstack(res).T`` with
    ``columns=timestamps``; on shap>=0.45 the layout can already be transposed,
    raising ``ValueError: Shape of passed values is (...)``. Normalized here
    instead of editing site-packages.
    """
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(
            f'SurvSHAP shap_values must be 2-D; got shape {getattr(arr, "shape", None)}.',
        )
    n_features = int(n_features)
    n_timestamps = int(n_timestamps)
    if n_features < 1 or n_timestamps < 1:
        raise ValueError(
            f'n_features ({n_features}) and n_timestamps ({n_timestamps}) must be >= 1.',
        )
    if arr.shape == (n_features, n_timestamps):
        return arr
    if arr.shape == (n_timestamps, n_features):
        return arr.T
    # Lenient guard matching the proposed prepare_result_df fix: wrong column count
    # but row count equals timestamps: transpose once.
    if arr.shape[1] != n_timestamps and arr.shape[0] == n_timestamps:
        return arr.T
    raise ValueError(
        'SurvSHAP shap_values shape '
        f'{arr.shape} is incompatible with n_features={n_features}, '
        f'n_timestamps={n_timestamps}.',
    )


def install_survshap_shap_kernel_orientation_patch() -> bool:
    """
    Monkeypatch survshap ``prepare_result_df`` to normalize KernelExplainer shapes.

    Idempotent and Survival-owned (does not permanently edit site-packages).
    Returns True if the patch was newly installed, False if already present.
    """
    import survshap.predict_explanations.utils as su

    current = su.prepare_result_df
    if getattr(current, _SURVSHAP_ORIENTATION_PATCH_ATTR, False):
        return False

    _orig = getattr(current, '__wrapped__', current)

    def _prepare_result_df_patched(
        new_observation,
        variable_names,
        shap_values,
        timestamps,
        aggregation_method,
    ):
        n_features = len(variable_names)
        n_timestamps = len(np.asarray(timestamps).ravel())
        shap_values = normalize_survshap_kernel_shap_matrix(
            shap_values,
            n_features=n_features,
            n_timestamps=n_timestamps,
        )
        return _orig(
            new_observation,
            variable_names,
            shap_values,
            timestamps,
            aggregation_method,
        )

    _prepare_result_df_patched.__wrapped__ = _orig  # type: ignore[attr-defined]
    setattr(_prepare_result_df_patched, _SURVSHAP_ORIENTATION_PATCH_ATTR, True)
    su.prepare_result_df = _prepare_result_df_patched
    return True


def install_survshap_shap_kernel_matrix_predict_patch() -> bool:
    """
    Monkeypatch survshap ``shap_kernel_explainer`` for QuadML SurvSHAP.

    Prefers the matrix curve predict when bound (fewer StepFunction objects) and
    calls ``shap_values(..., nsamples=survshap_coalition_budget(p), l1_reg=..., silent=True)``
    instead of stock ``shap_values(new_observation)`` (``nsamples='auto'``).
    Idempotent (versioned).
    """
    import warnings

    import shap
    import survshap.predict_explanations.utils as su

    current = su.shap_kernel_explainer
    if getattr(current, '_quadml_shap_kernel_patch_version', 0) >= _SURVSHAP_SHAP_KERNEL_PATCH_VERSION:
        return False

    _orig = getattr(current, '__wrapped__', current)

    def _reference_shap_values_kwargs(new_observation, nsamples: int) -> Dict[str, Any]:
        n_features = int(np.asarray(new_observation).shape[-1]) if new_observation is not None else 1
        if hasattr(new_observation, 'shape') and len(getattr(new_observation, 'shape', ())) >= 2:
            n_features = int(new_observation.shape[1])
        return {
            'nsamples': int(nsamples),
            'l1_reg': f'num_features({n_features})',
            'silent': True,
        }

    @contextlib.contextmanager
    def _force_reference_shap_values_kwargs(nsamples: int, n_features: int):
        """Inject reference kwargs when falling back to stock survshap ``shap_values``."""
        orig_sv = shap.KernelExplainer.shap_values

        def _shap_values(self, X, **kw):
            kw.setdefault('nsamples', int(nsamples))
            kw.setdefault('l1_reg', f'num_features({int(n_features)})')
            kw.setdefault('silent', True)
            return orig_sv(self, X, **kw)

        shap.KernelExplainer.shap_values = _shap_values  # type: ignore[method-assign]
        try:
            yield
        finally:
            shap.KernelExplainer.shap_values = orig_sv  # type: ignore[method-assign]

    def _shap_kernel_explainer_patched(
        explainer,
        new_observation,
        function_type,
        aggregation_method,
        timestamps,
        **kwargs,
    ):
        n_features = int(getattr(new_observation, 'shape', [1, 1])[1])
        nsamples = int(kwargs.pop('nsamples', None) or survshap_coalition_budget(n_features))
        matrix_fn = getattr(explainer, '_quadml_predict_curve_matrix', None)
        stored_times = getattr(explainer, '_quadml_eval_times', None)

        def _fallback():
            with _force_reference_shap_values_kwargs(nsamples, n_features):
                return _orig(
                    explainer,
                    new_observation,
                    function_type,
                    aggregation_method,
                    timestamps,
                    **kwargs,
                )

        if matrix_fn is None:
            return _fallback()

        if timestamps is None:
            if stored_times is None:
                return _fallback()
            timestamps = stored_times

        t_arr = np.asarray(timestamps, dtype=float).ravel()
        if stored_times is not None:
            stored = np.asarray(stored_times, dtype=float).ravel()
            if len(stored) != len(t_arr) or not np.allclose(stored, t_arr, rtol=0.0, atol=1e-9):
                return _fallback()

        target = np.asarray(matrix_fn(new_observation), dtype=float)
        target_fun = target[0] if target.ndim == 2 else target.ravel()

        bg = getattr(explainer, '_quadml_bg_curve_matrix', None)
        if bg is None:
            bg = np.asarray(matrix_fn(explainer.data), dtype=float)
        baseline_fun = np.mean(np.asarray(bg, dtype=float), axis=0)

        def predict_function(X):
            return np.asarray(matrix_fn(X), dtype=float)

        sv_kwargs = _reference_shap_values_kwargs(new_observation, nsamples)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=UserWarning)
            exp = shap.KernelExplainer(predict_function, explainer.data, **kwargs)
            res = exp.shap_values(new_observation, **sv_kwargs)

        shap_values = kernel_shap_feature_time_matrix(res)

        variable_names = explainer.data.columns
        result = su.prepare_result_df(
            new_observation,
            variable_names,
            shap_values,
            timestamps,
            aggregation_method,
        )
        return result, target_fun, baseline_fun, timestamps

    _shap_kernel_explainer_patched.__wrapped__ = _orig  # type: ignore[attr-defined]
    setattr(_shap_kernel_explainer_patched, _SURVSHAP_MATRIX_PREDICT_PATCH_ATTR, True)
    setattr(
        _shap_kernel_explainer_patched,
        '_quadml_shap_kernel_patch_version',
        _SURVSHAP_SHAP_KERNEL_PATCH_VERSION,
    )
    su.shap_kernel_explainer = _shap_kernel_explainer_patched
    # PredictSurvSHAP.fit() (object.py) did `from .utils import shap_kernel_explainer`
    # at its own import time, which copied the *original* function into object.py's
    # namespace. Patching su.shap_kernel_explainer alone never reaches that copy;
    # rebind it explicitly so object.py's bare-name call resolves to the patched version.
    import survshap.predict_explanations.object as so
    so.shap_kernel_explainer = _shap_kernel_explainer_patched
    logger.info(
        'SurvSHAP shap_kernel: KernelExplainer budget nsamples=min(%s*p, %s) '
        '(l1_reg=num_features(p), silent=True).',
        SURVSHAP_COALITIONS_PER_FEATURE, SURVSHAP_MAX_COALITIONS,
    )
    return True


def install_survshap_shap_kernel_patches() -> None:
    """Install all Survival-owned survshap ``shap_kernel`` compatibility/speed patches."""
    install_survshap_shap_kernel_orientation_patch()
    install_survshap_shap_kernel_matrix_predict_patch()


def shutdown_survshap_loky_workers() -> None:
    """
    Immediately stop this process's joblib/loky worker pool used by SurvSHAP.

    Safe for Survival Interpretability Stop Computing: ML search runs in a
    separate subprocess with its own loky pool, so this does not touch it.
    """
    try:
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor().shutdown(wait=False, kill_workers=True)
    except Exception:
        pass
    try:
        import psutil

        me = psutil.Process(os.getpid())
        targets = []
        for child in me.children(recursive=False):
            try:
                name = (child.name() or '').lower()
                cmdline = ' '.join(child.cmdline() or []).lower()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if (
                'loky' in name
                or 'loky' in cmdline
                or 'joblib' in cmdline
                or 'resource_tracker' in cmdline
            ):
                targets.append(child)
                try:
                    targets.extend(child.children(recursive=True))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        for proc in targets:
            try:
                proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if targets:
            _gone, alive = psutil.wait_procs(targets, timeout=0.4)
            for proc in alive:
                try:
                    proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
    except Exception:
        pass


def _thread_local_choice(*args, **kwargs):
    return _tls.rng.choice(*args, **kwargs)


def _thread_local_permutation(*args, **kwargs):
    return _tls.rng.permutation(*args, **kwargs)


@contextlib.contextmanager
def _thread_local_numpy_random():
    """Scope monkeypatch of np.random.choice/permutation to a per-task RNG."""
    orig_choice = np.random.choice
    orig_permutation = np.random.permutation
    np.random.choice = _thread_local_choice
    np.random.permutation = _thread_local_permutation
    try:
        yield
    finally:
        np.random.choice = orig_choice
        np.random.permutation = orig_permutation


def _pickled_size(obj) -> int:
    """Serialized size of obj in bytes without materializing the full byte string."""

    class _CountingFile:
        def __init__(self):
            self.n = 0

        def write(self, data):
            self.n += memoryview(data).nbytes

    counter = _CountingFile()
    pickle.Pickler(counter, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
    return int(counter.n)


def _total_memory_bytes() -> int:
    """Total physical RAM in bytes (POSIX / Windows; falls back to 16 GB)."""
    try:
        return int(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys)
    except Exception:
        pass
    return 16 * 1024 ** 3


_LOKY_MODEL_MEMORY_BUDGET_BYTES = _total_memory_bytes() // 2


def resolve_survshap_n_jobs(requested: Optional[int], pickle_bytes: int) -> int:
    """Cap n_jobs by CPU count and estimated per-worker RAM budget."""
    cpu_count = os.cpu_count() or (requested or 1)
    if requested is None or int(requested) <= 0:
        requested_n = int(cpu_count)
    else:
        requested_n = int(requested)
    cpu_capped = min(requested_n, int(cpu_count))
    per_worker_bytes = _WORKER_BASE_RSS_BYTES + _MODEL_RSS_MULTIPLIER * float(pickle_bytes)
    memory_capped = max(1, int(_LOKY_MODEL_MEMORY_BUDGET_BYTES // per_worker_bytes))
    return int(min(cpu_capped, memory_capped))


def resolve_survshap_n_train_samples(
    model_name: Optional[str],
    n_train_samples: int,
    *,
    heavy_cap: int = _REDUCED_BACKGROUND_SIZE,
) -> int:
    """
    Resolve SurvSHAP background size (reference-aligned).

    RSF / Extra Survival Trees are capped at ``heavy_cap`` (default 50) so
    ``shap_kernel`` Compute stays lighter. Other models keep the requested size.
    """
    n = max(1, int(n_train_samples))
    cap = max(1, int(heavy_cap))
    try:
        from survival_interpretability import is_heavy_survshap_kernel_model
    except ImportError:
        from .survival_interpretability import is_heavy_survshap_kernel_model  # type: ignore
    if is_heavy_survshap_kernel_model(model_name):
        return min(n, cap)
    return n


# Public alias matching reference naming in tests/docs
_resolve_n_jobs = resolve_survshap_n_jobs


def format_survshap_duration(seconds: float) -> str:
    """Human-readable duration: '< 1 minute', 'N min', or 'Hh Mmin'."""
    if seconds < 60:
        return '< 1 minute'
    total_minutes = round(seconds / 60)
    if total_minutes < 60:
        return f'{total_minutes} min'
    hours, minutes = divmod(total_minutes, 60)
    return f'{hours}h {minutes}min'


_format_duration = format_survshap_duration


def _cache_background_predictions(explainer, function_type: str) -> None:
    """Precompute explainer.predict() on the background set once."""
    background = explainer.data
    precomputed = explainer.predict(background, function_type)
    orig_predict = explainer.predict

    def cached_predict(data, ft):
        if data is background and ft == function_type:
            return precomputed
        return orig_predict(data, ft)

    explainer.predict = cached_predict


def select_survshap_explain_rows(
    X_explain: pd.DataFrame,
    *,
    use_all: bool = False,
    n_patients: Optional[int] = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Select Explain-on rows for SurvSHAP(t).

    Parameters
    ----------
    use_all :
        If True, return all rows.
    n_patients :
        Max rows otherwise: the rows ``shap.sample`` draws, taken by position so
        the split's index labels (patient identity) are kept.
    """
    if X_explain is None or len(X_explain) == 0:
        raise ValueError('X_explain is empty; cannot select SurvSHAP rows.')
    if use_all or n_patients is None or int(n_patients) >= len(X_explain):
        return X_explain.copy()
    from sklearn.utils import shuffle

    n = max(1, min(int(n_patients), len(X_explain)))
    positions = shuffle(np.arange(len(X_explain)), n_samples=n, random_state=int(random_state))
    return X_explain.iloc[positions].copy()


def select_survshap_time_keys(
    shap_matrices: Dict[str, pd.DataFrame],
    target_times: Sequence[float],
) -> List[str]:
    """Return ``'t = ...'`` keys nearest each target clinical horizon."""
    time_keys = sorted(
        [k for k in shap_matrices if str(k).startswith('t = ')],
        key=lambda k: float(str(k).replace('t = ', '')),
    )
    if not time_keys:
        return []
    available = np.asarray([float(k.replace('t = ', '')) for k in time_keys], dtype=float)
    selected: List[str] = []
    for t in target_times:
        key = time_keys[int(np.argmin(np.abs(available - float(t))))]
        if key not in selected:
            selected.append(key)
    return selected


def survshap_matrices_to_risk_arrays(
    shap_matrices: Dict[str, pd.DataFrame],
    *,
    function_type: str = 'sf',
) -> Dict[str, np.ndarray]:
    """
    Convert stored SurvSHAP matrices to risk-oriented arrays.

    Package computes attributions on S(t); negate for sf so positive = higher
    event risk (matches QuadML native plot convention).
    """
    flip = function_type in ('sf', '1-sf')
    out: Dict[str, np.ndarray] = {}
    for key, frame in shap_matrices.items():
        vals = np.asarray(frame.values, dtype=float)
        out[str(key)] = -vals if flip else vals
    return out


def survshap_cache_fingerprint(
    *,
    pkl_path: Optional[str] = None,
    feature_names: Optional[Sequence[str]] = None,
    eval_times: Optional[Sequence[float]] = None,
    explain_split: str = 'test',
    use_all: bool = False,
    n_patients: Optional[int] = None,
    n_train_samples: Optional[int] = None,
    random_state: int = 42,
    model_name: Optional[str] = None,
    calculation_method: Optional[str] = None,
    shap_kernel_nsamples: Optional[int] = None,
    X_explain: Optional[pd.DataFrame] = None,
) -> str:
    """Stable fingerprint string for SurvSHAP cache invalidation (``X_explain``: the
    patients explained, so a different or edited cohort is not served old results)."""
    pkl_mtime = None
    if pkl_path and os.path.isfile(pkl_path):
        try:
            pkl_mtime = os.path.getmtime(pkl_path)
        except OSError:
            pkl_mtime = None
    payload = {
        'schema': SURVSHAP_CACHE_SCHEMA_VERSION,
        'pkl_path': os.path.abspath(pkl_path) if pkl_path else None,
        'pkl_mtime': pkl_mtime,
        'features': list(feature_names or []),
        'eval_times': [float(t) for t in (eval_times or [])],
        'explain_split': str(explain_split or 'test').strip().lower(),
        'use_all': bool(use_all),
        'n_patients': None if use_all else (None if n_patients is None else int(n_patients)),
        'n_train_samples': None if n_train_samples is None else int(n_train_samples),
        'random_state': int(random_state),
        'model_name': model_name,
        # Invalidate caches when switching between kernel and shap_kernel (or future methods).
        'calculation_method': str(calculation_method or 'shap_kernel').strip().lower(),
        # KernelExplainer coalition budget (depends on the number of features).
        'shap_kernel_nsamples': int(
            survshap_coalition_budget(len(list(feature_names or [])))
            if shap_kernel_nsamples is None
            else shap_kernel_nsamples
        ),
    }
    if X_explain is not None:
        frame = pd.DataFrame(X_explain)
        payload['data_shape'] = list(frame.shape)
        payload['data_hash'] = hashlib.sha256(
            pd.util.hash_pandas_object(frame, index=True).values.tobytes()
            + json.dumps([str(c) for c in frame.columns]).encode('utf-8')
        ).hexdigest()
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


def save_survshap_cache(
    out_path: str,
    *,
    shap_matrices: Dict[str, pd.DataFrame],
    feature_matrix: pd.DataFrame,
    baseline_function: Any = None,
    unscaled_feature_matrix: Optional[pd.DataFrame] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save SurvSHAP matrices (reference pickle schema) and optional JSON meta sidecar.

    Returns the pickle path written.
    """
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = {
        'shap_values': shap_matrices,
        'feature_values': feature_matrix,
        'unscaled_feature_values': unscaled_feature_matrix,
        'baseline_function': baseline_function,
        'schema_version': SURVSHAP_CACHE_SCHEMA_VERSION,
    }
    with open(out_path, 'wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    if meta is not None:
        meta_path = os.path.splitext(out_path)[0] + '.meta.json'
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, sort_keys=True)
    return out_path


def load_survshap_cache(in_path: str) -> Dict[str, Any]:
    """Load SurvSHAP pickle written by :func:`save_survshap_cache` / reference schema."""
    with open(in_path, 'rb') as f:
        data = pickle.load(f)
    return {
        'shap_matrices': data['shap_values'],
        'feature_matrix': data['feature_values'],
        'unscaled_feature_matrix': data.get('unscaled_feature_values'),
        'baseline_function': data.get('baseline_function'),
        'schema_version': data.get('schema_version'),
    }


def sanitize_survshap_cache_token(text: str, *, fallback: str = 'pipeline') -> str:
    """Filesystem-safe token for SurvSHAP cache filenames."""
    raw = str(text or '').strip() or fallback
    cleaned = re.sub(r'[^\w.\-]+', '_', raw, flags=re.UNICODE)
    cleaned = cleaned.strip('._') or fallback
    return cleaned[:120]


def normalize_survshap_explain_split(explain_split: Optional[str] = None) -> str:
    """Map UI split labels to train / test / external."""
    split = str(explain_split or 'test').strip().lower()
    if split.startswith('train'):
        return 'train'
    if split.startswith('external'):
        return 'external'
    return 'test'


def combo_stem_from_pkl_path(pkl_path: Optional[str], *, fallback: str = 'pipeline') -> str:
    """Combo stem from a model .pkl basename when no pipeline picker stem is available."""
    if not pkl_path:
        return fallback
    stem = os.path.splitext(os.path.basename(str(pkl_path)))[0]
    return sanitize_survshap_cache_token(stem, fallback=fallback)


def survshap_user_archive_filename(combo_stem: str, explain_split: str = 'test') -> str:
    """Default Save/Load name: ``{combo_stem}_SurvSHAP_{split}.npz``."""
    stem = sanitize_survshap_cache_token(combo_stem)
    split = normalize_survshap_explain_split(explain_split)
    return f'{stem}_SurvSHAP_{split}.npz'


def ensure_survshap_npz_path(path: str) -> str:
    """Absolute path, appending ``.npz`` when the user omitted the extension."""
    raw = os.path.abspath(str(path or '').strip())
    if not raw.lower().endswith('.npz'):
        raw = raw + '.npz'
    return raw


def survshap_archive_name_matches(
    path: str,
    combo_stem: str,
    explain_split: str = 'test',
) -> bool:
    """True when the archive basename equals the expected combo filename."""
    expected = survshap_user_archive_filename(combo_stem, explain_split).lower()
    actual = os.path.basename(str(path or '')).lower()
    return actual == expected


def survshap_archive_rows_match(
    feature_matrix: Optional[pd.DataFrame],
    X_current: Optional[pd.DataFrame],
) -> Tuple[bool, str]:
    """Whether archived SurvSHAP rows are the current split's rows: same columns,
    every archived row label present, same model-space values (old archives too)."""
    if feature_matrix is None or X_current is None:
        return True, ''
    arch = pd.DataFrame(feature_matrix)
    cur = pd.DataFrame(X_current)
    arch_cols = [str(c) for c in arch.columns]
    cur_cols = {str(c): c for c in cur.columns}
    missing_cols = [c for c in arch_cols if c not in cur_cols]
    if missing_cols:
        return False, f'{len(missing_cols)} archived feature(s) not in the current data, e.g. {missing_cols[:3]}'
    cur_by_label = {str(label): i for i, label in enumerate(cur.index)}
    missing_rows = [str(r) for r in arch.index if str(r) not in cur_by_label]
    if missing_rows:
        return False, f'{len(missing_rows)} archived patient row(s) not in the current split'
    positions = [cur_by_label[str(r)] for r in arch.index]
    cur_vals = cur.iloc[positions][[cur_cols[c] for c in arch_cols]].to_numpy(dtype=float)
    if not np.allclose(arch.to_numpy(dtype=float), cur_vals, rtol=1e-6, atol=1e-9, equal_nan=True):
        return False, 'archived feature values differ from the current split'
    return True, ''


def survshap_archive_identity(
    path: str,
    meta: Optional[Dict[str, Any]],
    combo_stem: str,
    explain_split: str = 'test',
) -> Dict[str, Any]:
    """Compare a loaded archive to the current File Upload combo + split."""
    expected_stem = sanitize_survshap_cache_token(combo_stem)
    expected_split = normalize_survshap_explain_split(explain_split)
    expected_filename = survshap_user_archive_filename(expected_stem, expected_split)
    selected_filename = os.path.basename(str(path or ''))
    filename_matches = selected_filename.lower() == expected_filename.lower()
    archive_stem = None
    archive_split = None
    meta_matches = True
    if isinstance(meta, dict):
        raw_stem = meta.get('combo_stem')
        if raw_stem:
            archive_stem = sanitize_survshap_cache_token(str(raw_stem))
            meta_matches = archive_stem.lower() == expected_stem.lower()
        raw_split = meta.get('explain_split')
        if raw_split:
            archive_split = normalize_survshap_explain_split(str(raw_split))
            meta_matches = meta_matches and archive_split == expected_split
    return {
        'filename_matches': bool(filename_matches),
        'meta_matches': bool(meta_matches),
        'matches': bool(filename_matches and meta_matches),
        'expected_filename': expected_filename,
        'selected_filename': selected_filename,
        'expected_stem': expected_stem,
        'expected_split': expected_split,
        'archive_stem': archive_stem,
        'archive_split': archive_split,
    }


def _survshap_json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _encode_survshap_meta_uint8(meta: Dict[str, Any]) -> np.ndarray:
    blob = json.dumps(
        meta,
        sort_keys=True,
        separators=(',', ':'),
        default=_survshap_json_default,
    ).encode('utf-8')
    return np.frombuffer(blob, dtype=np.uint8).copy()


def _decode_survshap_meta_uint8(arr: np.ndarray) -> Dict[str, Any]:
    data = json.loads(np.asarray(arr, dtype=np.uint8).tobytes().decode('utf-8'))
    if not isinstance(data, dict):
        raise ValueError('SurvSHAP NPZ meta_json must be a JSON object.')
    return data


def _survshap_index_to_array(index) -> Tuple[np.ndarray, str]:
    values = list(index)
    if not values:
        return np.asarray([], dtype=np.int64), 'int'
    ints: List[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            return np.asarray([str(v) for v in values], dtype='U'), 'str'
        if isinstance(value, (int, np.integer)):
            ints.append(int(value))
            continue
        return np.asarray([str(v) for v in values], dtype='U'), 'str'
    return np.asarray(ints, dtype=np.int64), 'int'


def _survshap_array_to_index(arr: np.ndarray, kind: str) -> pd.Index:
    if str(kind or '') == 'int':
        return pd.Index(np.asarray(arr, dtype=np.int64))
    return pd.Index([str(v) for v in np.asarray(arr).tolist()])


def save_survshap_npz(
    out_path: str,
    *,
    shap_matrices: Dict[str, pd.DataFrame],
    feature_matrix: pd.DataFrame,
    baseline_function: Any = None,
    unscaled_feature_matrix: Optional[pd.DataFrame] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save SurvSHAP matrices as one compressed ``.npz`` with JSON metadata inside.

    Load with ``allow_pickle=False``. Does not write a sidecar ``.json``.
    """
    if not shap_matrices:
        raise ValueError('No SurvSHAP matrices to save.')
    if feature_matrix is None:
        raise ValueError('feature_matrix is required.')
    out_path = ensure_survshap_npz_path(out_path)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    feat = pd.DataFrame(feature_matrix)
    n_rows, n_cols = int(feat.shape[0]), int(feat.shape[1])
    row_index, index_kind = _survshap_index_to_array(feat.index)
    col_names = np.asarray([str(c) for c in list(feat.columns)], dtype='U')
    matrix_keys = [str(k) for k in shap_matrices.keys()]
    arrays: Dict[str, np.ndarray] = {
        'feature_values': np.asarray(feat.values, dtype=np.float64),
        'row_index': row_index,
        'col_names': col_names,
    }
    for i, key in enumerate(matrix_keys):
        frame = pd.DataFrame(shap_matrices[key])
        values = np.asarray(frame.values, dtype=np.float64)
        if values.shape != (n_rows, n_cols):
            raise ValueError(
                f'SurvSHAP matrix {key!r} has shape {values.shape}, '
                f'expected {(n_rows, n_cols)}.',
            )
        arrays[f'shap_{i}'] = values
    if unscaled_feature_matrix is not None:
        unscaled = pd.DataFrame(unscaled_feature_matrix)
        unscaled_vals = np.asarray(unscaled.values, dtype=np.float64)
        if unscaled_vals.shape != (n_rows, n_cols):
            raise ValueError(
                f'unscaled_feature_matrix has shape {unscaled_vals.shape}, '
                f'expected {(n_rows, n_cols)}.',
            )
        arrays['unscaled_values'] = unscaled_vals
    if baseline_function is not None:
        arrays['baseline'] = np.asarray(baseline_function, dtype=np.float64).reshape(-1)

    payload_meta: Dict[str, Any] = dict(meta or {})
    combo_stem = payload_meta.get('combo_stem')
    explain_split = payload_meta.get('explain_split', 'test')
    if combo_stem and not payload_meta.get('expected_filename'):
        payload_meta['expected_filename'] = survshap_user_archive_filename(
            str(combo_stem), str(explain_split),
        )
    payload_meta.update({
        'schema_version': SURVSHAP_NPZ_SCHEMA_VERSION,
        'matrix_keys': matrix_keys,
        'n_explained': n_rows,
        'n_features': n_cols,
        'index_kind': index_kind,
        'has_unscaled': unscaled_feature_matrix is not None,
        'has_baseline': baseline_function is not None,
    })
    arrays['meta_json'] = _encode_survshap_meta_uint8(payload_meta)
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_survshap_npz(in_path: str) -> Dict[str, Any]:
    """Load a user SurvSHAP archive written by :func:`save_survshap_npz`."""
    path = os.path.abspath(str(in_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f'SurvSHAP archive not found: {path}')
    with np.load(path, allow_pickle=False) as loaded:
        names = set(loaded.files)
        if 'meta_json' not in names:
            raise ValueError('Not a QuadML SurvSHAP archive (missing meta_json).')
        if 'shap_0' not in names or 'feature_values' not in names:
            raise ValueError('Not a QuadML SurvSHAP archive (missing shap_0 / feature_values).')
        meta = _decode_survshap_meta_uint8(loaded['meta_json'])
        matrix_keys = [str(k) for k in (meta.get('matrix_keys') or [])]
        if not matrix_keys:
            raise ValueError('SurvSHAP NPZ meta_json is missing matrix_keys.')
        col_names = [str(c) for c in np.asarray(loaded['col_names']).tolist()]
        row_index = _survshap_array_to_index(
            loaded['row_index'],
            str(meta.get('index_kind') or 'str'),
        )
        feature_matrix = pd.DataFrame(
            np.asarray(loaded['feature_values'], dtype=float),
            index=row_index,
            columns=col_names,
        )
        unscaled = None
        if 'unscaled_values' in names:
            unscaled = pd.DataFrame(
                np.asarray(loaded['unscaled_values'], dtype=float),
                index=row_index,
                columns=col_names,
            )
        baseline = None
        if 'baseline' in names:
            baseline = np.asarray(loaded['baseline'], dtype=float).reshape(-1)
        shap_matrices: Dict[str, pd.DataFrame] = {}
        for i, key in enumerate(matrix_keys):
            arr_name = f'shap_{i}'
            if arr_name not in names:
                raise ValueError(
                    f'SurvSHAP NPZ missing array {arr_name} for key {key!r}.',
                )
            shap_matrices[key] = pd.DataFrame(
                np.asarray(loaded[arr_name], dtype=float),
                index=row_index,
                columns=col_names,
            )
    return {
        'shap_matrices': shap_matrices,
        'feature_matrix': feature_matrix,
        'unscaled_feature_matrix': unscaled,
        'baseline_function': baseline,
        'schema_version': meta.get('schema_version'),
        'meta': meta,
        'cache_path': path,
    }


def survshap_cache_directory(results_root: str) -> str:
    """``{results_root}/Interpretability/SurvSHAP``."""
    return os.path.join(os.path.abspath(str(results_root)), 'Interpretability', 'SurvSHAP')


def resolve_survshap_cache_paths(
    results_root: str,
    pipeline_stem: str,
    explain_split: str = 'test',
) -> Tuple[str, str]:
    """
    Return ``(pickle_path, meta_json_path)`` under the results folder.

    Pattern (reference-compatible pickle + QuadML sidecar meta):
    ``Interpretability/SurvSHAP/survshap_{stem}_{split}.pkl``
    """
    split = str(explain_split or 'test').strip().lower()
    if split.startswith('train'):
        split = 'train'
    elif split.startswith('external'):
        split = 'external'
    else:
        split = 'test'
    stem = sanitize_survshap_cache_token(pipeline_stem)
    directory = survshap_cache_directory(results_root)
    base = f'survshap_{stem}_{split}'
    return (
        os.path.join(directory, f'{base}.pkl'),
        os.path.join(directory, f'{base}.meta.json'),
    )


def read_survshap_cache_meta(meta_path: str) -> Optional[Dict[str, Any]]:
    if not meta_path or not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def try_load_survshap_session_cache(
    results_root: Optional[str],
    pipeline_stem: str,
    explain_split: str,
    *,
    fingerprint: str,
) -> Optional[Dict[str, Any]]:
    """
    Load SurvSHAP cache when pickle + meta exist and ``meta['fingerprint']`` matches.

    Returns the :func:`load_survshap_cache` dict plus ``cache_path`` / ``fingerprint``,
    or ``None`` when missing/stale.
    """
    if not results_root or not str(results_root).strip():
        return None
    pkl_path, meta_path = resolve_survshap_cache_paths(
        results_root, pipeline_stem, explain_split,
    )
    if not os.path.isfile(pkl_path):
        return None
    meta = read_survshap_cache_meta(meta_path)
    if not meta:
        return None
    if str(meta.get('fingerprint') or '') != str(fingerprint or ''):
        return None
    try:
        data = load_survshap_cache(pkl_path)
    except Exception as exc:
        logger.warning('Failed to load SurvSHAP cache %s: %s', pkl_path, exc)
        return None
    data['cache_path'] = pkl_path
    data['meta_path'] = meta_path
    data['fingerprint'] = fingerprint
    data['meta'] = meta
    return data


def persist_survshap_session_cache(
    results_root: str,
    pipeline_stem: str,
    explain_split: str,
    *,
    shap_matrices: Dict[str, pd.DataFrame],
    feature_matrix: pd.DataFrame,
    baseline_function: Any = None,
    unscaled_feature_matrix: Optional[pd.DataFrame] = None,
    fingerprint: str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Save reference-schema pickle + fingerprint meta under the results folder."""
    pkl_path, _meta_path = resolve_survshap_cache_paths(
        results_root, pipeline_stem, explain_split,
    )
    meta: Dict[str, Any] = {
        'schema_version': SURVSHAP_CACHE_SCHEMA_VERSION,
        'fingerprint': str(fingerprint),
        'pipeline_stem': pipeline_stem,
        'explain_split': explain_split,
        'n_explained': int(len(feature_matrix)) if feature_matrix is not None else 0,
        'n_features': int(feature_matrix.shape[1]) if feature_matrix is not None else 0,
        'matrix_keys': sorted(str(k) for k in (shap_matrices or {}).keys()),
    }
    if extra_meta:
        meta.update(extra_meta)
    return save_survshap_cache(
        pkl_path,
        shap_matrices=shap_matrices,
        feature_matrix=feature_matrix,
        baseline_function=baseline_function,
        unscaled_feature_matrix=unscaled_feature_matrix,
        meta=meta,
    )


def survshap_matrices_to_by_horizon(
    shap_matrices: Dict[str, pd.DataFrame],
    eval_times: Optional[Sequence[float]],
    *,
    function_type: str = 'sf',
    feature_names: Optional[Sequence[str]] = None,
) -> Dict[float, Any]:
    """
    Bridge native SurvSHAP matrices to legacy ``survshap_by_horizon`` for existing plots.

    Uses risk-oriented values (positive = higher event risk for ``sf``).
    """
    times = np.asarray(eval_times if eval_times is not None else [], dtype=float).ravel()
    if len(times) == 0:
        # Fall back to every time key present.
        time_keys = sorted(
            [k for k in shap_matrices if str(k).startswith('t = ')],
            key=lambda k: float(str(k).replace('t = ', '')),
        )
    else:
        time_keys = select_survshap_time_keys(shap_matrices, times)
    risk = survshap_matrices_to_risk_arrays(shap_matrices, function_type=function_type)
    names = list(feature_names) if feature_names is not None else None
    by_horizon: Dict[float, Any] = {}
    try:
        import shap
    except ImportError:
        shap = None
    for key in time_keys:
        if key not in risk:
            continue
        t = float(str(key).replace('t = ', ''))
        vals = np.asarray(risk[key], dtype=float)
        cols = names or (
            list(shap_matrices[key].columns)
            if key in shap_matrices else [f'f{i}' for i in range(vals.shape[-1])]
        )
        if shap is not None:
            by_horizon[t] = shap.Explanation(
                values=vals,
                data=None,
                feature_names=list(cols),
            )
        else:
            by_horizon[t] = type('SurvSHAPHorizon', (), {
                'values': vals,
                'feature_names': list(cols),
                'data': None,
            })()
    return by_horizon


def apply_survshap_cache_to_interpret(
    interpret: Any,
    cache_data: Dict[str, Any],
    *,
    explain_split: str,
    eval_times: Optional[Sequence[float]] = None,
) -> None:
    """Attach loaded SurvSHAP cache fields onto an Interpret session object."""
    matrices = cache_data['shap_matrices']
    feature_matrix = cache_data['feature_matrix']
    interpret.survshap_matrices = matrices
    interpret.survshap_feature_matrix = feature_matrix
    interpret.survshap_baseline_function = cache_data.get('baseline_function')
    unscaled = cache_data.get('unscaled_feature_matrix')
    interpret.survshap_X_explain = feature_matrix
    if unscaled is not None:
        interpret.survshap_X_display = unscaled
        interpret.unscaled_feature_matrix = unscaled
    interpret.survshap_explain_split = explain_split
    interpret.survshap_cache_path = cache_data.get('cache_path')
    interpret.survshap_cache_fingerprint = cache_data.get('fingerprint')
    times = eval_times
    if times is None:
        times = getattr(interpret, 'eval_times', None)
    try:
        interpret.survshap_by_horizon = survshap_matrices_to_by_horizon(
            matrices,
            times,
            function_type='sf',
            feature_names=list(feature_matrix.columns),
        )
    except Exception as exc:
        logger.debug('Could not bridge SurvSHAP cache to by_horizon: %s', exc)
        interpret.survshap_by_horizon = getattr(interpret, 'survshap_by_horizon', None)


def resolve_survshap_results_root(*candidates: Optional[str]) -> Optional[str]:
    """First existing directory among candidates (output_dir / results root)."""
    for raw in candidates:
        if not raw:
            continue
        path = os.path.abspath(str(raw).strip())
        if path and os.path.isdir(path):
            return path
    # Also accept a non-existing but parent-existing path so first save can create subdirs.
    for raw in candidates:
        if not raw:
            continue
        path = os.path.abspath(str(raw).strip())
        parent = os.path.dirname(path)
        if path and parent and os.path.isdir(parent):
            return path
    return None


def _unwrap_estimator(model: Any) -> Any:
    """Return the fitted survival estimator for SurvivalModelExplainer."""
    if model is None:
        raise ValueError('model is required for SurvSHAP.')
    if hasattr(model, 'estimator') and getattr(model, 'estimator', None) is not None:
        # SurvivalExplainableModel
        return model.estimator
    if hasattr(model, 'named_steps') and 'survival_model' in getattr(model, 'named_steps', {}):
        return model.named_steps['survival_model']
    return model


def _build_structured_y(
    duration_train: Sequence[float],
    event_train: Sequence[int],
) -> np.ndarray:
    from sksurv.util import Surv

    duration_arr = np.asarray(duration_train, dtype=float).ravel()
    event_arr = np.asarray(event_train, dtype=int).ravel().astype(bool)
    return Surv.from_arrays(event=event_arr, time=duration_arr)


def _as_survshap_feature_frame(X: Any, feature_names: Sequence[str]) -> pd.DataFrame:
    """Normalize KernelExplainer / survshap inputs to a named DataFrame."""
    names = list(feature_names)
    if isinstance(X, pd.DataFrame):
        if list(X.columns) == names:
            return X
        if X.shape[1] == len(names):
            return pd.DataFrame(np.asarray(X, dtype=float), columns=names, index=X.index)
        return X
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return pd.DataFrame(arr, columns=names)


def _attach_curve_predictors(
    explainer_kwargs: Dict[str, Any],
    estimator: Any,
    feature_names: List[str],
    event_times: np.ndarray,
    function_type: str,
) -> Tuple[Dict[str, Any], Callable[[Any], np.ndarray]]:
    """
    Inject StepFunction predictors for QuadML SurvivalEstimator wrappers.

    Also returns a matrix predictor ``(X) -> (n_rows, n_times)`` used by the
    Survival-owned ``shap_kernel`` fast path (avoids StepFunction objects per coalition).
    """
    from sksurv.functions import StepFunction

    try:
        from survival_interpretability import (
            predict_cumulative_hazard_matrix,
            predict_survival_curve_matrix,
        )
    except ImportError:
        from .survival_interpretability import (  # type: ignore
            predict_cumulative_hazard_matrix,
            predict_survival_curve_matrix,
        )

    times = np.asarray(event_times, dtype=float).ravel()
    # sksurv accepts ndarray; skip a DataFrame copy on every KernelExplainer batch.
    use_raw_array = bool(getattr(estimator, '_sksurv_mode', False))

    def _predict_curve_matrix(X) -> np.ndarray:
        pred_X = X if use_raw_array else _as_survshap_feature_frame(X, feature_names)
        if function_type == 'sf':
            curves = predict_survival_curve_matrix(estimator, pred_X, times)
        else:
            curves = predict_cumulative_hazard_matrix(estimator, pred_X, times)
        return np.asarray(curves, dtype=float)

    def _predict_step_functions(model, X):
        # Prefer the bound estimator (pipeline step); model arg may be opaque.
        _ = model
        curves = _predict_curve_matrix(X)
        return np.array(
            [StepFunction(x=times, y=np.asarray(row, dtype=float)) for row in curves],
            dtype=object,
        )

    if function_type == 'sf':
        explainer_kwargs['predict_survival_function'] = _predict_step_functions
    else:
        explainer_kwargs['predict_cumulative_hazard_function'] = _predict_step_functions
    return explainer_kwargs, _predict_curve_matrix


def bind_quadml_curve_matrix_to_explainer(
    explainer: Any,
    matrix_fn: Callable[[Any], np.ndarray],
    eval_times: Sequence[float],
) -> None:
    """Attach matrix curve predictor used by the patched ``shap_kernel_explainer``."""
    times = np.asarray(eval_times, dtype=float).ravel()
    explainer._quadml_eval_times = times
    try:
        explainer._quadml_bg_curve_matrix = np.asarray(matrix_fn(explainer.data), dtype=float)
    except Exception:
        explainer._quadml_bg_curve_matrix = None

    bg_ref = explainer.data
    n_bg = int(len(bg_ref)) if bg_ref is not None else 0
    n_feat = int(getattr(bg_ref, 'shape', (0, 0))[1]) if bg_ref is not None else 0

    def _cached_matrix(X) -> np.ndarray:
        bg_mat = getattr(explainer, '_quadml_bg_curve_matrix', None)
        if bg_mat is None:
            return np.asarray(matrix_fn(X), dtype=float)
        if X is bg_ref:
            return bg_mat
        # shap.KernelExplainer.__init__ converts the background DataFrame to a
        # new ndarray and predicts it for E[f(x)]. Identity misses; coalitions
        # are nsamples x n_bg rows, so (n_bg, n_feat) with n_bg>=2 is that call.
        if n_bg >= 2 and n_feat > 0:
            arr = X if isinstance(X, np.ndarray) else getattr(X, 'values', None)
            if arr is None:
                arr = np.asarray(X)
            if getattr(arr, 'ndim', 0) == 2 and arr.shape == (n_bg, n_feat):
                return bg_mat
        return np.asarray(matrix_fn(X), dtype=float)

    explainer._quadml_predict_curve_matrix = _cached_matrix


class SurvivalSHAPExplainer:
    """
    Native SurvSHAP(t) explainer for QuadML Survival Interpretability.

    Parameters mirror the reference SurvivalSHAPExplainer, with QuadML adapters
    for ``SurvivalExplainableModel`` / pipeline estimators and duration/event arrays.
    """

    def __init__(
        self,
        model: Any,
        x_train: pd.DataFrame,
        y_train: Optional[np.ndarray] = None,
        eval_times: Optional[Sequence[float]] = None,
        *,
        duration_train: Optional[Sequence[float]] = None,
        event_train: Optional[Sequence[int]] = None,
        n_train_samples: int = 100,
        calculation_method: Optional[str] = None,
        aggregation_method: str = 'integral',
        function_type: str = 'sf',
        n_jobs: int = 10,
        random_state: int = 42,
        max_shap_value_inputs: Optional[int] = 60,
        attach_curve_predictors: bool = True,
    ):
        import shap
        from survshap import SurvivalModelExplainer

        # shap>=0.45 multi-output layout can crash survshap's shap_kernel path;
        # matrix predict patch speeds RSF/EST coalition calls.
        install_survshap_shap_kernel_patches()

        if not isinstance(x_train, pd.DataFrame):
            raise TypeError('x_train must be a pandas DataFrame.')
        if y_train is None:
            if duration_train is None or event_train is None:
                raise ValueError('Provide y_train or both duration_train and event_train.')
            y_train = _build_structured_y(duration_train, event_train)
        y_train = np.asarray(y_train)
        if len(y_train) != len(x_train):
            raise ValueError(
                f'y_train length ({len(y_train)}) must match x_train rows ({len(x_train)}).',
            )

        times = np.asarray(
            eval_times if eval_times is not None else [],
            dtype=float,
        ).ravel()
        if len(times) < 2:
            raise ValueError('eval_times must contain at least two positive horizons.')

        estimator = _unwrap_estimator(model)
        try:
            from survival_interpretability import (
                survival_model_supports_survshap,
                survshap_missing_survival_function_message,
            )
        except ImportError:
            from .survival_interpretability import (  # type: ignore
                survival_model_supports_survshap,
                survshap_missing_survival_function_message,
            )
        if not survival_model_supports_survshap(getattr(estimator, 'model_name', None), estimator):
            raise ValueError(
                survshap_missing_survival_function_message(getattr(estimator, 'model_name', None)),
            )
        if getattr(estimator, 'n_jobs', None) not in (None, 1):
            estimator = copy.copy(estimator)
            estimator.n_jobs = 1
        self.model = estimator

        pickle_bytes = self._pickle_bytes = _pickled_size(estimator)
        requested_n_jobs = (
            min(int(n_jobs), os.cpu_count() or int(n_jobs))
            if n_jobs and int(n_jobs) > 0
            else (os.cpu_count() or 1)
        )
        self.n_jobs = resolve_survshap_n_jobs(n_jobs, pickle_bytes)
        model_name = getattr(estimator, 'model_name', None)
        requested_bg = max(1, int(n_train_samples))
        # Reference-style: RSF/EST start at <=50 background (faster shap_kernel).
        n_bg = resolve_survshap_n_train_samples(model_name, requested_bg)
        if n_bg < requested_bg:
            logger.info(
                '%s: SurvSHAP background capped to %s (requested %s).',
                model_name or 'Heavy survival model',
                n_bg,
                requested_bg,
            )
        if self.n_jobs < requested_n_jobs:
            n_bg = min(n_bg, _REDUCED_BACKGROUND_SIZE)
            logger.info(
                'Model pickles to %.0f MB — capping SurvSHAP workers to %s (from %s); '
                'background sample reduced to %s.',
                pickle_bytes / 1e6,
                self.n_jobs,
                requested_n_jobs,
                n_bg,
            )

        n_bg = max(1, min(n_bg, len(x_train)))
        idx = shap.sample(x_train, n_bg, random_state=int(random_state)).index
        self.x_train = x_train.loc[idx]
        # Structured Surv arrays support fancy indexing with Index labels.
        try:
            self.y_train = y_train[idx]
        except Exception:
            pos = x_train.index.get_indexer(idx)
            self.y_train = y_train[pos]

        self.eval_times = times
        # Reference default: shap.KernelExplainer via survshap ('shap_kernel').
        self.calc_method = calculation_method or 'shap_kernel'
        self.agg_method = aggregation_method
        self.function_type = function_type
        self.random_state = int(random_state)
        self.max_shap_value_inputs = max_shap_value_inputs
        self.n_train_samples_used = int(len(self.x_train))

        feature_names = list(x_train.columns)
        explainer_kwargs: Dict[str, Any] = {}
        matrix_fn: Optional[Callable[[Any], np.ndarray]] = None
        if attach_curve_predictors:
            explainer_kwargs, matrix_fn = _attach_curve_predictors(
                explainer_kwargs, estimator, feature_names, times, function_type,
            )

        self.explainer = SurvivalModelExplainer(
            model=self.model,
            data=self.x_train,
            y=self.y_train,
            **explainer_kwargs,
        )
        if matrix_fn is not None:
            bind_quadml_curve_matrix_to_explainer(self.explainer, matrix_fn, times)
        else:
            # Stock shap_kernel still calls explainer.predict(background) per patient.
            # Matrix path already caches _quadml_bg_curve_matrix; skip the leftover
            # StepFunction rebuild of the same background curves.
            try:
                _cache_background_predictions(self.explainer, self.function_type)
            except Exception as exc:
                logger.debug('Background prediction cache skipped: %s', exc)

        # Keep original column order for QuadML plot alignment (reference sorts names).
        self.features = list(feature_names)
        self._active_parallel = None
        self.shap_matrices: Optional[Dict[str, pd.DataFrame]] = None
        self.feature_matrix: Optional[pd.DataFrame] = None
        self.unscaled_feature_matrix: Optional[pd.DataFrame] = None
        self.baseline_function = None

    def __getstate__(self):
        # joblib/loky pickles this explainer for each patient task. Never include
        # the live Parallel handle: it is not picklable and triggers:
        # "Could not pickle the task to send it to the workers."
        state = self.__dict__.copy()
        state['_active_parallel'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._active_parallel = None
        # loky workers unpickle this object in a fresh process; reinstall
        # Survival-owned shap_kernel patches (orientation + coalition budget).
        try:
            install_survshap_shap_kernel_patches()
        except Exception:
            pass

    def explain_single(self, obs, columns, patient_id=None):
        """Compute SurvSHAP for a single observation."""
        from survshap import PredictSurvSHAP

        # Must run in every loky worker process (patches are not pickled).
        # Fixes FS=None crashes: Shape of passed values is (n_times, n_features),
        # indices imply (n_times, n_times) when n_features != n_times.
        install_survshap_shap_kernel_patches()

        seed = (
            self.random_state
            if patient_id is None
            else hash((self.random_state, patient_id)) & 0xFFFFFFFF
        )
        _tls.rng = np.random.RandomState(seed)
        xx = pd.DataFrame([obs], columns=columns)
        kwargs: Dict[str, Any] = dict(
            calculation_method=self.calc_method,
            aggregation_method=self.agg_method,
            function_type=self.function_type,
            random_state=self.random_state,
        )
        # max_shap_value_inputs applies only to survshap's own 'kernel' path.
        if self.calc_method == 'kernel' and self.max_shap_value_inputs is not None:
            kwargs['max_shap_value_inputs'] = int(self.max_shap_value_inputs)
        survshap = PredictSurvSHAP(**kwargs)
        survshap.fit(
            explainer=self.explainer,
            new_observation=xx,
            timestamps=self.eval_times,
        )
        sorted_res = survshap.result.sort_values('variable_name')
        time_cols = [c for c in sorted_res.columns if str(c).startswith('t = ')]
        # Reorder to self.features column order for stable matrices.
        name_to_pos = {str(n): i for i, n in enumerate(sorted_res['variable_name'].tolist())}
        order = [name_to_pos[str(f)] for f in self.features if str(f) in name_to_pos]
        shap_rows = {
            'aggregated': sorted_res['aggregated_change'].values[order],
        }
        for col in time_cols:
            shap_rows[col] = sorted_res[col].values[order]
        feat_row = sorted_res['variable_value'].values[order]
        return shap_rows, feat_row, survshap.baseline_function

    def _explain_single_isolated(self, obs, columns, patient_id):
        with _thread_local_numpy_random():
            return self.explain_single(obs, columns, patient_id)

    def abort_parallel(self) -> None:
        """Abort the in-flight joblib Parallel and kill this process's loky workers."""
        parallel = getattr(self, '_active_parallel', None)
        if parallel is not None:
            try:
                backend = getattr(parallel, '_backend', None)
                if backend is not None and hasattr(backend, 'abort_everything'):
                    backend.abort_everything(ensure_ready=False)
            except Exception:
                pass
            try:
                # Older/newer joblib: best-effort interrupt flag.
                if hasattr(parallel, '_aborting'):
                    parallel._aborting = True
            except Exception:
                pass
        shutdown_survshap_loky_workers()

    def _raise_if_cancelled(self, cancel_check: Optional[Callable[[], bool]]) -> None:
        if cancel_check is not None and bool(cancel_check()):
            self.abort_parallel()
            raise SurvSHAPCancelled('SurvSHAP(t) Compute stopped by user.')

    def _iter_parallel_results(self, x_chunk: pd.DataFrame):
        """Yield per-patient SurvSHAP results from one loky Parallel.

        One Parallel per batch pickles the fitted model to workers once;
        ``return_as='generator'`` lets Stop Computing and the progress bar land
        between patients. Frozen Windows builds must point SurvSHAP loky at
        ``QuadML.exe`` (``configure_frozen_survshap_loky_executable``) before
        Parallel, since ``QuadML_Worker.exe`` hard-crashes during SurvSHAP compute;
        the GUI entry handles ``--multiprocessing-fork`` without opening Qt.
        """
        from joblib import Parallel, delayed

        # SurvSHAP-only: use QuadML.exe + parent_pid patch (not Worker.exe).
        try:
            from shared.search.parallel_config import configure_frozen_survshap_loky_executable
            configure_frozen_survshap_loky_executable()
        except Exception:
            pass

        columns = x_chunk.columns
        tasks = (
            delayed(self._explain_single_isolated)(obs, columns, patient_id)
            for obs, patient_id in zip(x_chunk.values, x_chunk.index)
        )
        # Frozen-macOS serial policy lives in shared.app.mac_modifications.
        # Other platforms keep requested n_jobs; backend stays loky on all OSes.
        from shared.app.mac_modifications import mac_survshap_effective_n_jobs
        n_jobs = mac_survshap_effective_n_jobs(self.n_jobs)
        kw: Dict[str, Any] = dict(
            n_jobs=n_jobs,
            backend='loky',
            max_nbytes=None,
            verbose=0,
        )
        try:
            parallel = Parallel(return_as='generator', **kw)
        except TypeError:
            parallel = Parallel(**kw)
        self._active_parallel = parallel
        try:
            yielded = parallel(tasks)
            if yielded is None:
                return
            for result in yielded:
                yield result
        finally:
            if getattr(self, '_active_parallel', None) is parallel:
                self._active_parallel = None

    def _run_parallel_chunk(self, x_chunk: pd.DataFrame):
        return list(self._iter_parallel_results(x_chunk))

    def _run_batch(
        self,
        x_test: pd.DataFrame,
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        progress_base: int = 0,
        progress_total: Optional[int] = None,
    ):
        if x_test is None or len(x_test) == 0:
            raise ValueError('x_test is empty.')
        self._raise_if_cancelled(cancel_check)

        n_rows = int(len(x_test))
        grand_total = int(progress_total) if progress_total is not None else n_rows
        grand_total = max(grand_total, 1)
        base = max(0, int(progress_base or 0))
        all_results = []
        try:
            for result in self._iter_parallel_results(x_test):
                all_results.append(result)
                done_in_batch = len(all_results)
                if progress_callback is not None:
                    try:
                        progress_callback(min(grand_total, base + done_in_batch), grand_total)
                    except Exception:
                        pass
                # Check after each completed patient so Stop does not wait
                # for another full worker-wave pickle/submit cycle.
                self._raise_if_cancelled(cancel_check)
        except SurvSHAPCancelled:
            raise
        except Exception:
            # loky abort often surfaces as a generic joblib/BrokenProcessPool error.
            if cancel_check is not None and bool(cancel_check()):
                raise SurvSHAPCancelled('SurvSHAP(t) Compute stopped by user.') from None
            raise

        self._raise_if_cancelled(cancel_check)
        shap_rows_example, _, baseline_function = all_results[0]
        keys = list(shap_rows_example.keys())
        df_shaps = {
            k: pd.DataFrame(0.0, index=x_test.index, columns=self.features)
            for k in keys
        }
        df_feat = pd.DataFrame(0.0, index=x_test.index, columns=self.features)
        for i, (shap_rows, feat_row, _) in enumerate(all_results):
            for k in keys:
                df_shaps[k].iloc[i] = shap_rows[k]
            df_feat.iloc[i] = feat_row
        return df_shaps, df_feat, baseline_function

    def _rebuild_explainer(self) -> None:
        from survshap import SurvivalModelExplainer

        feature_names = list(self.features)
        explainer_kwargs: Dict[str, Any] = {}
        explainer_kwargs, matrix_fn = _attach_curve_predictors(
            explainer_kwargs, self.model, feature_names, self.eval_times, self.function_type,
        )
        self.explainer = SurvivalModelExplainer(
            model=self.model,
            data=self.x_train,
            y=self.y_train,
            **explainer_kwargs,
        )
        bind_quadml_curve_matrix_to_explainer(self.explainer, matrix_fn, self.eval_times)
        self.n_train_samples_used = int(len(self.x_train))

    def _maybe_shrink_background(
        self,
        x_test: pd.DataFrame,
        log_fn: Optional[Callable] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        if self._pickle_bytes <= _SLOW_MODEL_PICKLE_BYTES or len(self.x_train) <= _REDUCED_BACKGROUND_SIZE:
            return
        calib_size = min(self.n_jobs, len(x_test))
        if calib_size == 0:
            return
        self._raise_if_cancelled(cancel_check)
        t0 = time.time()
        self._run_batch(x_test.iloc[:calib_size], cancel_check=cancel_check)
        calib_dt = time.time() - t0
        projected_total = calib_dt / calib_size * len(x_test)
        if projected_total <= _SLOW_TIME_THRESHOLD_SEC:
            return
        new_bg_size = min(len(self.x_train), _REDUCED_BACKGROUND_SIZE)
        msg = (
            f"    Model pickles to {self._pickle_bytes / 1e6:.0f} MB and projected SHAP time "
            f"(~{format_survshap_duration(projected_total)}) exceeds "
            f"{_SLOW_TIME_THRESHOLD_SEC // 60:.0f} min "
            f"-- reducing background sample from {len(self.x_train)} to {new_bg_size}."
        )
        (log_fn or print)(msg)
        self.x_train = self.x_train.iloc[:new_bg_size]
        self.y_train = self.y_train[:new_bg_size]
        self._rebuild_explainer()

    def explain_all(
        self,
        x_test: pd.DataFrame,
        estimate_time: bool = False,
        log_fn: Optional[Callable] = None,
        min_probe_size: Optional[int] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Compute SurvSHAP for all rows in ``x_test``; store matrices on ``self``."""
        n_total = int(len(x_test)) if x_test is not None else 0
        t_explain_all_start = time.time()
        batch_kw = {
            'cancel_check': cancel_check,
            'progress_callback': progress_callback,
            'progress_total': n_total,
        }
        self._raise_if_cancelled(cancel_check)
        if estimate_time:
            self._maybe_shrink_background(x_test, log_fn, cancel_check=cancel_check)
            self._raise_if_cancelled(cancel_check)
        warmup_size = max(1, int(self.n_jobs))
        probe_size = int(min_probe_size or max(100, 3 * self.n_jobs))
        if not estimate_time or len(x_test) <= warmup_size + probe_size:
            df_shaps, df_feat, baseline_function = self._run_batch(
                x_test, progress_base=0, **batch_kw,
            )
        else:
            warmup = x_test.iloc[:warmup_size]
            probe = x_test.iloc[warmup_size:warmup_size + probe_size]
            rest = x_test.iloc[warmup_size + probe_size:]

            t0 = time.time()
            df_shaps_w, df_feat_w, baseline_function = self._run_batch(
                warmup, progress_base=0, **batch_kw,
            )
            warmup_dt = time.time() - t0
            self._raise_if_cancelled(cancel_check)

            t0 = time.time()
            df_shaps_p, df_feat_p, _ = self._run_batch(
                probe, progress_base=len(warmup), **batch_kw,
            )
            probe_dt = time.time() - t0
            self._raise_if_cancelled(cancel_check)

            per_patient = probe_dt / max(len(probe), 1)
            est_total_sec = warmup_dt + probe_dt + per_patient * len(rest)
            (log_fn or print)(f'    (estimated time {format_survshap_duration(est_total_sec)})')

            df_shaps_r, df_feat_r, _ = self._run_batch(
                rest, progress_base=len(warmup) + len(probe), **batch_kw,
            )
            df_shaps = {
                k: pd.concat([df_shaps_w[k], df_shaps_p[k], df_shaps_r[k]])
                for k in df_shaps_w
            }
            df_feat = pd.concat([df_feat_w, df_feat_p, df_feat_r])
        self._raise_if_cancelled(cancel_check)
        self.shap_matrices = df_shaps
        self.feature_matrix = df_feat
        self.baseline_function = baseline_function
        elapsed = time.time() - t_explain_all_start
        print(
            f'[SurvSHAP] Computed {n_total} patient(s) in '
            f'{format_survshap_duration(elapsed)} ({elapsed:.1f}s, n_jobs={self.n_jobs}).'
        )

    def select_time_keys(self, target_times: Sequence[float]) -> List[str]:
        if not self.shap_matrices:
            return []
        return select_survshap_time_keys(self.shap_matrices, target_times)

    def save_shap_values(self, out_path: str, meta: Optional[Dict[str, Any]] = None) -> str:
        if self.shap_matrices is None or self.feature_matrix is None:
            raise ValueError('No SurvSHAP values to save; call explain_all first.')
        return save_survshap_cache(
            out_path,
            shap_matrices=self.shap_matrices,
            feature_matrix=self.feature_matrix,
            baseline_function=self.baseline_function,
            unscaled_feature_matrix=self.unscaled_feature_matrix,
            meta=meta,
        )

    def load_shap_values(self, in_path: str) -> None:
        data = load_survshap_cache(in_path)
        self.shap_matrices = data['shap_matrices']
        self.feature_matrix = data['feature_matrix']
        self.unscaled_feature_matrix = data.get('unscaled_feature_matrix')
        self.baseline_function = data.get('baseline_function')


def build_survival_shap_explainer(
    explain_model: Any,
    X_train: pd.DataFrame,
    duration_train: Sequence[float],
    event_train: Sequence[int],
    eval_times: Sequence[float],
    **kwargs: Any,
) -> SurvivalSHAPExplainer:
    """Convenience constructor from QuadML Survival session fields."""
    return SurvivalSHAPExplainer(
        explain_model,
        X_train,
        duration_train=duration_train,
        event_train=event_train,
        eval_times=eval_times,
        **kwargs,
    )
