# -*- coding: utf-8 -*-
"""Pre/post PyInstaller checks for critical QuadML dependencies."""
from __future__ import annotations

import importlib
import os
import sys

_CODE_DIR = __file__.replace('verify_quadml_bundle.py', '').rstrip('/\\')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

CHECKS = [
    'fancyimpute',
    'PyQt5',
    'numpy',
    'pandas',
    'sklearn',
    'sklearn.inspection',
    'matplotlib',
    'matplotlib.backends.backend_agg',
    'matplotlib.backends.backend_qt5agg',
    'shap',
    'lime',
    'xgboost',
    'lifelines',
    'sksurv',
    'survshap',
    'statsmodels',
    'patsy',
    'imblearn',
    'umap',
    'pynndescent',
    'openpyxl',
    'docx',
    'numba',
    'skimage',
    'torch',
    'pycox',
    'torchtuples',
    'psutil',
    'loguru',
    'tqdm',
    'threadpoolctl',
    'joblib',
    'seaborn',
    'jinja2',
    'genieclust',  # Clustering Genie algorithm
    'hdbscan',     # Clustering HDBSCAN (pinned; sklearn-compatible)
    'boruta',      # BorutaSelector / BorutaPy feature selection
]

# Root entry files that must exist before packaging (also copied into the bundle).
LOCAL_ENTRY_FILES = [
    'quadml_entry.py',
    'main_window.py',
    'worker_main.py',
]

# Folders whose every *.py is copied live by QuadML.spec (_datas_py_tree).
_PACKAGED_SOURCE_DIRS = (
    'shared',
    'classification',
    'regression',
    'clustering',
    os.path.join('survival_analysis'),
)

OPTIONAL = [
    'survshap',  # native SurvSHAP(t); approximation plots work without it
]


def _iter_packaged_py_files(code_dir: str):
    """Yield every .py that QuadML.spec copies from the live source trees."""
    for rel in LOCAL_ENTRY_FILES:
        yield rel
    for folder in _PACKAGED_SOURCE_DIRS:
        root = os.path.join(code_dir, folder)
        if not os.path.isdir(root):
            yield folder  # missing directory, reported as FAIL below
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != '__pycache__' and not d.startswith('.')]
            for fn in filenames:
                if fn.endswith('.py'):
                    full = os.path.join(dirpath, fn)
                    yield os.path.relpath(full, code_dir)


def main() -> int:
    failed = []
    warned = []

    packaged = list(_iter_packaged_py_files(_CODE_DIR))
    print(f'Checking {len(packaged)} packaged source files...')
    for rel in packaged:
        path = os.path.join(_CODE_DIR, rel)
        if os.path.isfile(path):
            print(f'OK  local {rel}')
        else:
            print(f'FAIL local {rel}: missing')
            failed.append(f'local:{rel}')

    for name in CHECKS:
        if name in OPTIONAL:
            continue
        try:
            importlib.import_module(name)
            print(f'OK  {name}')
        except Exception as exc:
            print(f'FAIL {name}: {exc}')
            failed.append(name)

    for name in OPTIONAL:
        try:
            importlib.import_module(name)
            print(f'OK  {name} (optional)')
        except Exception as exc:
            print(f'WARN {name} (optional): {exc}')
            warned.append(name)

    # Quick import of packaging-critical Shared helpers (no Qt).
    for mod in (
        'shared.search.combo_results_store',
        'shared.results.run_config_report',
        'shared.search.parallel_config',
        'shared.search.outer_pool',
        'shared.search.search_failures',
        'shared.pipeline.pipeline_cache',
        'shared.pipeline.pipeline_serialization',
        'shared.results.environment_manifest',
        'shared.app.quadml_logging',
        'shared.app.ipython_guard',
        'shared.data.external_columns',
        'shared.app.random_seed',
        'shared.gui.gui_layout',
        'shared.gui.gui_theme',
        'shared.interpretability.interpretability_pipeline',
        'shared.interpretability.interpretability_artifacts',
        'shared.interpretability.interpretability_session',
        'shared.plots.plotting',
        'shared.plots.plot_analyzer',
        'shared.results.procedure_report',
        'shared.pipeline.scaling',
        'shared.app.survival_loader',
        'shared.app.clustering_loader',
        'shared.results.abbreviations',
        'shared.results.bootstrap_ci',
        'shared.results.results_format',
    ):
        try:
            importlib.import_module(mod)
            print(f'OK  import {mod}')
        except Exception as exc:
            print(f'FAIL import {mod}: {exc}')
            failed.append(mod)

    survival_dir = os.path.join(_CODE_DIR, 'survival_analysis')
    if survival_dir not in sys.path:
        sys.path.insert(0, survival_dir)
    from survival_models import _check_pycox  # type: ignore

    ok = _check_pycox()
    print(f"{'OK' if ok else 'FAIL'}  DeepSurv (_check_pycox={ok})")
    if not ok:
        failed.append('DeepSurv')

    for surv_mod in (
        'survival_interpretability',
        'survshap_explainer',
        'survival_interpretability_pipeline',
        'survival_artifacts',
        'survival_metrics',
        'survival_estimator',
        'survival_config',
    ):
        try:
            importlib.import_module(surv_mod)
            print(f'OK  import {surv_mod}')
        except Exception as exc:
            print(f'FAIL import {surv_mod}: {exc}')
            failed.append(surv_mod)

    spec_path = os.path.join(_CODE_DIR, 'QuadML.spec')
    if os.path.isfile(spec_path):
        print('OK  QuadML.spec')
    else:
        print('FAIL QuadML.spec: missing')
        failed.append('QuadML.spec')

    try:
        import PyInstaller  # noqa: F401
        print(f'OK  PyInstaller {getattr(PyInstaller, "__version__", "")}'.strip())
    except Exception as exc:
        print(f'WARN PyInstaller (optional for source runs): {exc}')
        warned.append('PyInstaller')

    icon = os.path.normpath(os.path.join(_CODE_DIR, '..', 'assets', 'QuadML.ico'))
    png = os.path.normpath(os.path.join(_CODE_DIR, '..', 'assets', 'QuadML.png'))
    for label, path in (('QuadML.ico', icon), ('QuadML.png', png)):
        if os.path.isfile(path):
            print(f'OK  asset {label}')
        else:
            print(f'FAIL asset {label}: missing ({path})')
            failed.append(f'asset:{label}')

    if os.path.isfile(icon):
        import struct
        data = open(icon, 'rb').read()
        frame_count = struct.unpack_from('<H', data, 4)[0]
        if frame_count < 4:
            print(f'FAIL asset QuadML.ico: expected multi-size ICO, got {frame_count} frame(s)')
            failed.append('asset:QuadML.ico-frames')
        else:
            imgoff = struct.unpack_from('<I', data, 6 + 12)[0]
            kind = 'PNG' if data[imgoff:imgoff + 8] == b'\x89PNG\r\n\x1a\n' else 'BMP/DIB'
            print(f'OK  asset QuadML.ico ({frame_count} frames, 16px={kind})')
            if kind == 'PNG':
                print('WARN asset QuadML.ico: PNG-in-ICO may break Qt taskbar — run build_quadml_icon.py')
                warned.append('QuadML.ico-png-frames')

    if failed:
        print('\nMissing or broken:', ', '.join(failed))
        return 1
    if warned:
        print('\nOptional packages missing:', ', '.join(warned))
    print('\nAll required bundle checks passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
