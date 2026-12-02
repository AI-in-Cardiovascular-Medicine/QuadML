# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for QuadML (supported macOS .app build — Apple Silicon).
#
# Status: shared.app.mac_modifications.mac_packaging_overview()
# Additive to Windows packaging — do not use this for .exe / Inno releases.
# Windows remains: QuadML.spec + build_installer.ps1 / create_portable_zip.ps1.
#
# Build on macOS only (local Mac or GitHub Actions "Build macOS app"):
#   cd src
#   python build_quadml_icon.py          # also writes ../assets/QuadML.icns
#   pyinstaller QuadML_mac.spec --noconfirm
# Deps: repo-root requirements-mac.txt (not Windows requirements.txt).
#
# Output: dist/QuadML.app
#   Contents/MacOS/QuadML         <- quadml_entry (GUI / search / worker roles)
#   Contents/MacOS/QuadML_Worker  <- worker_main (P3 loky fallback)
#
# Same Solution O / live source packaging as QuadML.spec (Windows),
# including interpretability/survival updates, Agg flash fixes, BMP
# QuadML.ico (letterboxed wordmark — desktop + Qt taskbar), native
# SurvSHAP(t) (survshap_explainer), and SEARCH_* slim IPC hang fix.

import os
from datetime import datetime
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

import re
from PyInstaller.building import build_main as _build_main
from PyInstaller.isolated._parent import SubprocessDiedError

block_cipher = None
code_dir = os.path.abspath(SPECPATH)
survival_dir = os.path.join(code_dir, 'survival_analysis')
clustering_dir = os.path.join(code_dir, 'clustering')
classification_dir = os.path.join(code_dir, 'classification')
regression_dir = os.path.join(code_dir, 'regression')
shared_dir = os.path.join(code_dir, 'shared')
assets_dir = os.path.join(code_dir, '..', 'assets')
icon_icns = os.path.normpath(os.path.join(assets_dir, 'QuadML.icns'))
if not os.path.isfile(icon_icns):
    print(f'QuadML_mac.spec: WARNING missing icon {icon_icns} — run build_quadml_icon.py on macOS')
else:
    print(f'QuadML_mac.spec: using .app icon {icon_icns}')


def _list_py_modules(folder):
    """Return sorted top-level module stems (*.py) in folder, excluding __init__."""
    if not os.path.isdir(folder):
        return []
    names = []
    for fn in os.listdir(folder):
        if fn.endswith('.py') and fn != '__init__.py':
            names.append(os.path.splitext(fn)[0])
    return sorted(names)


def _datas_py_tree(src_dir, dest_name):
    """Copy only .py sources into the bundle (skip __pycache__, .md, etc.)."""
    entries = []
    src_dir = os.path.abspath(src_dir)
    if not os.path.isdir(src_dir):
        return entries
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != '__pycache__' and not d.startswith('.')]
        for fn in files:
            if not fn.endswith('.py'):
                continue
            full = os.path.join(root, fn)
            rel_dir = os.path.relpath(root, src_dir)
            if rel_dir == '.':
                dest = dest_name
            else:
                dest = os.path.join(dest_name, rel_dir)
            entries.append((full, dest))
    return entries


def _log_local_sources(label, folder):
    """Print module list + mtimes so the build log proves latest sources were used."""
    print(f'QuadML_mac.spec: {label} sources from {folder}')
    if not os.path.isdir(folder):
        print(f'QuadML_mac.spec: WARNING missing folder {folder}')
        return
    rows = []
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith('.py'):
            continue
        full = os.path.join(folder, fn)
        mtime = datetime.fromtimestamp(os.path.getmtime(full)).isoformat(timespec='seconds')
        rows.append((fn, mtime, os.path.getsize(full)))
    for fn, mtime, size in rows:
        print(f'  - {fn}  mtime={mtime}  size={size}')
    print(f'QuadML_mac.spec: {label} count={len(rows)}')


_SURVIVAL_TOPLEVEL_MODULES = _list_py_modules(survival_dir)
_CLUSTERING_MODULES = _list_py_modules(clustering_dir)
# shared/ has subpackages (data/, gui/, ...): list them as dotted names, e.g. data.data_clean.
_SHARED_MODULES = sorted(
    os.path.relpath(os.path.join(_root, _fn), shared_dir)[:-3].replace(os.sep, '.')
    for _root, _dirs, _files in os.walk(shared_dir)
    for _fn in _files
    if _fn.endswith('.py') and _fn != '__init__.py' and '__pycache__' not in _root
) + sorted(
    os.path.relpath(_root, shared_dir).replace(os.sep, '.')
    for _root, _dirs, _files in os.walk(shared_dir)
    if _root != shared_dir and '__init__.py' in _files and '__pycache__' not in _root
)
_CLASSIFICATION_MODULES = _list_py_modules(classification_dir)
_REGRESSION_MODULES = _list_py_modules(regression_dir)

_log_local_sources('clustering', clustering_dir)
_log_local_sources('survival_analysis', survival_dir)
_log_local_sources('shared', shared_dir)
_log_local_sources('classification', classification_dir)
_log_local_sources('regression', regression_dir)
_log_local_sources('Code root', code_dir)

_BINARY_SCAN_SKIP_ROOTS = frozenset({
    'aplr',
    'osqp',
    'cvxpy',
    'cvxopt',
    'fancyimpute',
    'ecos',
    'scs',
    'clarabel',
    'qdldl',
    'classification',
    'regression',
    'clustering',
    'shared',
    'Survival',
    'main_window',
    'quadml_entry',
    'worker_main',
    *_SURVIVAL_TOPLEVEL_MODULES,
})
_orig_find_binary_dependencies = _build_main.find_binary_dependencies


def _safe_find_binary_dependencies(binaries, collected_packages, *args, **kwargs):
    packages = [
        pkg for pkg in collected_packages
        if pkg.split('.')[0] not in _BINARY_SCAN_SKIP_ROOTS
    ]
    skipped = len(collected_packages) - len(packages)
    if skipped:
        print(f'QuadML_mac.spec: pre-skipped {skipped} crash-prone package(s) in binary scan')
    while True:
        try:
            return _orig_find_binary_dependencies(binaries, packages, *args, **kwargs)
        except SubprocessDiedError as exc:
            match = re.search(r"importing package '([^']+)'", str(exc))
            if not match:
                raise
            bad = match.group(1)
            print(f'QuadML_mac.spec: binary scan crashed on {bad!r}; removing and retrying')
            remaining = [p for p in packages if p != bad and not p.startswith(bad + '.')]
            if len(remaining) == len(packages):
                raise
            packages = remaining
            if not packages:
                raise


_build_main.find_binary_dependencies = _safe_find_binary_dependencies

hiddenimports = [
    'PyQt5.sip',
    'matplotlib.backends.backend_qt5agg',
    'matplotlib.backends.backend_agg',
    'sklearn.utils._cython_blas',
    'sklearn.neighbors._quad_tree',
    'sklearn.tree._utils',
    'sklearn.inspection',
    'sklearn.impute',
    'xgboost',
    'shap',
    'lime',
    'lifelines',
    'sksurv',
    'sksurv.linear_model',
    'sksurv.ensemble',
    'sksurv.svm',
    'sksurv.metrics',
    'sksurv.util',
    'sksurv.nonparametric',
    'sksurv.functions',
    'survshap',
    'statsmodels',
    'statsmodels.nonparametric',
    'statsmodels.nonparametric.smoothers_lowess',
    'patsy',
    'patsy.highlevel',
    'patsy.builtins',
    'patsy.splines',
    'patsy.mgcv_cubic_splines',
    'imblearn',
    'imblearn.over_sampling',
    'imblearn.pipeline',
    'loguru',
    'psutil',
    'boruta',
    'tqdm',
    'pycox',
    'torch',
    'torchtuples',
    'numba',
    'openpyxl',
    'fancyimpute',
    'seaborn',
    'jinja2',
    'cloudpickle',
    'docx',
    'umap',
    'umap.umap_',
    'pynndescent',
    'joblib',
    'joblib.externals.loky.backend.context',
    'joblib.externals.loky.backend.popen_loky_posix',
    'joblib.externals.loky.backend.spawn',
    'joblib.externals.loky.backend.resource_tracker',
    'threadpoolctl',
    'shared.app.survival_loader',
    'shared.app.clustering_loader',
    'shared.app.app_paths',
    'shared.app.ipython_guard',
    'shared.pipeline.pipeline_cache',
    'shared.search.combo_results_store',
    'shared.results.run_config_report',
    'shared.search.search_failures',
    'shared.data.data_clean',
    'shared.data.data_reading',
    'shared.gui.results_gui',
    'shared.gui.hyperparameter_tuning_gui',
    'shared.pipeline.imputation',
    'shared.gui.imputation_gui',
    'shared.plots.plotting',
    'shared.pipeline.feature_selector',
    'shared.gui.feature_selection_gui',
    'shared.gui.visualization_gui',
    'shared.interpretability.interpretability_session',
    'shared.gui.interpretability_gui',
    'shared.interpretability.interpretability_pipeline',
    'shared.interpretability.interpretability_artifacts',
    'shared.interpretability.interpretability_plot_style',
    'shared.interpretability.interpretability_messages',
    'shared.interpretability.interpretability_plot_analyzer',
    'shared.gui.gui_layout',
    'shared.gui.gui_theme',
    'genieclust',
    'shared.search.outer_pool',
    'shared.search.worker_entry',
    'shared.search.ml_search_subprocess',
    'shared.search.parallel_config',
    'shared.search.search_progress',
]
hiddenimports += list(_SURVIVAL_TOPLEVEL_MODULES)
hiddenimports += [f'clustering.{m}' for m in _CLUSTERING_MODULES]
hiddenimports += [f'shared.{m}' for m in _SHARED_MODULES]
hiddenimports += [f'classification.{m}' for m in _CLASSIFICATION_MODULES]
hiddenimports += [f'regression.{m}' for m in _REGRESSION_MODULES]

hiddenimports += collect_submodules('shap')
hiddenimports += collect_submodules('lime')
hiddenimports += collect_submodules('classification')
hiddenimports += collect_submodules('regression')
hiddenimports += collect_submodules('clustering')
hiddenimports += collect_submodules('shared')
hiddenimports += collect_submodules('pycox')
hiddenimports += collect_submodules('torchtuples')
hiddenimports += collect_submodules('umap')
hiddenimports += collect_submodules('pynndescent')
hiddenimports += collect_submodules('sksurv')
hiddenimports += collect_submodules('survshap')
hiddenimports += collect_submodules('statsmodels')
hiddenimports += collect_submodules('patsy')
hiddenimports += collect_submodules('imblearn')
hiddenimports += collect_submodules('lifelines')
try:
    hiddenimports += collect_submodules('genieclust')
except Exception:
    pass
try:
    hiddenimports += collect_submodules('quitefastmst')
except Exception:
    pass
try:
    hiddenimports += collect_submodules('deadwood')
except Exception:
    pass


datas = [
    (assets_dir, 'assets'),
]
datas += _datas_py_tree(survival_dir, 'survival_analysis')
datas += _datas_py_tree(clustering_dir, 'clustering')
datas += _datas_py_tree(classification_dir, 'classification')
datas += _datas_py_tree(regression_dir, 'regression')
datas += _datas_py_tree(shared_dir, 'shared')
for _root_name in ('main_window.py', 'quadml_entry.py', 'worker_main.py', '__init__.py'):
    _root_py = os.path.join(code_dir, _root_name)
    if os.path.isfile(_root_py):
        datas.append((_root_py, '.'))

datas += collect_data_files('matplotlib')
datas += collect_data_files('sklearn')
datas += collect_data_files('shap')
datas += collect_data_files('lime')
datas += collect_data_files('xgboost')
datas += collect_data_files('jinja2')
datas += collect_data_files('pycox')
datas += collect_data_files('umap')
datas += collect_data_files('sksurv')
datas += collect_data_files('lifelines')

# Package metadata (dist-info) so run configs and .pkl sidecars can record every
# version via importlib.metadata in the frozen app (M65).
from PyInstaller.utils.hooks import copy_metadata
for _dist in (
    'numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn', 'joblib', 'threadpoolctl',
    'genieclust', 'matplotlib', 'seaborn', 'pillow', 'umap-learn', 'pynndescent', 'hdbscan',
    'fancyimpute', 'boruta', 'openpyxl', 'python-docx', 'xgboost', 'shap', 'lime',
    'scikit-image', 'cloudpickle', 'jinja2', 'numba', 'llvmlite', 'slicer', 'lifelines',
    'scikit-survival', 'statsmodels', 'patsy', 'survshap', 'torch', 'pycox', 'torchtuples',
    'tqdm', 'loguru', 'psutil', 'PyQt5',
):
    try:
        datas += copy_metadata(_dist)
    except Exception:
        print(f'QuadML.spec: no metadata for {_dist}')
try:
    datas += collect_data_files('pynndescent')
except Exception:
    pass
try:
    datas += collect_data_files('survshap')
except Exception:
    pass
try:
    datas += collect_data_files('statsmodels')
except Exception:
    pass
try:
    datas += collect_data_files('patsy')
except Exception:
    pass
try:
    datas += collect_data_files('imblearn')
except Exception:
    pass
try:
    datas += collect_data_files('genieclust')
except Exception:
    pass

binaries = collect_dynamic_libs('xgboost')
binaries += collect_dynamic_libs('llvmlite')
binaries += collect_dynamic_libs('numba')
binaries += collect_dynamic_libs('torch')
for _pkg in ('osqp', 'qdldl', 'ecos', 'scs', 'clarabel', 'cvxpy', 'sksurv', 'genieclust'):
    try:
        binaries += collect_dynamic_libs(_pkg)
    except Exception:
        pass

print(
    f'QuadML_mac.spec: packaging live code_dir={code_dir} '
    f'(Shared={len(_SHARED_MODULES)}, Classification={len(_CLASSIFICATION_MODULES)}, '
    f'Regression={len(_REGRESSION_MODULES)}, Clustering={len(_CLUSTERING_MODULES)}, '
    f'Survival={len(_SURVIVAL_TOPLEVEL_MODULES)})'
)

a = Analysis(
    ['quadml_entry.py'],
    pathex=[code_dir, survival_dir, clustering_dir],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + [
        'quadml_entry',
        'main_window',
        'shared.search.worker_entry',
        'shared.search.outer_pool',
        'shared.search.ml_search_subprocess',
        'shared.search.parallel_config',
        'shared.search.combo_results_store',
        'shared.results.run_config_report',
        'shared.search.search_progress',
        'shared.data.data_clean',
        'shared.data.data_reading',
        'shared.gui.results_gui',
        'shared.gui.hyperparameter_tuning_gui',
        'shared.pipeline.imputation',
        'shared.gui.imputation_gui',
        'shared.plots.plotting',
        'shared.pipeline.feature_selector',
        'shared.gui.feature_selection_gui',
        'shared.gui.visualization_gui',
        'shared.search.search_failures',
        'shared.interpretability.interpretability_session',
        'shared.gui.interpretability_gui',
        'shared.interpretability.interpretability_pipeline',
        'shared.interpretability.interpretability_artifacts',
        'shared.interpretability.interpretability_plot_style',
        'shared.interpretability.interpretability_messages',
        'shared.interpretability.interpretability_plot_analyzer',
        'shared.pipeline.pipeline_cache',
        'shared.gui.gui_layout',
        'shared.gui.gui_theme',
        'shared.plots.plot_analyzer',
        'shared.results.procedure_report',
        'shared.pipeline.scaling',
        'shared.gui.scaling_gui',
        'shared.search.resource_monitor',
        'shared.results.abbreviations',
        'shared.data.categorical_preprocessing',
        'shared.data.sample_id',
        'shared.results.bootstrap_ci',
        'shared.results.results_format',
        'shared.gui.select_all_toggle',
        'shared.gui.selected_configuration_summary',
        'shared.data.data_identifier',
        'shared.data.correlation_methods',
        'shared.data.missing_values',
        'matplotlib.backends.backend_agg',
        'sklearn.inspection',
        'genieclust',
        'survival_interpretability',
        'survshap_explainer',
        'survival_interpretability_pipeline',
        'survival_artifacts',
        'survival_metrics',
        'survival_estimator',
        'survival_models',
        'survival_plots',
        'survival_visualization',
        'survival_pipeline_transforms',
        'survival_results_format',
        'survival_model_export',
        'survival_validation',
        'survival_gui',
        'search_survival',
        'survival_explanations',
        'survival_config',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # IPython is unused; excluding it also stops its hook from leaving a bare
    # _internal/IPython folder (see shared.app.ipython_guard).
    excludes=['torchvision', 'torchaudio', 'tensorboard', 'aplr', 'IPython'],
    cipher=block_cipher,
    noarchive=False,
)

_worker_excludes = [
    'torchvision', 'torchaudio', 'tensorboard', 'aplr', 'IPython',
    'PyQt5', 'PyQt5.QtCore', 'PyQt5.QtGui', 'PyQt5.QtWidgets', 'PyQt5.sip',
    'matplotlib.backends.backend_qt5agg',
]
_worker_hidden = [
    h for h in hiddenimports
    if not h.startswith(('PyQt5', 'matplotlib.backends.backend_qt5'))
] + [
    'worker_main',
    'shared.search.parallel_config',
    'shared.app.app_paths',
    'shared.app.ipython_guard',
    'shared.search.combo_results_store',
    'shared.results.run_config_report',
    'shared.search.search_progress',
    'shared.search.search_failures',
    'shared.pipeline.pipeline_cache',
    'matplotlib.backends.backend_agg',
    'sklearn.inspection',
    'survshap_explainer',
    'survival_interpretability',
    'search_survival',
    'search_clustering',
    'genieclust',
]
w = Analysis(
    ['worker_main.py'],
    pathex=[code_dir, survival_dir, clustering_dir],
    binaries=binaries,
    datas=datas,
    hiddenimports=_worker_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_worker_excludes,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
pyz_w = PYZ(w.pure, w.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='QuadML',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    # Apple Silicon only. None would follow the build machine and can
    # freeze an Intel slice that makes macOS ask for Rosetta ("Finding software").
    target_arch='arm64',
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_icns if os.path.isfile(icon_icns) else None,
)

exe_worker = EXE(
    pyz_w,
    w.scripts,
    [],
    exclude_binaries=True,
    name='QuadML_Worker',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch='arm64',
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_icns if os.path.isfile(icon_icns) else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    exe_worker,
    w.binaries,
    w.zipfiles,
    w.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='QuadML',
)

app = BUNDLE(
    coll,
    name='QuadML.app',
    icon=icon_icns if os.path.isfile(icon_icns) else None,
    bundle_identifier='com.quadml.app',
    info_plist={
        'CFBundleName': 'QuadML',
        'CFBundleDisplayName': 'QuadML',
        'CFBundleShortVersionString': '1.0',
        'CFBundleVersion': '1.0',
        'NSHighResolutionCapable': True,
        'LSMinimumSystemVersion': '12.0',
    },
)
