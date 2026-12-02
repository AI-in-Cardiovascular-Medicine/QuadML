# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for QuadML (Windows one-folder build)
#
# Always packages the *current* source under src (SPECPATH).
# Local packages are discovered from disk at build time so new/renamed
# modules (esp. clustering / survival_analysis) are not missed.
#
# Solution O (primary, frozen):
#   - QuadML.exe ← quadml_entry.py
#       QUADML_ROLE unset  → GUI (main_window)
#       QUADML_ROLE=search → ML search child (shared.search.worker_entry)
#       QUADML_ROLE=worker → outer combo worker (shared.search.outer_pool IPC)
#     Outer parallelism uses subprocess.Popen + IPC (no loky auto-spawn).
#     Entry + worker/search roles reconfigure stdio to UTF-8 so Windows
#     cp1252/charmap cannot crash print() on symbols (✓, ≥, dashes, …).
#
# All four SEARCH_* trees are copied live from disk (datas) and analyzed via
# collect_submodules / pathex so Classification, Regression, Clustering, and
# survival_analysis search changes are picked up every rebuild.
#
# main_window + Shared are also packaged live so GUI/data fixes ship without
# manual module lists, including:
#   - live Progress / Results across left-panel task switches
#   - target-column name preservation (data_clean / data_reading)
#   - Pipeline Combinations restore (ResultsGUI)
#   - Clustering diagnostics / Genie (genieclust) / Feature Selection sections
#   - Survival Compare Pipelines + Side-by-Side metric charts
#   - Imputation defaults + Parameter Tuning / binary-label metric fixes
#   - Failed_Combinations reporting (shared.search.search_failures) across SEARCH modes
#   - Clustering pipeline step cache + Class/Reg FS speedups + SHAP split cache
#   - Lighter Matrix Completion search grids / clearer failed-combo messages
#   - Flexible cross-platform layouts (shared.gui.gui_layout / gui_theme)
#   - File Selection Data Description dialog (CSV/Excel via pandas + openpyxl)
#   - Startup flash prevention + matplotlib Qt5Agg backend before pyplot
#   - Interpretability optional external hold-out + SHAP φ-vs-feature plots
#   - Survival RSF/EST large-pkl warnings and bounded tree-depth search grids
#   - Stop Procedure clears leftover .pipeline_cache (Rebuild Results guidance)
#   - Search/worker Agg matplotlib backend + left-panel reparent flash fixes
#   - File Selection record-ID row layout order (survival/classification/regression)
#   - Native SurvSHAP(t) engine (survshap_explainer.py) + survival_interpretability
#   - Frozen SurvSHAP loky → QuadML.exe via configure_frozen_survshap_loky_executable
#     (quadml_entry handles --multiprocessing-fork / resource_tracker before Qt)
#   - Search-end hang fix: SEARCH_* slim IPC returns (no fitted pipelines/labels)
#   - Interpretability permutation importance (sklearn.inspection)
#   - Boruta feature selection (shared.pipeline.feature_selector.BorutaSelector; boruta pip package)
#   - Clustering HDBSCAN (hdbscan) + environment_manifest / quadml_logging /
#     pipeline_serialization / external_columns / random_seed Shared helpers
#   - Random Search distributions via scipy.stats (Class/Reg/Cluster/Survival SEARCH_*)
#   - Multiclass class-label / ROC-compare clarity + Survival Compare checklist UX
#
# Icon: run build_quadml_icon.py before each release (BMP multi-size QuadML.ico;
# same letterboxed wordmark for desktop shortcut + Qt taskbar via main_window).
#
# P3 fallback (still shipped beside QuadML.exe):
#   - QuadML_Worker.exe ← worker_main.py
#     Used only if explicit-role pool is disabled and loky set_executable path
#     is active (legacy / QUADML_EXPLICIT_ROLE_POOL=0).

import os
from datetime import datetime
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

# Some native packages (aplr, osqp via cvxpy/fancyimpute) crash with access violations
# when PyInstaller imports them in an isolated process for binary dependency discovery.
# Skip those packages during the scan; collect their DLLs explicitly when possible.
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
icon_path = os.path.normpath(os.path.join(assets_dir, 'QuadML.ico'))
if not os.path.isfile(icon_path):
    print(f'QuadML.spec: WARNING missing icon {icon_path} — run build_quadml_icon.py')
else:
    print(f'QuadML.spec: using EXE icon {icon_path}')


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
    """
    Copy only .py sources into the bundle (skip __pycache__, .md, etc.).
    Avoids shipping stale bytecode from a previous local run.
    """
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
    print(f'QuadML.spec: {label} sources from {folder}')
    if not os.path.isdir(folder):
        print(f'QuadML.spec: WARNING missing folder {folder}')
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
    print(f'QuadML.spec: {label} count={len(rows)}')


# survival_analysis/ is loaded at runtime via
# importlib (shared.app.survival_loader) as top-level modules. Discover them from disk.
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
    # Local packages that import fancyimpute / cvxpy transitively
    'classification',
    'regression',
    'clustering',
    'shared',
    'Survival',
    'main_window',
    'quadml_entry',
    'worker_main',
    # survival_analysis modules imported as top-level names.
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
        print(f'QuadML.spec: pre-skipped {skipped} crash-prone package(s) in binary scan')
    while True:
        try:
            return _orig_find_binary_dependencies(binaries, packages, *args, **kwargs)
        except SubprocessDiedError as exc:
            match = re.search(r"importing package '([^']+)'", str(exc))
            if not match:
                raise
            bad = match.group(1)
            print(f'QuadML.spec: binary scan crashed on {bad!r}; removing and retrying')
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
    # Search / worker children force Agg (quadml_entry, SEARCH_*, Plotting).
    'matplotlib.backends.backend_agg',
    'sklearn.utils._cython_blas',
    'sklearn.neighbors._quad_tree',
    'sklearn.tree._utils',
    # Lazy interpretability imports (interpretability.py / survival_interpretability).
    'sklearn.inspection',
    'sklearn.impute',
    'xgboost',
    'shap',
    'lime',
    'lifelines',
    # scikit-survival (Survival models / metrics / SurvSHAP helpers)
    'sksurv',
    'sksurv.linear_model',
    'sksurv.ensemble',
    'sksurv.svm',
    'sksurv.metrics',
    'sksurv.util',
    'sksurv.nonparametric',
    'sksurv.functions',
    # Survival interpretability + calibration (lazy imports in survival_analysis/)
    'survshap',
    'statsmodels',
    'statsmodels.nonparametric',
    'statsmodels.nonparametric.smoothers_lowess',
    # Austin Cox+RCS ICI / smooth calibration (survival_metrics; not always pulled via statsmodels)
    'patsy',
    'patsy.highlevel',
    'patsy.builtins',
    'patsy.splines',
    'patsy.mgcv_cubic_splines',
    # Classification imbalance (lazy import in search_classification)
    'imblearn',
    'imblearn.over_sampling',
    'imblearn.pipeline',
    # Logging / utilities used across Shared / SEARCH modules
    'loguru',
    'psutil',
    'boruta',
    'hdbscan',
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
    # Clustering UMAP scatter (lazy-imported; must be forced into the bundle)
    'umap',
    'umap.umap_',
    'pynndescent',
    'joblib',
    'joblib.externals.loky.backend.context',
    'joblib.externals.loky.backend.popen_loky_win32',
    'joblib.externals.loky.backend.spawn',
    'joblib.externals.loky.backend.resource_tracker',
    'threadpoolctl',
    'shared.app.survival_loader',
    'shared.app.clustering_loader',
    'shared.app.app_paths',
    # Lazy-imported from SEARCH_* (must be forced into frozen builds)
    'shared.pipeline.pipeline_cache',
    'shared.pipeline.pipeline_serialization',
    # Per-combo JSON persistence + Final_Results rebuild after crashes
    'shared.search.combo_results_store',
    'shared.results.run_config_report',
    'shared.results.environment_manifest',
    'shared.app.quadml_logging',
    'shared.app.ipython_guard',
    'shared.data.external_columns',
    'shared.app.random_seed',
    # Failed_Combinations.csv helpers (Class/Reg/Surv SEARCH + search_progress)
    'shared.search.search_failures',
    # GUI / data pipeline modules updated for live progress + target columns
    'shared.data.data_clean',
    'shared.data.data_reading',
    'shared.gui.results_gui',
    'shared.gui.hyperparameter_tuning_gui',
    # Recent Shared updates (imputation UX, plots, FS, visualization compares)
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
    # Cross-platform flexible layouts + theme (main_window + section GUIs)
    'shared.gui.gui_layout',
    'shared.gui.gui_theme',
    # Clustering Genie (lazy import in ClusteringEstimator / ClusteringModels)
    'genieclust',
    # Solution O / efficiency path (explicit-role pool + search child)
    'shared.search.outer_pool',
    'shared.search.worker_entry',
    'shared.search.ml_search_subprocess',
    'shared.search.parallel_config',
    'shared.search.search_progress',
]
# Force-analyze current local modules discovered on disk (every *.py, every rebuild).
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
# Clustering HDBSCAN + Boruta (lazy imports; force into frozen builds).
try:
    hiddenimports += collect_submodules('hdbscan')
except Exception:
    pass
try:
    hiddenimports += collect_submodules('boruta')
except Exception:
    pass
# Clustering Genie (required for Genie algorithm; freeze when installed).
# genieclust 1.1.5 ships Windows .pyd extensions — collect modules + binaries.
try:
    hiddenimports += collect_submodules('genieclust')
except Exception:
    pass
try:
    # Optional transitive MST helpers used by some genieclust builds.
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
# Runtime importlib loaders expect these folder names under _MEIPASS.
# Copy only .py sources from the live trees (current modifications).
datas += _datas_py_tree(survival_dir, 'survival_analysis')
datas += _datas_py_tree(clustering_dir, 'clustering')
datas += _datas_py_tree(classification_dir, 'classification')
datas += _datas_py_tree(regression_dir, 'regression')
datas += _datas_py_tree(shared_dir, 'shared')
# Root entry modules (GUI + Solution O roles). main_window is imported by name;
# keep a live .py copy under _MEIPASS as well for any path-based loaders.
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

# Ship the current MSVC C++ runtime from System32. PyQt5 bundles an old 14.26
# copy that crashes newer extensions (cvxpy solvers) with 0xC0000005.
_sys32 = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
for _name in (
    'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
    'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll',
    'vcruntime140.dll', 'vcruntime140_1.dll',
):
    _dll = os.path.join(_sys32, _name)
    if os.path.isfile(_dll):
        binaries.append((_dll, '.'))
        print(f'QuadML.spec: bundling runtime {_name}')

print(
    f'QuadML.spec: packaging live code_dir={code_dir} '
    f'(Shared={len(_SHARED_MODULES)}, Classification={len(_CLASSIFICATION_MODULES)}, '
    f'Regression={len(_REGRESSION_MODULES)}, Clustering={len(_CLUSTERING_MODULES)}, '
    f'Survival={len(_SURVIVAL_TOPLEVEL_MODULES)})'
)

# Primary Analysis: Solution O single-binary entry (role switch before PyQt5).
a = Analysis(
    ['quadml_entry.py'],
    # Include survival_analysis/ so top-level survival module hiddenimports resolve.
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
        'shared.pipeline.pipeline_serialization',
        'shared.results.environment_manifest',
        'shared.app.quadml_logging',
        'shared.app.ipython_guard',
        'shared.data.external_columns',
        'shared.app.random_seed',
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
        'hdbscan',
        'boruta',
        # Survival interpretability (top-level names)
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
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# P3 fallback: slim QuadML_Worker.exe for loky set_executable when Solution O is
# disabled (QUADML_EXPLICIT_ROLE_POOL=0). Installer/portable scripts still require
# this sibling EXE so older/fallback parallel paths keep working.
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
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Safety net: never ship PyQt5's outdated MSVC runtime, even if it is back in the venv.
def _drop_qt_msvc(toc):
    out = []
    for entry in toc:
        dest = entry[0].replace('/', '\\').lower()
        name = dest.rsplit('\\', 1)[-1]
        if 'pyqt5\\qt5\\bin\\' in dest and name.startswith(('msvcp140', 'vcruntime140')):
            print(f'QuadML.spec: dropping outdated Qt runtime {entry[0]}')
            continue
        out.append(entry)
    return out


a.binaries = _drop_qt_msvc(a.binaries)
w.binaries = _drop_qt_msvc(w.binaries)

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
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path if os.path.isfile(icon_path) else None,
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
    upx=True,
    # No console window for each parallel worker process.
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path if os.path.isfile(icon_path) else None,
)

# Shared one-folder layout: both exes next to the same _internal dependency tree.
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
    upx=True,
    upx_exclude=[],
    name='QuadML',
)
