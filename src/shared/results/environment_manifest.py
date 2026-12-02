# -*- coding: utf-8 -*-
"""Environment snapshot written into every SEARCH_* run-config file.

Pickled pipelines reload only with matching library versions. Each run folder
records QuadML version, interpreter, OS, and installed package versions so a
later reload or manuscript rerun can reproduce the environment.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Any, Dict, Optional

# Keep in sync with MyAppVersion in src/QuadML_installer.iss
QUADML_VERSION = '1.0'


def _git_commit_hash() -> Optional[str]:
    """HEAD commit of the git checkout containing the QuadML sources (not the
    process working directory); None when the sources are not in a checkout."""
    source_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        completed = subprocess.run(
            ['git', '-C', source_dir, 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    digest = (completed.stdout or '').strip()
    return digest or None


# Packages that affect results; recorded even when a frozen build lacks their metadata.
_KEY_PACKAGES = (
    'numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn', 'joblib',
    'xgboost', 'shap', 'lime', 'lifelines', 'scikit-survival', 'statsmodels',
    'torch', 'pycox', 'umap-learn', 'hdbscan', 'genieclust', 'boruta', 'survshap',
)


def _installed_package_versions() -> Dict[str, str]:
    """Name to version for every distribution visible to this interpreter."""
    try:
        from importlib.metadata import distributions
    except ImportError:
        return {}
    versions: Dict[str, str] = {}
    for dist in distributions():
        name = (dist.metadata.get('Name') or '').strip()
        version = (dist.metadata.get('Version') or '').strip()
        if name and version:
            versions[name] = version
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def build_environment_manifest() -> Dict[str, Any]:
    """
    JSON-safe environment block for ``*_run_config.json`` / clustering config.

    Keys: quadml_version, git_commit, python_version, python_executable,
    platform, packages.
    """
    packages = _installed_package_versions()
    unresolved = []
    known = {name.lower() for name in packages}
    for name in _KEY_PACKAGES:
        if name.lower() in known:
            continue
        # Frozen builds may lack dist-info metadata: use the module's __version__.
        from shared.pipeline.pipeline_serialization import _package_version
        ver = _package_version(name)
        if ver:
            packages[name] = ver
        else:
            unresolved.append(name)
    return {
        'quadml_version': QUADML_VERSION,
        'git_commit': _git_commit_hash(),
        'python_version': sys.version,
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'frozen': bool(getattr(sys, 'frozen', False)),
        'packages': dict(sorted(packages.items(), key=lambda item: item[0].lower())),
        'unresolved_packages': unresolved,
    }
