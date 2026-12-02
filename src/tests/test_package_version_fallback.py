# -*- coding: utf-8 -*-
"""Without dist-info metadata (frozen builds) package versions fall back to the
module's __version__; the manifest records frozen and unresolved packages."""
from __future__ import annotations

import importlib.metadata as md
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import sklearn  # noqa: E402

from shared.results import environment_manifest as em  # noqa: E402
from shared.pipeline.pipeline_serialization import _package_version  # noqa: E402


def _no_metadata(monkeypatch):
    def _missing(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, 'version', _missing)
    monkeypatch.setattr(md, 'distributions', lambda: [])


def test_version_from_module_when_metadata_missing(monkeypatch):
    _no_metadata(monkeypatch)
    assert _package_version('scikit-learn') == sklearn.__version__


def test_manifest_fills_key_packages_and_flags(monkeypatch):
    _no_metadata(monkeypatch)
    m = em.build_environment_manifest()
    assert m['packages']['scikit-learn'] == sklearn.__version__
    assert 'frozen' in m and isinstance(m['unresolved_packages'], list)
