# -*- coding: utf-8 -*-
"""Guard must block bare IPython folders but leave a real install alone."""
from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace


def test_block_empty_ipython_namespace_package(monkeypatch):
    from shared.app import ipython_guard

    sys.modules.pop('IPython', None)
    # Simulate a bare folder: find_spec returns a namespace (no origin).
    monkeypatch.setattr(
        ipython_guard.importlib.util,
        'find_spec',
        lambda name: SimpleNamespace(origin=None) if name == 'IPython' else None,
    )

    ipython_guard.block_empty_ipython_package()

    assert sys.modules.get('IPython') is None
    try:
        import IPython  # noqa: F401
        assert False, 'import IPython should fail after the guard'
    except ImportError:
        pass
    finally:
        sys.modules.pop('IPython', None)


def test_block_empty_ipython_leaves_real_module_alone(monkeypatch):
    from shared.app.ipython_guard import block_empty_ipython_package

    fake = types.ModuleType('IPython')
    fake.get_ipython = lambda: None
    monkeypatch.setitem(sys.modules, 'IPython', fake)

    block_empty_ipython_package()

    assert sys.modules['IPython'] is fake


def test_block_empty_ipython_ignores_missing_package(monkeypatch):
    from shared.app import ipython_guard

    sys.modules.pop('IPython', None)
    monkeypatch.setattr(
        ipython_guard.importlib.util,
        'find_spec',
        lambda name: None,
    )

    ipython_guard.block_empty_ipython_package()

    assert 'IPython' not in sys.modules


def test_quadml_entry_and_worker_call_guard_before_bootstrap():
    """Entry points must invoke the guard before shap / matplotlib load."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    entry = open(os.path.join(root, 'quadml_entry.py'), encoding='utf-8').read()
    worker = open(os.path.join(root, 'worker_main.py'), encoding='utf-8').read()

    assert 'block_empty_ipython_package' in entry
    assert entry.index('_block_empty_ipython_package()') < entry.index(
        'loky_helper = _is_frozen_loky_helper_argv()'
    )
    assert 'block_empty_ipython_package' in worker
    assert worker.index('block_empty_ipython_package()') < worker.index(
        'if _maybe_run_frozen_c_helper()'
    )


def test_specs_exclude_ipython_and_list_guard():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ('QuadML.spec', 'QuadML_mac.spec', 'QuadML_linux.spec'):
        text = open(os.path.join(root, name), encoding='utf-8').read()
        assert 'IPython' in text
        assert 'excludes=' in text
        assert 'shared.app.ipython_guard' in text
