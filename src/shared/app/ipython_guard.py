"""Keep a bare ``IPython`` folder from passing as the IPython package.

QuadML does not use IPython. In a frozen build, PyInstaller's IPython hook can
leave an ``_internal/IPython`` folder of data files without IPython's code;
Python then imports that folder as an empty namespace package. shap runs
``from IPython.display import ...`` inside ``try/except ImportError``, which
fails on ``IPython.display`` but leaves the empty ``IPython`` module in
``sys.modules``. ``matplotlib.use()`` later finds it there and calls
``IPython.get_ipython()``, which raises AttributeError and stops startup.
"""
from __future__ import annotations

import importlib.util
import sys


def block_empty_ipython_package() -> None:
    """Make ``import IPython`` fail when IPython resolves to a bare folder.

    Setting ``sys.modules['IPython'] = None`` makes ``import IPython`` raise
    ImportError, which shap, tqdm, lifelines and pandas already handle, and
    makes matplotlib skip its IPython display hook. A real IPython install is
    left alone. Call before anything imports shap or matplotlib.
    """
    if 'IPython' in sys.modules:
        return
    try:
        spec = importlib.util.find_spec('IPython')
    except (ImportError, ValueError):
        return
    # A namespace package (folder without __init__.py) has no origin.
    if spec is not None and spec.origin is None:
        sys.modules['IPython'] = None
