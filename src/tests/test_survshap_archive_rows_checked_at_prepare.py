# -*- coding: utf-8 -*-
"""An archive loaded before Prepare is row-checked in the Prepare thread;
SurvLIME table says coefficients are surrogate weights, not hazard ratios."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survshap_explainer import survshap_archive_rows_match  # noqa: E402


def test_rows_from_other_run_rejected():
    arch = pd.DataFrame(np.arange(6.0).reshape(3, 2), index=[1, 2, 3], columns=['a', 'b'])
    other = pd.DataFrame(np.arange(6.0).reshape(3, 2) + 1, index=[1, 2, 3], columns=['a', 'b'])
    assert survshap_archive_rows_match(arch, arch.copy())[0]
    assert not survshap_archive_rows_match(arch, other)[0]


def test_prepare_thread_checks_archive_rows():
    import shared.gui.interpretability_gui as gui

    src = inspect.getsource(gui)
    i = src.index("archive_payload = getattr(self, 'survshap_archive_payload', None)")
    block = src[i:i + 1500]
    assert 'survshap_archive_rows_match(' in block
    assert block.index('survshap_archive_rows_match(') < block.index('apply_survshap_cache_to_interpret(')


def test_survlime_table_caveat():
    import survival_interpretability as si

    assert 'not hazard ratios of the model' in inspect.getsource(si)
