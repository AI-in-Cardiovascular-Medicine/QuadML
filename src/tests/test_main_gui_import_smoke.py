# -*- coding: utf-8 -*-
"""main_window imports cleanly (catches modules missing from the source tree)."""
import os
import sys
from pathlib import Path

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


def test_main_gui_imports():
    pytest.importorskip('PyQt5')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    import main_window

    assert hasattr(main_window, 'MLSearchWorkerThread')
