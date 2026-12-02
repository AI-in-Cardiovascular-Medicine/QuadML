# -*- coding: utf-8 -*-
"""The explicit-role search child deletes the kwargs pickle (prepared data) as soon
as it has loaded it, so no copy stays in the output folder."""
from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import shared.search.ml_search_subprocess as mss  # noqa: E402
import shared.search.worker_entry as we  # noqa: E402


def test_search_child_removes_kwargs_pickle(tmp_path, monkeypatch):
    kwargs_path = tmp_path / '.quadml_search_kwargs_1_abcd.pkl'
    kwargs_path.write_bytes(we._dumps({'output_folder': str(tmp_path)}))
    seen = {}

    def fake_search(mode, kwargs, result_path):
        seen['exists_during_search'] = kwargs_path.exists()
        seen['kwargs'] = kwargs
        return {'status': 'ok'}

    monkeypatch.setattr(we, '_configure_worker_runtime', lambda: None)
    monkeypatch.setattr(mss, 'run_ml_search_in_subprocess', fake_search)
    monkeypatch.setenv('QUADML_SEARCH_MODE', 'classification')
    monkeypatch.setenv('QUADML_SEARCH_KWARGS_PATH', str(kwargs_path))
    monkeypatch.setenv('QUADML_SEARCH_RESULT_PATH', str(tmp_path / 'result.json'))

    assert we.run_search_role() == 0
    assert seen['kwargs'] == {'output_folder': str(tmp_path)}
    assert seen['exists_during_search'] is False
    assert not kwargs_path.exists()
