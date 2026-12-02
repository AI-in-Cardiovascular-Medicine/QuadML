# -*- coding: utf-8 -*-
"""A stray missing marker in a censor-named 0/1 column does not cancel the
censor-name inversion."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
for p in (_CODE_DIR, _CODE_DIR / 'survival_analysis'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from survival_validation import infer_event_positive_for_column  # noqa: E402


@pytest.mark.parametrize('marker', ['?', '-', '.', 'none', 'missing', 'unknown', 'NA', ''])
def test_censor_column_with_missing_marker_stays_inverted(marker):
    values = ['0', '1', '1', '0', marker]
    assert infer_event_positive_for_column('censored', values) == 0


def test_outcome_words_still_keep_their_meaning():
    assert infer_event_positive_for_column('censored', ['dead', 'alive', '?']) == 1


def test_event_named_column_unchanged():
    assert infer_event_positive_for_column('event', ['0', '1', '?']) == 1
