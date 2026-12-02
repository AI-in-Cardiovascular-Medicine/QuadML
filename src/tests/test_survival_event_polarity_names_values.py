# -*- coding: utf-8 -*-
"""Event polarity: negated censor names are event columns; outcome words are never
inverted by the column name."""
from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _path in (_CODE_DIR, os.path.join(_CODE_DIR, 'survival_analysis')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from survival_validation import infer_event_positive_for_column, resolve_event_positive  # noqa: E402

ZERO_ONE = pd.Series([0, 1, 1, 0])
WORDS = pd.Series(['dead', 'alive', 'dead', None])


@pytest.mark.parametrize('name', ['censored', 'censor', 'is_censored', 'Censoring'])
def test_censor_names_invert_numeric_codes(name):
    assert infer_event_positive_for_column(name, ZERO_ONE) == 0
    assert infer_event_positive_for_column(name) == 0


@pytest.mark.parametrize('name', ['uncensored', 'non_censored', 'not_censored', 'Not-Censored', 'noncensored'])
def test_negated_censor_names_are_event_columns(name):
    assert infer_event_positive_for_column(name, ZERO_ONE) == 1
    assert infer_event_positive_for_column(name) == 1


@pytest.mark.parametrize('name', ['censored', 'uncensored', 'status', 'event'])
def test_outcome_words_never_inverted_by_name(name):
    assert infer_event_positive_for_column(name, WORDS) == 1


def test_numeric_strings_still_follow_the_name():
    assert infer_event_positive_for_column('censored', pd.Series(['0', '1', '1'])) == 0


def test_user_override_wins():
    assert resolve_event_positive('uncensored', override=0, values=ZERO_ONE) == 0
    assert resolve_event_positive('censored', override=1, values=ZERO_ONE) == 1


def test_censor_named_yes_no_codes_follow_the_name():
    # "censored = yes" means censored, like 1/0 codes; real outcome words do not.
    import pandas as pd
    from survival_validation import resolve_event_positive

    for vals in (['yes', 'no'], ['True', 'False'], ['Y', 'N'], ['positive', 'negative']):
        assert resolve_event_positive('censored', values=pd.Series(vals * 3)) == 0, vals
        assert resolve_event_positive('status', values=pd.Series(vals * 3)) == 1, vals
    assert resolve_event_positive('censored', values=pd.Series(['dead', 'alive'] * 3)) == 1
    assert resolve_event_positive('censored', values=pd.Series(['event', 'censored'] * 3)) == 1
