# -*- coding: utf-8 -*-
"""User More Configs pins stay fixed inside the searched space."""
from __future__ import annotations

import os
import sys
import unittest

_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from shared.gui.hyperparameter_tuning_gui import pin_user_params_in_search_space  # noqa: E402


class TestPinUserParamsInSearchSpace(unittest.TestCase):
    def test_pinned_key_becomes_one_value_list(self):
        space = {
            'classifier__C': [0.1, 1.0, 10.0],
            'classifier__penalty': ['l1', 'l2'],
        }
        out = pin_user_params_in_search_space(space, {'classifier__C': 1.0})
        self.assertEqual(out['classifier__C'], [1.0])
        self.assertEqual(out['classifier__penalty'], ['l1', 'l2'])
        self.assertEqual(space['classifier__C'], [0.1, 1.0, 10.0])

    def test_list_of_branches(self):
        space = [
            {'classifier__C': [0.1, 1.0], 'classifier__solver': ['lbfgs']},
            {'classifier__C': [0.1, 1.0], 'classifier__solver': ['liblinear']},
        ]
        out = pin_user_params_in_search_space(space, {'classifier__C': 0.1})
        self.assertEqual(out[0]['classifier__C'], [0.1])
        self.assertEqual(out[1]['classifier__C'], [0.1])
        self.assertEqual(out[0]['classifier__solver'], ['lbfgs'])

    def test_none_pin_is_kept(self):
        # Unlimited depth chosen in More Configs must not be searched over.
        for key in ('classifier__max_depth', 'regressor__max_depth'):
            space = {key: [None, 5, 10, 20], 'other': [1, 2]}
            out = pin_user_params_in_search_space(space, {key: None})
            self.assertEqual(out[key], [None])
            self.assertEqual(out['other'], [1, 2])

    def test_empty_user_params_leave_space(self):
        space = {'regressor__alpha': [0.1, 1.0]}
        out = pin_user_params_in_search_space(space, {})
        self.assertEqual(out, space)
        self.assertIs(out, space)

    def test_unknown_pin_is_not_added(self):
        space = {'classifier__C': [0.1, 1.0]}
        out = pin_user_params_in_search_space(space, {'classifier__max_iter': 50})
        self.assertNotIn('classifier__max_iter', out)
        self.assertEqual(out['classifier__C'], [0.1, 1.0])


if __name__ == '__main__':
    unittest.main()
