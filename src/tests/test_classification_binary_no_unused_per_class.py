# -*- coding: utf-8 -*-
"""Binary eval must not compute unused per-class Precision/Recall/F1."""
from __future__ import annotations

import ast
import inspect
import sys
import textwrap
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))


def _is_problem_type_binary_compare(test: ast.AST) -> bool:
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Attribute)
        and test.left.attr == 'problem_type'
        and any(
            isinstance(c, ast.Constant) and c.value == 'binary'
            for c in test.comparators
        )
    )


def _binary_branch_calls_average_none(fn_src: str) -> bool:
    """True if any ``problem_type == 'binary'`` body calls score(..., average=None)."""
    tree = ast.parse(textwrap.dedent(fn_src))
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    for node in ast.walk(fn):
        if not isinstance(node, ast.If) or not _is_problem_type_binary_compare(node.test):
            continue
        for body_stmt in node.body:
            for sub in ast.walk(body_stmt):
                if not isinstance(sub, ast.Call):
                    continue
                for kw in sub.keywords:
                    if (
                        kw.arg == 'average'
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is None
                    ):
                        return True
    return False


class TestBinaryNoUnusedPerClassMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from classification import search_classification as mod

        cls.mod = mod

    def test_binary_branches_skip_average_none_scores(self):
        for name in ('evaluate_on_train', 'evaluate_on_test', 'evaluate_on_external'):
            src = inspect.getsource(getattr(self.mod.SearchMethod, name))
            self.assertFalse(
                _binary_branch_calls_average_none(src),
                f'{name}: binary branch still calls precision/recall/f1 with average=None',
            )

if __name__ == '__main__':
    unittest.main()
