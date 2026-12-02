# -*- coding: utf-8 -*-
"""git_commit is the QuadML sources' commit, whatever the working directory."""
import os
import subprocess

import pytest

from shared.results import environment_manifest as em


def test_commit_independent_of_working_directory(tmp_path, monkeypatch):
    source_dir = os.path.dirname(os.path.abspath(em.__file__))
    expected = subprocess.run(
        ['git', '-C', source_dir, 'rev-parse', 'HEAD'], capture_output=True, text=True,
    )
    if expected.returncode != 0:
        pytest.skip('QuadML sources are not a git checkout')
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=False)
    monkeypatch.chdir(tmp_path)
    assert em._git_commit_hash() == expected.stdout.strip()
