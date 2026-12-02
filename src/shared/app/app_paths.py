# -*- coding: utf-8 -*-
"""Writable per-user paths for installed (frozen) and source runs."""
from __future__ import annotations

import os
import sys
import tempfile


def quadml_user_data_dir() -> str:
    """Per-user folder for caches and temp files (writable without admin)."""
    if sys.platform == 'darwin':
        base = os.path.join(os.path.expanduser('~'), 'Library', 'Application Support')
    else:
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~') or tempfile.gettempdir()
    path = os.path.join(base, 'QuadML')
    os.makedirs(path, exist_ok=True)
    return path


def pycox_data_dir() -> str:
    """
    Writable folder for pycox datasets.

    pycox creates datasets/data next to its package by default. Under a
    Program Files install that path is read-only and crashes on import.
    pycox honors PYCOX_DATA_DIR when set before ``import pycox``.
    """
    path = os.path.join(quadml_user_data_dir(), 'pycox_data')
    os.makedirs(path, exist_ok=True)
    return path


def ensure_pycox_writable_data_dir() -> str:
    """Set PYCOX_DATA_DIR if unset; return the effective directory."""
    existing = os.environ.get('PYCOX_DATA_DIR')
    if existing:
        os.makedirs(existing, exist_ok=True)
        return existing
    path = pycox_data_dir()
    os.environ['PYCOX_DATA_DIR'] = path
    return path
