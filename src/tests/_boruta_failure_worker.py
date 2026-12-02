# -*- coding: utf-8 -*-
"""Worker helpers for test_pipeline_cache_boruta_failure (importable by subprocesses)."""
import os


def failing_step(X, counter_path):
    with open(counter_path, 'a', encoding='utf-8') as handle:
        handle.write(f'{os.getpid()}\n')
    from shared.pipeline.feature_selector import BorutaNoFeatureError
    raise BorutaNoFeatureError('Boruta confirmed no feature (worker test)')


def call_cached(cache_dir, X, counter_path):
    import sys
    code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from shared.pipeline import pipeline_cache as pc
    cached = pc.make_pipeline_memory(cache_dir).cache(failing_step)
    try:
        cached(X, counter_path)
    except Exception as exc:
        return type(exc).__name__
    return 'no error'
