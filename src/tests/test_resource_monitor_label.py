# -*- coding: utf-8 -*-
"""Resource monitor label clarity and process-tree tracking."""
from __future__ import annotations

import ast
import os

from shared.search.resource_monitor import ResourceMonitor, PSUTIL_AVAILABLE


def test_compact_label_shows_busy_vs_plan():
    text = ResourceMonitor.format_usage_label_compact({
        'available': True,
        'app_cpu_pct': 12.0,
        'app_cores': 0.9,
        'system_cpu_pct': 60.0,
        'app_ram_gb': 1.0,
        'system_ram_used_gb': 14.8,
        'system_ram_total_gb': 16.0,
        'cpu_count': 8,
        'process_count': 2,
        'worker_count': 1,
        'planned_parallel': 7,
    })
    assert 'workers' not in text.lower()
    assert 'busy ~0.9/8 cores' in text
    assert 'plan 7×' in text
    assert 'RAM app 1.0G' in text
    assert 'sys 14.8/16G' in text
    assert '2 live procs' in text


def test_compact_label_without_plan():
    text = ResourceMonitor.format_usage_label_compact({
        'available': True,
        'app_cpu_pct': 5.0,
        'app_cores': 0.4,
        'system_cpu_pct': 10.0,
        'app_ram_gb': 0.5,
        'system_ram_used_gb': 3.0,
        'system_ram_total_gb': 16.0,
        'cpu_count': 8,
        'process_count': 1,
        'worker_count': 0,
    })
    assert 'live procs' in text
    assert 'plan' not in text
    assert 'busy ~0.4/8 cores' in text


def test_set_extra_root_pids_filters_invalid():
    mon = ResourceMonitor(root_pid=1)
    mon.set_extra_root_pids([None, 'abc', 0, -1, 42, 42, 1])
    assert mon.get_extra_root_pids() == [42]


def test_get_usage_includes_process_and_core_fields():
    if not PSUTIL_AVAILABLE:
        return
    usage = ResourceMonitor().get_usage()
    assert usage['available'] is True
    assert 'app_cores' in usage
    assert 'process_count' in usage
    assert usage['process_count'] >= 1
    assert usage['worker_count'] == max(0, usage['process_count'] - 1)


def test_ml_search_subprocess_is_not_daemonic():
    """
    Daemon search processes cannot spawn loky workers, so they use about 1 core / 2 procs.
    main_window must start the search Process with daemon=False.
    """
    main_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'main_window.py',
    )
    with open(main_path, encoding='utf-8') as fh:
        source = fh.read()
    tree = ast.parse(source)
    found_false = False
    found_true = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Process(..., daemon=False/True)
        func = node.func
        name = ''
        if isinstance(func, ast.Attribute):
            name = func.attr
        elif isinstance(func, ast.Name):
            name = func.id
        if name != 'Process':
            continue
        for kw in node.keywords:
            if kw.arg != 'daemon':
                continue
            if isinstance(kw.value, ast.Constant):
                if kw.value.value is False:
                    found_false = True
                if kw.value.value is True:
                    # Allow daemon=True only outside MLSearchWorkerThread.run
                    found_true = True
    assert found_false, 'ML search Process must use daemon=False so loky can spawn workers'
    # Ensure the search entry uses False (source contains daemon=False near run_ml_search)
    assert 'daemon=False' in source
    assert 'run_ml_search_in_subprocess' in source
