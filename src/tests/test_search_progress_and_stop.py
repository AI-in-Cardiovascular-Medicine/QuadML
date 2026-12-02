# -*- coding: utf-8 -*-
"""Stop / progress reporting helpers."""
import time

from shared.search.resource_monitor import ResourceMonitor, PSUTIL_AVAILABLE
from shared.search.search_progress import (
    PROGRESS_SEARCH_BASE,
    PROGRESS_SEARCH_SPAN,
    SearchCancelledError,
    format_progress_status_text,
    init_search_progress,
    is_search_cancelled,
    ml_search_progress_percent,
    raise_if_search_cancelled,
    read_search_progress,
    report_adaptive_throttle_state,
    report_combination_finished,
    report_combination_started,
    report_search_post_combo_stage,
    request_search_cancel,
    run_combination_with_progress,
)


def _sleepy_leaf():
    time.sleep(30)


def _sleepy_parent_with_child():
    import multiprocessing as mp

    ctx = mp.get_context('spawn')
    child = ctx.Process(target=_sleepy_leaf, daemon=True)
    child.start()
    time.sleep(30)


def test_init_search_progress_includes_max_parallel(tmp_path):
    folder = str(tmp_path)
    init_search_progress(folder, 10, max_parallel=3)
    state = read_search_progress(folder)
    assert state['total'] == 10
    assert state['max_parallel'] == 3
    assert 'up to 3 at once' in state['step']
    text = format_progress_status_text(state)
    assert 'up to 3 at once' in text or 'Starting 10 combinations' in state['step']
    assert state.get('search_started_at')


def test_format_progress_shows_parallel_capacity():
    text = format_progress_status_text({
        'phase': 'ml_search',
        'step': 'Running model combination',
        'completed': 2,
        'total': 10,
        'running': ['A', 'B'],
        'max_parallel': 3,
    })
    assert '2/10 combinations done (20%)' in text
    assert '2 running' in text
    assert 'up to 3 at once' in text


def test_ml_search_progress_uses_search_span_not_half_bar():
    """Prep owns about 0-10%; search owns most of the bar, not just the 50-90% band."""
    state = {
        'phase': 'ml_search',
        'completed': 0,
        'total': 10,
        'running': [],
        'max_parallel': 4,
        'search_started_at': time.time(),
        'last_progress_at': time.time(),
    }
    pct0 = ml_search_progress_percent(state)
    assert pct0 == PROGRESS_SEARCH_BASE

    state['completed'] = 5
    pct_half = ml_search_progress_percent(state)
    expected = int(PROGRESS_SEARCH_BASE + PROGRESS_SEARCH_SPAN * 0.5)
    assert pct_half == expected
    assert pct_half < 60
    assert pct_half > 40

    state['completed'] = 10
    pct_done = ml_search_progress_percent(state)
    assert pct_done >= PROGRESS_SEARCH_BASE + int(PROGRESS_SEARCH_SPAN * 0.99)


def test_ml_search_progress_moves_while_combinations_running():
    """Bar should advance continuously while combos run, not only on finish."""
    t0 = 1_000_000.0
    state = {
        'phase': 'ml_search',
        'completed': 0,
        'total': 8,
        'running': ['A', 'B', 'C', 'D'],
        'max_parallel': 4,
        'search_started_at': t0,
        'last_progress_at': t0,
    }
    early = ml_search_progress_percent(state, now=t0 + 1.0)
    later = ml_search_progress_percent(state, now=t0 + 40.0)
    assert later > early
    assert later > PROGRESS_SEARCH_BASE
    assert later < PROGRESS_SEARCH_BASE + PROGRESS_SEARCH_SPAN * (4 / 8)


def test_progress_matches_parallel_batch_size(tmp_path):
    folder = str(tmp_path)
    init_search_progress(folder, 8, max_parallel=4)
    report_combination_started(folder, 'A')
    report_combination_started(folder, 'B')
    report_combination_started(folder, 'C')
    report_combination_started(folder, 'D')
    state = read_search_progress(folder)
    text = format_progress_status_text(state)
    assert '4 running' in text
    assert 'up to 4 at once' in text
    assert 'Running (4):' in text
    report_combination_finished(folder, 'A', success=True)
    state = read_search_progress(folder)
    assert state['completed'] == 1
    assert len(state['running']) == 3


def test_clustering_combo_labels_do_not_collide_across_models(tmp_path):
    """
    Clustering's 7-tuple combo_args (impute, impute_method, scale, FS, DR, model,
    estimator) must not be unpacked with the generic 5-tuple fallback, which
    labels every combo with the DR value ("None") instead of the model. Combos
    differing only in model would then collide, so one finishing would remove
    another still running from the "running" list and the Progress panel would
    look stuck.
    """
    from shared.search.search_progress import combination_label_from_combo

    base_args = ('mean', 'Simple Imputation', 'Standard Scaler', 'None', 'None')
    label_kmeans = combination_label_from_combo(
        'clustering', base_args + ('K-Means', object()),
    )
    label_spectral = combination_label_from_combo(
        'clustering', base_args + ('Spectral Clustering', object()),
    )
    assert label_kmeans != label_spectral
    assert 'K-Means' in label_kmeans
    assert 'Spectral Clustering' in label_spectral

    folder = str(tmp_path)
    init_search_progress(folder, 2, max_parallel=2)
    report_combination_started(folder, label_kmeans)
    report_combination_started(folder, label_spectral)
    report_combination_finished(folder, label_kmeans, success=True)
    state = read_search_progress(folder)
    # Finishing K-Means must not remove the still-running Spectral entry.
    assert state['running'] == [label_spectral]


def test_report_post_combo_stage_force_percent(tmp_path):
    """After combos finish, force_percent advances the bar before subprocess exit."""
    folder = str(tmp_path)
    init_search_progress(folder, 4, max_parallel=2)
    for label in ('A', 'B', 'C', 'D'):
        report_combination_started(folder, label)
        report_combination_finished(folder, label, success=True)

    report_search_post_combo_stage(
        folder,
        'Writing Final_Results.csv',
        detail='Merging combination metrics…',
        force_percent=92,
    )
    state = read_search_progress(folder)
    assert state['force_percent'] == 92
    assert state['step'] == 'Writing Final_Results.csv'
    assert 'Merging' in state.get('detail', '')
    assert state.get('running') == []
    pct = ml_search_progress_percent(state)
    assert pct == 92

    report_search_post_combo_stage(
        folder,
        'Shutting down search workers',
        force_percent=94,
    )
    state = read_search_progress(folder)
    assert ml_search_progress_percent(state) == 94


def test_force_percent_clamped_to_search_band():
    state = {
        'phase': 'ml_search',
        'force_percent': 99,
        'completed': 10,
        'total': 10,
    }
    # Caps at base+span-1 so finalize (95-100) remains for main_window.
    assert ml_search_progress_percent(state) == PROGRESS_SEARCH_BASE + PROGRESS_SEARCH_SPAN - 1


def test_request_cancel_marks_stopping(tmp_path):
    folder = str(tmp_path)
    init_search_progress(folder, 5, max_parallel=2)
    request_search_cancel(folder)
    assert is_search_cancelled(folder)
    state = read_search_progress(folder)
    assert state.get('step') == 'Stopping procedure'
    assert state.get('running') == []


def test_raise_if_search_cancelled(tmp_path):
    folder = str(tmp_path)
    raise_if_search_cancelled(folder)  # no-op
    request_search_cancel(folder)
    try:
        raise_if_search_cancelled(folder)
        assert False, 'expected SearchCancelledError'
    except SearchCancelledError:
        pass


def test_finished_callback_skipped_after_cancel(tmp_path):
    folder = str(tmp_path)
    init_search_progress(folder, 2, max_parallel=1)
    request_search_cancel(folder)

    class _Obj:
        output_folder = folder

    def _run(*_args):
        return {'ok': True}

    combo = ('mean', 'SimpleImputer', 'StandardScaler', 'PCA', 'Logistic', object())
    assert run_combination_with_progress(_Obj(), 'classification', combo, _run) is None
    state = read_search_progress(folder)
    assert state.get('step') == 'Stopping procedure'


def test_kill_nested_process_tree():
    """Stop must kill search workers and their children (outer parallelism)."""
    if not PSUTIL_AVAILABLE:
        return
    import multiprocessing as mp

    import psutil

    ctx = mp.get_context('spawn')
    # Not daemonic: a daemonic process may not start children.
    parent = ctx.Process(target=_sleepy_parent_with_child, daemon=False)
    parent.start()
    assert parent.pid is not None
    children = []
    for _ in range(50):
        time.sleep(0.1)
        children = psutil.Process(parent.pid).children(recursive=True)
        if children:
            break
    assert children, 'parent did not start its child'
    ResourceMonitor.kill_process_tree(parent.pid)
    parent.join(3)
    for pid in [parent.pid] + [c.pid for c in children]:
        try:
            assert psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            pass


def test_report_adaptive_throttle_state_fields(tmp_path):
    folder = str(tmp_path)
    init_search_progress(folder, 8, max_parallel=10)
    report_adaptive_throttle_state(folder, {
        'adaptive_outer_current': 8,
        'adaptive_outer_target': 10,
        'adaptive_inner_current': 3,
        'adaptive_reason': 'RAM near configured budget',
        'adaptive_last_action': 'decrease',
        'adaptive_ram_ratio': 1.01,
        'adaptive_cpu_ratio': 0.85,
        'adaptive_n_decreases': 2,
        'adaptive_n_increases': 0,
    })
    state = read_search_progress(folder)
    assert state['adaptive_outer_current'] == 8
    assert state['adaptive_outer_target'] == 10
    assert state['adaptive_inner_current'] == 3
    assert state['adaptive_cpu_ratio'] == 0.85
    assert state['max_parallel'] == 8
    assert state['adaptive_last_action'] == 'decrease'
    assert state['adaptive_n_decreases'] == 2


def test_format_progress_includes_adaptive_line(tmp_path):
    folder = str(tmp_path)
    init_search_progress(folder, 5, max_parallel=10)
    report_adaptive_throttle_state(folder, {
        'adaptive_outer_current': 9,
        'adaptive_outer_target': 10,
        'adaptive_inner_current': 2,
        'adaptive_reason': 'CPU near configured budget',
        'adaptive_last_action': 'decrease',
        'adaptive_ram_ratio': 0.80,
        'adaptive_cpu_ratio': 1.02,
    })
    text = format_progress_status_text(read_search_progress(folder))
    assert 'Adaptive parallelism: 9/10×2 at once' in text
    assert 'decrease' in text
    assert 'CPU 1.02' in text
    assert 'RAM 0.80' in text
    assert 'CPU near configured budget' in text
