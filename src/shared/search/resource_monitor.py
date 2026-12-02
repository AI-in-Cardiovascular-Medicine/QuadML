# -*- coding: utf-8 -*-
"""
psutil CPU/RAM samples for the GUI process tree (search child and loky workers).

ResourceMonitor.get_usage() sums RSS and CPU over the root PID, the search
subprocess, their descendants, and joblib/loky processes matched by command
line. App CPU is core-equivalents over logical cores. The module also kills
worker processes on Stop and provides the system RAM/CPU snapshot for the
adaptive throttle. Without psutil, ``available`` is False.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None  # type: ignore
    PSUTIL_AVAILABLE = False

_SAMPLE_INTERVAL_SEC = 0.35


class ResourceMonitor:
    """Sample application and system CPU/RAM via psutil."""

    def __init__(self, root_pid: Optional[int] = None):
        self._root_pid = root_pid or os.getpid()
        self._root_exe: Optional[str] = None
        self._root_create_time: Optional[float] = None
        self._warmed_up = False
        self._extra_root_pids: List[int] = []
        self._extra_lock = threading.Lock()

    def set_extra_root_pids(self, pids: Optional[List[Any]]) -> None:
        """Track additional process trees (e.g. ML search subprocess + loky children)."""
        cleaned: List[int] = []
        for pid in pids or []:
            try:
                value = int(pid)
            except (TypeError, ValueError):
                continue
            if value > 0 and value not in cleaned and value != self._root_pid:
                cleaned.append(value)
        with self._extra_lock:
            self._extra_root_pids = cleaned

    def get_extra_root_pids(self) -> List[int]:
        with self._extra_lock:
            return list(self._extra_root_pids)

    def _root_process(self) -> Optional[Any]:
        if not PSUTIL_AVAILABLE:
            return None
        try:
            return psutil.Process(self._root_pid)
        except psutil.NoSuchProcess:
            return None

    def _remember_root(self, root: Any) -> None:
        if self._root_exe is not None:
            return
        try:
            self._root_exe = os.path.normcase(root.exe())
            self._root_create_time = float(root.create_time())
        except (psutil.AccessDenied, psutil.NoSuchProcess, AttributeError):
            self._root_exe = os.path.normcase(sys.executable)
            self._root_create_time = None

    def _add_process_tree(self, related: Dict[int, Any], root_pid: int) -> None:
        try:
            root = psutil.Process(int(root_pid))
        except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError):
            return
        if root.pid not in related:
            related[root.pid] = root
        try:
            for child in root.children(recursive=True):
                related[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def _collect_related_processes(self) -> List[Any]:
        """
        Return the app process plus search/joblib workers and other child processes.

        Always includes any extra root PIDs (ML search subprocess) and their
        descendants so loky/combo workers are counted in CPU/RAM.
        """
        root = self._root_process()
        if root is None:
            return []

        self._remember_root(root)
        related: Dict[int, Any] = {root.pid: root}
        self._add_process_tree(related, self._root_pid)

        for extra_pid in self.get_extra_root_pids():
            self._add_process_tree(related, extra_pid)

        expanded = True
        while expanded:
            expanded = False
            for pid in list(related.keys()):
                try:
                    for child in psutil.Process(pid).children(recursive=False):
                        if child.pid not in related:
                            related[child.pid] = child
                            expanded = True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

        # Loky / joblib workers (and resource_tracker) on Windows sometimes attach
        # under a helper parent; also match by cmdline when the tree miss them.
        self._add_loky_joblib_processes(related)

        # macOS only: attach QuadML role siblings missed by ppid tree (no-op elsewhere).
        try:
            from shared.app.mac_modifications import mac_extend_related_processes
            mac_extend_related_processes(
                related,
                root_pid=int(self._root_pid),
                root_exe=self._root_exe,
                root_create_time=self._root_create_time,
                extra_root_pids=self.get_extra_root_pids(),
            )
        except Exception:
            pass

        if self._root_exe:
            known_pids: Set[int] = set(related.keys())
            try:
                for proc in psutil.process_iter(['pid', 'ppid', 'exe', 'create_time']):
                    info = proc.info
                    pid = info.get('pid')
                    exe = info.get('exe')
                    if pid is None or pid in known_pids or not exe:
                        continue
                    if os.path.normcase(exe) != self._root_exe:
                        continue
                    if self._root_create_time is not None:
                        create_time = info.get('create_time')
                        if create_time is not None and create_time < self._root_create_time - 2.0:
                            continue
                    ppid = info.get('ppid')
                    if ppid is None or not self._is_related_parent(int(ppid), known_pids):
                        continue
                    try:
                        related[int(pid)] = psutil.Process(int(pid))
                        known_pids.add(int(pid))
                    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError):
                        continue
            except Exception:
                pass

        alive: List[Any] = []
        for proc in related.values():
            try:
                if proc.is_running():
                    alive.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return alive

    def _add_loky_joblib_processes(self, related: Dict[int, Any]) -> None:
        """Attach loky/joblib worker processes that belong to this app session."""
        if not PSUTIL_AVAILABLE:
            return
        known_pids: Set[int] = set(related.keys())
        extra_roots = set(self.get_extra_root_pids())
        try:
            for proc in psutil.process_iter(['pid', 'ppid', 'name', 'cmdline', 'create_time', 'exe']):
                info = proc.info
                pid = info.get('pid')
                if pid is None or pid in known_pids:
                    continue
                cmdline_list = info.get('cmdline') or []
                try:
                    cmdline = ' '.join(str(part) for part in cmdline_list).lower()
                except Exception:
                    cmdline = ''
                name = str(info.get('name') or '').lower()
                is_workerish = (
                    'loky' in cmdline
                    or 'joblib' in cmdline
                    or 'resource_tracker' in cmdline
                    or 'loky' in name
                )
                if not is_workerish:
                    continue
                ppid = info.get('ppid')
                linked = False
                if ppid is not None and (
                    int(ppid) in known_pids
                    or int(ppid) in extra_roots
                    or self._is_related_parent(int(ppid), known_pids)
                ):
                    linked = True
                # Same interpreter as this app and started after the GUI.
                if not linked and self._root_exe and info.get('exe'):
                    try:
                        if os.path.normcase(info.get('exe')) == self._root_exe:
                            create_time = info.get('create_time')
                            if (
                                self._root_create_time is None
                                or (
                                    create_time is not None
                                    and create_time >= self._root_create_time - 2.0
                                )
                            ):
                                # Only claim when search tree is being tracked.
                                linked = bool(extra_roots)
                    except Exception:
                        linked = False
                if not linked:
                    continue
                try:
                    related[int(pid)] = psutil.Process(int(pid))
                    known_pids.add(int(pid))
                    # Pull in that worker's children too.
                    self._add_process_tree(related, int(pid))
                    known_pids.update(related.keys())
                except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError):
                    continue
        except Exception:
            pass

    def _is_related_parent(self, ppid: int, known_pids: Set[int], max_depth: int = 12) -> bool:
        if ppid in known_pids or ppid == self._root_pid:
            return True
        for extra in self.get_extra_root_pids():
            if ppid == extra:
                return True
        depth = 0
        current = ppid
        while current and depth < max_depth:
            if current in known_pids or current == self._root_pid:
                return True
            if current in set(self.get_extra_root_pids()):
                return True
            try:
                current = psutil.Process(current).ppid()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return False
            depth += 1
        return False

    def warmup(self) -> None:
        """Prime CPU counters before the first UI reading."""
        if not PSUTIL_AVAILABLE or self._warmed_up:
            return
        procs = self._collect_related_processes()
        psutil.cpu_percent(interval=None)
        for proc in procs:
            try:
                proc.cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        time.sleep(_SAMPLE_INTERVAL_SEC)
        self._warmed_up = True

    def _sample_cpu(self, procs: List[Any]) -> tuple[float, float]:
        """Block briefly, then return (app_cpu_sum_one_core_pct, system_cpu_pct)."""
        psutil.cpu_percent(interval=None)
        for proc in procs:
            try:
                proc.cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        time.sleep(_SAMPLE_INTERVAL_SEC)
        cpu_sum = 0.0
        for proc in procs:
            try:
                cpu_sum += float(proc.cpu_percent(interval=None) or 0.0)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        system_cpu_pct = float(psutil.cpu_percent(interval=None) or 0.0)
        return cpu_sum, system_cpu_pct

    def get_usage(self) -> Dict[str, Any]:
        """
        Returns usage dict with keys:
          available, app_cpu_pct, app_cores, app_ram_pct, app_ram_mb, app_ram_gb,
          system_cpu_pct, system_ram_pct, system_ram_used_gb, system_ram_total_gb,
          cpu_count, process_count, worker_count, message
        """
        if not PSUTIL_AVAILABLE:
            return {
                'available': False,
                'message': 'Install psutil to show CPU/RAM usage (pip install psutil)',
            }

        vm = psutil.virtual_memory()
        cpu_count = max(1, int(psutil.cpu_count(logical=True) or 1))
        procs = self._collect_related_processes()

        rss = 0
        # macOS: max of phys_footprint, USS and RSS (mac_process_memory_bytes); RSS elsewhere.
        try:
            from shared.app.mac_modifications import mac_process_memory_bytes
            _mem_bytes = mac_process_memory_bytes
        except Exception:
            def _mem_bytes(proc):  # type: ignore
                return int(proc.memory_info().rss)
        for proc in procs:
            try:
                rss += int(_mem_bytes(proc))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        cpu_sum, system_cpu_pct = self._sample_cpu(procs)
        # cpu_percent per process is % of one logical core; sum / 100 gives core-equivalents.
        app_cores = max(0.0, cpu_sum / 100.0)
        app_cpu_pct = min(100.0, (app_cores / float(cpu_count)) * 100.0)
        app_ram_pct = (rss / vm.total * 100.0) if vm.total else 0.0
        process_count = len(procs)
        # Extra processes beyond the GUI root (search subprocess, loky, etc.).
        worker_count = max(0, process_count - 1)

        return {
            'available': True,
            'app_cpu_pct': round(app_cpu_pct, 1),
            'app_cores': round(app_cores, 1),
            'app_ram_pct': round(app_ram_pct, 1),
            'app_ram_mb': rss / (1024 ** 2),
            'app_ram_gb': rss / (1024 ** 3),
            'system_cpu_pct': round(system_cpu_pct, 1),
            'system_ram_pct': round(float(vm.percent or 0.0), 1),
            'system_ram_used_gb': vm.used / (1024 ** 3),
            'system_ram_total_gb': vm.total / (1024 ** 3),
            'system_ram_available_gb': vm.available / (1024 ** 3),
            'cpu_count': cpu_count,
            'process_count': process_count,
            'worker_count': worker_count,
            'message': '',
        }

    def kill_worker_processes(self) -> int:
        """
        Force-kill joblib/loky (and nested) worker processes in the app tree.

        Does not kill the root GUI/process itself. Returns number of kill attempts.
        """
        if not PSUTIL_AVAILABLE:
            return 0
        root_pid = self._root_pid
        procs = [
            proc for proc in self._collect_related_processes()
            if getattr(proc, 'pid', None) != root_pid
        ]
        if not procs:
            try:
                procs = list(psutil.Process(root_pid).children(recursive=True))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                procs = []
        return self._terminate_processes(procs)

    @staticmethod
    def kill_process_tree(pid: Optional[int]) -> int:
        """Kill ``pid`` and all descendants. Returns number of kill attempts."""
        if not PSUTIL_AVAILABLE or not pid:
            return 0
        try:
            root = psutil.Process(int(pid))
        except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError):
            return 0
        procs = []
        try:
            procs.extend(root.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        procs.append(root)
        return ResourceMonitor._terminate_processes(procs)

    @staticmethod
    def _terminate_processes(procs: List[Any]) -> int:
        if not procs:
            return 0
        killed = 0
        for proc in procs:
            try:
                proc.terminate()
                killed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        _gone, alive = psutil.wait_procs(procs, timeout=0.5)
        for proc in alive:
            try:
                proc.kill()
                killed += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return killed

    @staticmethod
    def format_usage_label(usage: Dict[str, Any]) -> str:
        if not usage.get('available'):
            return usage.get('message', 'Resource monitor unavailable')

        return (
            f"CPU — App: {usage['app_cpu_pct']:.1f}%  |  System: {usage['system_cpu_pct']:.1f}%     "
            f"RAM — App: {usage['app_ram_gb']:.1f} GB ({usage['app_ram_pct']:.1f}%)  |  "
            f"System: {usage['system_ram_used_gb']:.1f} / {usage['system_ram_total_gb']:.1f} GB "
            f"({usage['system_ram_pct']:.1f}%)"
        )

    @staticmethod
    def format_usage_label_compact(usage: Dict[str, Any]) -> str:
        """
        Compact live usage line for the Procedure panel.

        'plan N×' is the Resource Usage budget (max simultaneous combinations).
        'busy ~X/Y cores' and 'live procs' are what is actually running now:
        they rise when combo workers are active, and stay low during prep.
        """
        if not usage.get('available'):
            msg = usage.get('message', 'N/A')
            return msg if len(msg) <= 40 else msg[:37] + '...'

        cpu_count = max(1, int(usage.get('cpu_count') or 1))
        app_cores = usage.get('app_cores')
        if app_cores is None:
            app_cores = (float(usage.get('app_cpu_pct') or 0.0) / 100.0) * cpu_count
        process_count = int(
            usage.get('process_count')
            if usage.get('process_count') is not None
            else max(1, int(usage.get('worker_count') or 0) + 1)
        )

        planned = usage.get('planned_parallel')
        try:
            planned_n = int(planned) if planned is not None else None
        except (TypeError, ValueError):
            planned_n = None

        if planned_n and planned_n > 0:
            cpu_part = (
                f"CPU busy ~{float(app_cores):.1f}/{cpu_count} cores "
                f"(app {usage['app_cpu_pct']:.0f}% / sys {usage['system_cpu_pct']:.0f}%) "
                f"· plan {planned_n}×"
            )
        else:
            cpu_part = (
                f"CPU busy ~{float(app_cores):.1f}/{cpu_count} cores "
                f"(app {usage['app_cpu_pct']:.0f}% / sys {usage['system_cpu_pct']:.0f}%)"
            )
        ram_part = (
            f"RAM app {usage['app_ram_gb']:.1f}G "
            f"(sys {usage['system_ram_used_gb']:.1f}/{usage['system_ram_total_gb']:.0f}G)"
        )
        parallel_part = f"{process_count} live procs"
        return f"{cpu_part} · {ram_part} · {parallel_part}"


def get_runtime_pressure_snapshot(
    monitor: Optional[ResourceMonitor] = None,
) -> Dict[str, Any]:
    """
    Lightweight snapshot for adaptive throttling (RAM drives outer, CPU drives inner).

    Returns a dict: ``available``, ``ram_used_pct`` and ``cpu_used_pct`` (system
    %, or None), ``ram_available_gb``, ``app_ram_pct``, ``app_cpu_pct`` (or None),
    ``timestamp`` and ``message``.
    """
    now = time.time()
    mon = monitor if monitor is not None else ResourceMonitor()
    # macOS only: attach search/worker siblings so Adaptive sees the same
    # tree as the GUI Resource chip.
    try:
        from shared.app.mac_modifications import mac_attach_snapshot_monitor_extra_roots
        mac_attach_snapshot_monitor_extra_roots(mon)
    except Exception:
        pass
    try:
        usage = mon.get_usage()
    except Exception as exc:
        return {
            'available': False,
            'ram_used_pct': None,
            'cpu_used_pct': None,
            'ram_available_gb': None,
            'app_ram_pct': None,
            'app_cpu_pct': None,
            'timestamp': now,
            'message': str(exc),
        }
    if not usage.get('available'):
        return {
            'available': False,
            'ram_used_pct': None,
            'cpu_used_pct': None,
            'ram_available_gb': None,
            'app_ram_pct': None,
            'app_cpu_pct': None,
            'timestamp': now,
            'message': str(usage.get('message') or 'Resource monitor unavailable'),
        }
    snap = {
        'available': True,
        'ram_used_pct': usage.get('system_ram_pct'),
        'cpu_used_pct': usage.get('system_cpu_pct'),
        'ram_available_gb': usage.get('system_ram_available_gb'),
        'app_ram_pct': usage.get('app_ram_pct'),
        'app_cpu_pct': usage.get('app_cpu_pct'),
        'timestamp': now,
        'message': '',
    }
    # macOS only: sanitize false-zero app RAM% and prefer max(system, app) CPU.
    try:
        from shared.app.mac_modifications import (
            mac_effective_app_ram_pct,
            mac_effective_cpu_used_pct,
        )
        snap['app_ram_pct'] = mac_effective_app_ram_pct(
            snap.get('app_ram_pct'), snap.get('ram_used_pct'),
        )
        snap['cpu_used_pct'] = mac_effective_cpu_used_pct(
            snap.get('cpu_used_pct'), snap.get('app_cpu_pct'),
        )
    except Exception:
        pass
    return snap
