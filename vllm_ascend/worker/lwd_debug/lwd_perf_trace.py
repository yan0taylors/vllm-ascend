# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""[LWD][azy] performance trace of the LWD decode step (debug branch only).

Enabled once per process by ``VLLM_LWD_PERF_TRACE=1``; when disabled every
entry point returns at its first statement. The lines go through
``lwd_azy_logger`` and do not depend on ``VLLM_LWD_LOG_LEVEL``.

Cloud worker (and a centralized run, role ``base``): the driver rank logs one
line per step, every rank a five-second summary. A step's interval is split
into device time measured with NPU events,

    fwd    the model forward
    tail   the sample, drafter and DOWN collect kernels; under async
           scheduling they run after the next step's forward
    gap    device idle between one step's tail and the next forward

and into host phases (wall time on the worker thread),

    pro    execute_model entry to _update_states: LWD housekeeping, data-plane reap
    upd    _update_states             inp    _prepare_inputs
    pre    _prepare_inputs return to the forward launch
    fwdc   the forward launch call    out    launch return to execute_model return
    smp    the worker's sample_tokens, the LWD DOWN collect (col) and the
           DOWN send submission (send) included
    ta     turnarounds between two worker calls

``blk`` lists where the worker thread waited inside a step (a pinned staging
ring synchronization, the host staging lock, ...) and ``ring`` counts the
ring waits that hit an event the same step had recorded: the signature of a
ring too shallow for the number of edges in the batch.

Edge worker, a five-second summary: the engine loop share handed over by the
engine, the c2e queue wait, the DOWN frame wait, lm_head, the rank replay,
the EMBED batches and the data-plane send latency, per cloud connection.

Every summary adds the CPU affinity, thread CPU shares, the traced threads'
run-queue wait, the host CPU pressure (``/proc``) and leaf-frame samples of
the traced threads taken by a sampler thread. These report on Linux only.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from functools import wraps
from math import fsum
from statistics import fmean
from typing import Any

from vllm import envs
from vllm.lwd_logger import lwd_azy_logger
from vllm.v1.lwd_control.lwd_control_diag.lwd_azy_trace import (
    lwd_azy_config_fields,
    lwd_azy_key_values,
)

_ENABLED = bool(getattr(envs, "VLLM_LWD_PERF_TRACE", False))
_TAG = "[LWD][azy]"
_REPORT_INTERVAL_S = 5.0
_RECENT_STEPS = 6
_MAX_TRACKED = 4096
_TOP_THREADS = 8
_BLOCK_PREFIX = "blk."
_RING_BLOCK = "ring"
_STACK_INTERVAL_S = 0.01
_STACK_FREE_LAG_S = 0.0015
_STACK_HELD_LAG_S = 0.006
_STACK_STATES = ("free", "py", "hog")
_STACK_TOP_SITES = 6
_CLOCK_TICKS_FALLBACK = 100.0
_MS = 1000.0
_NS = 1e9
_WRAPPED = "_lwd_azy_wrapped"
_STEP_PHASES = (
    "pro",
    "upd",
    "inp",
    "pre",
    "fwdc",
    "out",
    "smp",
    "ta",
    "col",
    "send",
    "cpu",
)


def lwd_perf_trace_enabled() -> bool:
    """Whether ``VLLM_LWD_PERF_TRACE`` turned the trace on in this process."""
    return _ENABLED


def _read_proc(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def _proc_field(path: str, prefix: str) -> str:
    text = _read_proc(path)
    if text is None:
        return "n/a"
    for line in text.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return "n/a"


def _cpus_allowed() -> str:
    return _proc_field("/proc/self/status", "Cpus_allowed_list:")


def _locked_memory_mb() -> str:
    """Locked memory of this process in MiB; pinned staging is counted here."""
    value = _proc_field("/proc/self/status", "VmLCK:").split()
    try:
        return f"{int(value[0]) / 1024.0:.0f}"
    except (ValueError, IndexError):
        return "n/a"


def _cpu_pressure() -> str:
    """``some avg10`` of ``/proc/pressure/cpu``: the share of time some task
    of the host was stalled waiting for a CPU."""
    text = _read_proc("/proc/pressure/cpu") or ""
    for line in text.splitlines():
        if line.startswith("some"):
            for item in line.split()[1:]:
                if item.startswith("avg10="):
                    return item[len("avg10=") :]
    return "n/a"


def _loadavg() -> str:
    text = _read_proc("/proc/loadavg") or ""
    return text.split()[0] if text else "n/a"


def _clock_ticks() -> float:
    try:
        return float(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, ValueError, OSError):
        return _CLOCK_TICKS_FALLBACK


def _thread_cpu_totals() -> dict[int, tuple[int, str]]:
    """CPU clock ticks per thread of this process: ``tid -> (ticks, comm)``."""
    totals: dict[int, tuple[int, str]] = {}
    base = "/proc/self/task"
    try:
        tids = os.listdir(base)
    except OSError:
        return totals
    for entry in tids:
        text = _read_proc(f"{base}/{entry}/stat")
        if text is None:
            continue
        left, sep, right = text.partition(")")
        fields = right.split()
        # fields[0] is the state (stat field 3); utime is field 14, stime 15.
        if not sep or len(fields) < 13:
            continue
        try:
            total = int(fields[11]) + int(fields[12])
        except ValueError:
            continue
        totals[int(entry)] = (total, left.partition("(")[2])
    return totals


def _thread_schedstat(tid: int) -> tuple[float, float] | None:
    """``(on-cpu ns, run-queue wait ns)`` of one thread."""
    parts = (_read_proc(f"/proc/self/task/{tid}/schedstat") or "").split()
    if len(parts) < 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def _stat(values: list[float] | tuple[float, ...]) -> str:
    """``mean/p50/p99/max`` in the unit of the samples, or ``na``."""
    if not values:
        return "na"
    ordered = sorted(values)

    def at(fraction: float) -> float:
        return ordered[int(fraction * (len(ordered) - 1) + 0.5)]

    return f"{fmean(ordered):.1f}/{at(0.5):.1f}/{at(0.99):.1f}/{ordered[-1]:.1f}"


def _elapsed_ms(start: Any, end: Any) -> float:
    """Device milliseconds between two completed NPU events, else ``nan``."""
    try:
        return float(start.elapsed_time(end))
    except Exception:  # noqa: BLE001  a diagnostic must never break the step
        return float("nan")


def _frame_site(frame: Any) -> str:
    """``module:function:line`` of the innermost Python frame."""
    while frame is not None and frame.f_back is not None:
        frame = frame.f_back
    if frame is None:
        return "no-frame"
    code = frame.f_code
    return f"{os.path.basename(code.co_filename)[:-3]}:{code.co_name}:{frame.f_lineno}"


def _block_text(blocks: dict[str, float]) -> str:
    """``site=ms`` sorted by total; ``-`` when nothing was recorded."""
    if not blocks:
        return "-"
    ranked = sorted(blocks.items(), key=lambda item: item[1], reverse=True)
    return " ".join(f"{site}={total:.1f}" for site, total in ranked)


def _timed(cls: type, method: str, site: str) -> None:
    """Report the wall time of ``cls.method`` as block ``site``."""
    original = getattr(cls, method, None)
    if original is None or getattr(original, _WRAPPED, False):
        return

    @wraps(original)
    def timed(this: Any, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return original(this, *args, **kwargs)
        finally:
            lwd_perf_trace().note_block(site, time.perf_counter() - started)

    setattr(timed, _WRAPPED, True)
    setattr(cls, method, timed)


class _Window:
    """Samples and counters gathered over one report interval."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.samples: dict[str, list[float]] = {}

    def reset(self) -> None:
        self.counts.clear()
        self.samples.clear()

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    def add(self, key: str, value: float) -> None:
        if value == value:  # NaN never enters a statistic
            self.samples.setdefault(key, []).append(value)

    def stat(self, key: str) -> str:
        return _stat(self.samples.get(key, ()))

    def blocks(self) -> str:
        """``site=total_ms/count`` of every block site, largest total first."""
        sites = [
            (fsum(values), key[len(_BLOCK_PREFIX) :], len(values))
            for key, values in self.samples.items()
            if key.startswith(_BLOCK_PREFIX)
        ]
        sites.sort(reverse=True)
        return " ".join(f"{site}={total:.0f}/{count}" for total, site, count in sites) or "-"


class _StackSampler:
    """Samples the leaf Python frame of the traced threads.

    A tick that woke up on time found the GIL free: the traced thread was
    blocked in a call that released it (``free``). A delayed tick found the
    GIL held: the traced thread was running Python (``py``), or some thread
    was inside a long call that kept the GIL (``hog``).
    """

    def __init__(self) -> None:
        self._tids: dict[int, str] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._taken = 0
        self._sites: dict[str, dict[str, int]] = {}

    def watch(self, tid: int, name: str) -> bool:
        """Return True when ``tid`` is new to the sampler."""
        if tid in self._tids:
            return False
        self._tids[tid] = name
        return True

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="lwd-azy-sampler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        deadline = time.perf_counter() + _STACK_INTERVAL_S
        while not self._stop.wait(_STACK_INTERVAL_S):
            lag = time.perf_counter() - deadline
            deadline = time.perf_counter() + _STACK_INTERVAL_S
            frames = sys._current_frames()
            for tid, name in list(self._tids.items()):
                self._take(name, _frame_site(frames.get(tid)), lag)

    def _take(self, thread: str, site: str, lag: float) -> None:
        if lag < _STACK_FREE_LAG_S:
            state = "free"
        elif lag < _STACK_HELD_LAG_S:
            state = "py"
        else:
            state = "hog"
        with self._lock:
            self._taken += 1
            states = self._sites.setdefault(f"{thread}:{site}", {})
            states[state] = states.get(state, 0) + 1

    def report(self, elapsed_s: float) -> str:
        """``n=taken/expected free=..% py=..% hog=..% | thread@site=f/py/hog``."""
        with self._lock:
            taken, sites = self._taken, self._sites
            self._taken, self._sites = 0, {}
        threads = max(len(self._tids), 1)
        expected = int(elapsed_s / _STACK_INTERVAL_S)
        if not taken:
            return f"n=0/{expected}"
        totals = {state: 0 for state in _STACK_STATES}
        for states in sites.values():
            for state, count in states.items():
                totals[state] += count
        share = " ".join(f"{state}={100.0 * totals[state] / taken:.0f}%" for state in _STACK_STATES)
        ranked = sorted(sites.items(), key=lambda item: fsum(item[1].values()), reverse=True)
        top = " ".join(
            f"{site.replace(':', '@', 1)}=" + "/".join(str(states.get(state, 0)) for state in _STACK_STATES)
            for site, states in ranked[:_STACK_TOP_SITES]
        )
        return f"n={taken // threads}/{expected} {share} | {top}"


class _Step:
    """One worker step: the batch of an ``execute_model`` call and the
    ``sample_tokens`` call that harvested it."""

    __slots__ = (
        "index",
        "epoch",
        "graph",
        "mixed",
        "reqs",
        "toks",
        "pad",
        "edges",
        "rows",
        "new",
        "fin",
        "preempt",
        "blocks",
        "ring_waits",
        "ring_same_step",
        "enter",
        "thread_enter",
        "wall_ms",
        "cpu_ms",
        "ta_ms",
        "upd_started",
        "inp_done",
        "fwd_a_host",
        "fwd_b_host",
        "sample_entered",
        "tail_c_host",
        "sampled",
        "pro_ms",
        "upd_ms",
        "inp_ms",
        "pre_ms",
        "fwdc_ms",
        "out_ms",
        "smp_ms",
        "col_ms",
        "send_ms",
        "fwd_a",
        "fwd_b",
        "tail_c",
        "fwd_ms",
        "tail_ms",
        "gap_ms",
        "device_done",
    )

    def __init__(self, index: int, scheduler_output: Any, spec_tokens: int) -> None:
        self.index = index
        self.epoch = time.time()
        counts: dict[str, int] = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        self.reqs = len(counts)
        self.toks = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        # Under speculative decoding a running request schedules
        # 1 + num_speculative_tokens rows; longer segments are prompt rows.
        self.mixed = any(int(n) > spec_tokens for n in counts.values())
        self.new = len(getattr(scheduler_output, "scheduled_new_reqs", ()) or ())
        self.fin = len(getattr(scheduler_output, "finished_req_ids", ()) or ())
        self.preempt = len(getattr(scheduler_output, "preempted_req_ids", ()) or ())
        self.graph = "-"
        self.pad = 0
        self.edges = 0
        self.rows = 0
        self.blocks: dict[str, float] = {}
        self.ring_waits = 0
        self.ring_same_step = 0
        self.enter = time.perf_counter()
        self.thread_enter = time.thread_time()
        self.wall_ms = float("nan")
        self.cpu_ms = float("nan")
        self.ta_ms = 0.0
        self.upd_started = 0.0
        self.inp_done = 0.0
        self.fwd_a_host = 0.0
        self.fwd_b_host = 0.0
        self.sample_entered = 0.0
        self.tail_c_host = 0.0
        self.sampled = False
        self.pro_ms = float("nan")
        self.upd_ms = float("nan")
        self.inp_ms = float("nan")
        self.pre_ms = float("nan")
        self.fwdc_ms = float("nan")
        self.out_ms = float("nan")
        self.smp_ms = float("nan")
        self.col_ms = float("nan")
        self.send_ms = float("nan")
        self.fwd_a = None
        self.fwd_b = None
        self.tail_c = None
        self.fwd_ms = float("nan")
        self.tail_ms = float("nan")
        self.gap_ms = float("nan")
        self.device_done = False


class LwdPerfTrace:
    """Process-wide collector behind the ``[LWD][azy]`` worker lines."""

    def __init__(self) -> None:
        self.role = "?"
        self.rank = -1
        self._installed = False
        self._verbose = False
        self._step_index = 0
        self._current: _Step | None = None
        self._sampling: _Step | None = None
        self._recent: deque[_Step] = deque(maxlen=_RECENT_STEPS)
        self._last_rpc_exit = 0.0
        self._runner_sample_done = 0.0
        self._down_frames = (0, 0)
        self._decode = _Window()
        self._mixed = _Window()
        self._edge = _Window()
        self._edge_connections: dict[str, _Window] = {}
        self._transfers: dict[str, _Window] = {}
        self._transfer_lock = threading.Lock()
        self._transfer_submit: dict[int, tuple[str, float]] = {}
        self._notify_times: dict[tuple[int, int, int], float] = {}
        self._ring_events: dict[tuple[str, int], int] = {}
        self._last_report = time.perf_counter()
        self._thread_totals: dict[int, tuple[int, str]] = {}
        self._thread_sampled = self._last_report
        self._clock_ticks = _clock_ticks()
        self._schedstats: dict[str, tuple[float, float]] = {}
        self._tids: dict[str, int] = {}
        self._sampler = _StackSampler()
        self.last_collect_ms = float("nan")

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_role(self, role: str, rank: int, vllm_config: Any = None) -> None:
        """Label this process once and install the wrappers of its role; a
        later call keeps the first role."""
        if not _ENABLED or self.role != "?":
            return
        self.role = role
        self.rank = rank
        # Every rank reports the five-second summary; only the driver rank
        # (the host of the data-plane threads) logs each step and is sampled.
        self._verbose = rank == 0
        fields = lwd_azy_config_fields(vllm_config)
        fields.update(self._platform_fields())
        lwd_azy_logger.info(
            "%s trace-on role=%s rank=%d pid=%d cpus=%s %s",
            _TAG,
            role,
            rank,
            os.getpid(),
            _cpus_allowed(),
            lwd_azy_key_values(fields),
        )
        if role in ("cloud", "base"):
            self._install_step(role)
        from vllm_ascend.distributed.lwd_data_plane.lwd_data_plane import (
            LwdDataPlane,
        )

        _timed(LwdDataPlane, "poll_completions", "poll")

    def _platform_fields(self) -> dict[str, Any]:
        from vllm_ascend.platform import get_ascend_config

        return {
            "cpu_binding": get_ascend_config().enable_cpu_binding,
            "omp": os.environ.get("OMP_NUM_THREADS"),
            "ucx": {key: value for key, value in os.environ.items() if key.startswith("UCX_")},
        }

    def _install_step(self, role: str) -> None:
        """Time the worker's execute_model / sample_tokens from the outside,
        so a centralized run and the LWD cloud report the same numbers."""
        if self._installed:
            return
        self._installed = True
        if role == "cloud":
            from vllm_ascend.worker.lwd_cloud_model.lwd_cloud_model_runner import (
                LwdCloudModelRunner,
            )
            from vllm_ascend.worker.lwd_cloud_model.lwd_cloud_worker import (
                LwdCloudWorker,
            )

            worker_cls: type = LwdCloudWorker
            runner_cls: type = LwdCloudModelRunner
            blocks = (
                (worker_cls, "_lwd_cloud_flush_finished", "flush_fin"),
                (runner_cls, "_lwd_rewind_preempted_requests", "rewind"),
                (runner_cls, "_lwd_harvest_up_batches", "up_harvest"),
            )
        else:
            from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
            from vllm_ascend.worker.worker import NPUWorker

            worker_cls = NPUWorker
            runner_cls = NPUModelRunner
            blocks = ()
        self._wrap_worker(worker_cls)
        self._wrap_runner(runner_cls)
        for cls, method, site in blocks:
            _timed(cls, method, site)

    def _wrap_worker(self, cls: type) -> None:
        trace = self
        original_execute = cls.execute_model
        original_sample = cls.sample_tokens

        @wraps(original_execute)
        def execute_model(worker: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
            runner = getattr(worker, "model_runner", None)
            trace.step_enter(scheduler_output, int(getattr(runner, "num_spec_tokens", 0) or 0) + 1)
            try:
                return original_execute(worker, scheduler_output, *args, **kwargs)
            finally:
                trace.execute_returned()

        @wraps(original_sample)
        def sample_tokens(worker: Any, *args: Any, **kwargs: Any) -> Any:
            trace.sample_entered()
            try:
                return original_sample(worker, *args, **kwargs)
            finally:
                trace.sample_returned()

        for name, wrapped in (("execute_model", execute_model), ("sample_tokens", sample_tokens)):
            setattr(wrapped, _WRAPPED, True)
            setattr(cls, name, wrapped)

    def _wrap_runner(self, cls: type) -> None:
        trace = self
        originals = {
            name: getattr(cls, name)
            for name in ("_update_states", "_prepare_inputs", "_model_forward", "sample_tokens")
        }
        if any(getattr(original, _WRAPPED, False) for original in originals.values()):
            return

        @wraps(originals["_update_states"])
        def _update_states(runner: Any, *args: Any, **kwargs: Any) -> Any:
            trace.update_states_entered()
            started = time.perf_counter()
            try:
                return originals["_update_states"](runner, *args, **kwargs)
            finally:
                trace.update_states_returned(started)

        @wraps(originals["_prepare_inputs"])
        def _prepare_inputs(runner: Any, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return originals["_prepare_inputs"](runner, *args, **kwargs)
            finally:
                trace.prepare_inputs_returned(started)

        @wraps(originals["_model_forward"])
        def _model_forward(runner: Any, *args: Any, **kwargs: Any) -> Any:
            trace.forward_launched()
            try:
                return originals["_model_forward"](runner, *args, **kwargs)
            finally:
                trace.forward_returned()

        @wraps(originals["sample_tokens"])
        def sample_tokens(runner: Any, *args: Any, **kwargs: Any) -> Any:
            # Returning after the LWD DOWN collect, the call splits the
            # worker's sample_tokens into collect and send.
            output = originals["sample_tokens"](runner, *args, **kwargs)
            trace.runner_sample_returned()
            return output

        for name, wrapped in (
            ("_update_states", _update_states),
            ("_prepare_inputs", _prepare_inputs),
            ("_model_forward", _model_forward),
            ("sample_tokens", sample_tokens),
        ):
            setattr(wrapped, _WRAPPED, True)
            setattr(cls, name, wrapped)

    # ------------------------------------------------------------------
    # Cloud and base: the worker step
    # ------------------------------------------------------------------

    def step_enter(self, scheduler_output: Any, spec_tokens: int) -> None:
        if not _ENABLED:
            return
        now = time.perf_counter()
        self._watch("worker")
        self._close_interval(now)
        self._step_index += 1
        step = _Step(self._step_index, scheduler_output, spec_tokens)
        step.ta_ms += self._turnaround(now)
        self.last_collect_ms = float("nan")
        self._down_frames = (0, 0)
        self._current = step
        self._sampling = None
        self._recent.append(step)
        self._maybe_report(now)

    def update_states_entered(self) -> None:
        step = self._current
        if step is not None and not step.upd_started:
            step.upd_started = time.perf_counter()
            step.pro_ms = (step.upd_started - step.enter) * _MS

    def update_states_returned(self, started: float) -> None:
        step = self._current
        if step is not None:
            step.upd_ms = (time.perf_counter() - started) * _MS

    def prepare_inputs_returned(self, started: float) -> None:
        step = self._current
        if step is not None:
            now = time.perf_counter()
            step.inp_ms = (now - started) * _MS
            step.inp_done = now

    def forward_launched(self) -> None:
        step = self._current
        if step is None or step.fwd_a is not None:
            return
        if step.inp_done:
            step.pre_ms = (time.perf_counter() - step.inp_done) * _MS
        try:
            from vllm.forward_context import get_forward_context

            context = get_forward_context()
            mode = getattr(context, "cudagraph_runtime_mode", None)
            step.graph = getattr(mode, "name", str(mode) or "-")
            descriptor = getattr(context, "batch_descriptor", None)
            step.pad = int(getattr(descriptor, "num_tokens", 0) or 0)
        except Exception:  # noqa: BLE001  diagnostics only
            pass
        step.fwd_a = self._record_event()
        step.fwd_a_host = time.perf_counter()

    def forward_returned(self) -> None:
        if not _ENABLED:
            return
        step = self._current
        if step is None or step.fwd_a is None or step.fwd_b is not None:
            return
        step.fwd_b = self._record_event()
        step.fwd_b_host = time.perf_counter()
        step.fwdc_ms = (step.fwd_b_host - step.fwd_a_host) * _MS
        self._finalize_steps()

    def execute_returned(self) -> None:
        if not _ENABLED:
            return
        now = time.perf_counter()
        step = self._current
        if step is not None and step.fwd_b_host:
            step.out_ms = (now - step.fwd_b_host) * _MS
        self._last_rpc_exit = now

    def sample_entered(self) -> None:
        if not _ENABLED:
            return
        now = time.perf_counter()
        self._watch("worker")
        waited = self._turnaround(now)
        # Batches are harvested in order, and under the batch queue an
        # execute_model call precedes the sample_tokens of the batch before
        # it. A batch without a forward (nothing scheduled) is never sampled.
        step = next(
            (item for item in self._recent if not item.sample_entered and item.fwd_a is not None),
            None,
        )
        if step is None:
            return
        step.ta_ms += waited
        step.sample_entered = now
        self._sampling = step

    def runner_sample_returned(self) -> None:
        if _ENABLED:
            self._runner_sample_done = time.perf_counter()

    def sample_returned(self) -> None:
        """The worker's sample_tokens returned: the step's tail is queued."""
        if not _ENABLED:
            return
        step, self._sampling = self._sampling, None
        now = time.perf_counter()
        self._last_rpc_exit = now
        if step is None:
            return
        step.smp_ms = (now - step.sample_entered) * _MS
        if self._runner_sample_done:
            step.send_ms = (now - self._runner_sample_done) * _MS
        step.col_ms = self.last_collect_ms
        step.edges, step.rows = self._down_frames
        step.tail_c = self._record_event()
        step.tail_c_host = time.perf_counter()
        step.sampled = True
        self._finalize_steps()
        self._maybe_report(time.perf_counter())

    def note_collect(self, collect_ms: float, payloads: list[Any]) -> None:
        """This step's LWD DOWN collect: CPU wall time, per-edge frames and
        hidden rows."""
        if _ENABLED:
            self.last_collect_ms = collect_ms
            self._down_frames = (
                len(payloads),
                sum(int(payload.hidden.shape[0]) for payload in payloads),
            )

    def note_block(self, site: str, seconds: float) -> None:
        """Account wall time the worker thread spent in ``site``."""
        if not _ENABLED:
            return
        step = self._sampling or self._current
        if step is not None:
            step.blocks[site] = step.blocks.get(site, 0.0) + seconds * _MS
        elif self.role == "edge":
            self._edge.add(_BLOCK_PREFIX + site, seconds * _MS)

    def note_ring_recorded(self, ring: str, index: int) -> None:
        """A staging ring recorded the event of slot ``index``."""
        if _ENABLED:
            step = self._sampling or self._current
            self._ring_events[(ring, index)] = step.index if step is not None else -1

    def note_ring_sync(self, ring: str, index: int, seconds: float) -> None:
        """One ``previous.synchronize()`` of a pinned staging ring; a wait on
        an event of the current step means the ring wrapped within the step."""
        if not _ENABLED:
            return
        step = self._sampling or self._current
        if step is None:
            return
        step.blocks[_RING_BLOCK] = step.blocks.get(_RING_BLOCK, 0.0) + seconds * _MS
        step.ring_waits += 1
        step.ring_same_step += self._ring_events.get((ring, index)) == step.index

    # ------------------------------------------------------------------
    # Cloud and base: accounting
    # ------------------------------------------------------------------

    @staticmethod
    def _record_event() -> Any:
        import torch

        event = torch.npu.Event()
        event.record()
        return event

    def _turnaround(self, now: float) -> float:
        """Milliseconds since the worker thread left its previous call."""
        waited = (now - self._last_rpc_exit) * _MS if self._last_rpc_exit else 0.0
        self._last_rpc_exit = 0.0
        return waited

    def _close_interval(self, now: float) -> None:
        """Close the wall interval of the step entered last."""
        step = self._current
        if step is not None:
            step.wall_ms = (now - step.enter) * _MS
            step.cpu_ms = (time.thread_time() - step.thread_enter) * _MS

    def _finalize_steps(self) -> None:
        """Compute the device segments of the recent steps once the events
        that bracket them completed. Only steps with a forward order the
        device timeline; a step that scheduled nothing records no event."""
        steps = [item for item in self._recent if item.fwd_a is not None]
        for position, step in enumerate(steps):
            if step.device_done or not step.sampled or step.fwd_b is None:
                continue
            previous = steps[position - 1] if position else None
            following = steps[position + 1] if position + 1 < len(steps) else None
            if self._device_segments(step, previous, following):
                step.device_done = True
                self._account_step(step)

    @staticmethod
    def _device_segments(step: _Step, previous: _Step | None, following: _Step | None) -> bool:
        """Fill ``fwd/tail/gap`` of ``step`` and return True once every event
        that brackets them completed on the device.

        NPU events timestamp in stream order. The host records, per step k,
        ``fwd_a``/``fwd_b`` around the forward launch and ``tail_c`` at the
        end of the sample call. Under the batch queue the stream reads
        fwd(k), tail(k-1), fwd(k+1); without it fwd(k), tail(k).
        """
        previous_tail = previous.tail_c if previous is not None else None
        next_forward = following.fwd_a if following is not None else None
        if (
            previous_tail is not None
            and next_forward is not None
            and previous.tail_c_host > step.fwd_b_host
            and following.fwd_a_host > previous.tail_c_host
        ):
            tail_end, gap = previous_tail, (previous_tail, next_forward)
            events = (step.fwd_a, step.fwd_b, previous_tail, next_forward)
        elif previous_tail is not None and step.tail_c is not None and previous.tail_c_host < step.fwd_a_host:
            tail_end, gap = step.tail_c, (previous_tail, step.fwd_a)
            events = (previous_tail, step.fwd_a, step.fwd_b, step.tail_c)
        elif step.tail_c is not None and (following is None or step.tail_c_host < following.fwd_a_host):
            tail_end, gap = step.tail_c, None
            events = (step.fwd_a, step.fwd_b, step.tail_c)
        else:
            return False
        if not all(event.query() for event in events):
            return False
        step.fwd_ms = _elapsed_ms(step.fwd_a, step.fwd_b)
        step.tail_ms = _elapsed_ms(step.fwd_b, tail_end)
        step.gap_ms = _elapsed_ms(*gap) if gap is not None else float("nan")
        return True

    def _account_step(self, step: _Step) -> None:
        window = self._mixed if step.mixed else self._decode
        window.count("steps")
        window.count("graph", step.graph not in ("-", "NONE"))
        window.count("ring", step.ring_waits)
        window.count("ring_same_step", step.ring_same_step)
        window.count("new", step.new)
        window.count("fin", step.fin)
        window.count("preempt", step.preempt)
        for phase in _STEP_PHASES:
            window.add(phase, getattr(step, f"{phase}_ms"))
        for key in ("wall", "fwd", "tail", "gap"):
            window.add(key, getattr(step, f"{key}_ms"))
        for key in ("toks", "reqs", "edges", "rows", "pad"):
            window.add(key, getattr(step, key))
        for site, total in step.blocks.items():
            window.add(_BLOCK_PREFIX + site, total)
        if self._verbose:
            self._log_step(step)

    def _log_step(self, step: _Step) -> None:
        execute = fsum(getattr(step, f"{phase}_ms") for phase in ("pro", "upd", "inp", "pre", "fwdc", "out"))
        lwd_azy_logger.info(
            "%s %s-step ts=%.3f step=%d %s | dev: wall=%.1f fwd=%.1f tail=%.1f gap=%.1f | "
            "host: exec=%.1f (pro=%.1f upd=%.1f inp=%.1f pre=%.1f fwdc=%.1f out=%.1f) "
            "smp=%.1f (col=%.1f send=%.1f) ta=%.1f cpu=%.1f | blk: %s ring=%d/%d | "
            "n: reqs=%d toks=%d pad=%d edges=%d rows=%d new=%d fin=%d preempt=%d graph=%s",
            _TAG,
            self.role,
            step.epoch,
            step.index,
            "mixed" if step.mixed else "decode",
            step.wall_ms,
            step.fwd_ms,
            step.tail_ms,
            step.gap_ms,
            execute,
            step.pro_ms,
            step.upd_ms,
            step.inp_ms,
            step.pre_ms,
            step.fwdc_ms,
            step.out_ms,
            step.smp_ms,
            step.col_ms,
            step.send_ms,
            step.ta_ms,
            step.cpu_ms,
            _block_text(step.blocks),
            step.ring_same_step,
            step.ring_waits,
            step.reqs,
            step.toks,
            step.pad,
            step.edges,
            step.rows,
            step.new,
            step.fin,
            step.preempt,
            step.graph,
        )

    # ------------------------------------------------------------------
    # Edge
    # ------------------------------------------------------------------

    def edge_tick(self) -> None:
        """The edge worker was dispatched."""
        if _ENABLED:
            self._watch("worker")
            self._maybe_report(time.perf_counter())

    def note_engine_iter(self, iteration_s: float, schedule_s: float, update_s: float) -> None:
        """The engine thread finished one loop iteration (engine thread)."""
        if not _ENABLED:
            return
        self._watch("engine")
        window = self._edge
        window.count("iter")
        window.add("iter", iteration_s * _MS)
        window.add("sched", schedule_s * _MS)
        window.add("upd", update_s * _MS)

    def edge_notify_enqueue(self, cloud_id: int, dp_idx: int, seqno: int) -> None:
        """Control-plane IO thread: a c2e notify entered the edge queue."""
        if not _ENABLED:
            return
        if len(self._notify_times) > _MAX_TRACKED:
            self._notify_times.clear()
        self._notify_times[(cloud_id, dp_idx, seqno)] = time.perf_counter()

    def note_unembed_queue_len(self, length: int) -> None:
        if _ENABLED:
            self._edge.add("queue_len", length)

    def edge_embed_done(self, connection: tuple[int, int], seqno: int, tokens: int, phases: dict[str, float]) -> None:
        """One EMBED batch left the edge; ``phases`` holds the forward, the
        UP submit and the total in seconds."""
        if not _ENABLED:
            return
        window = self._edge_connections.setdefault(self._connection_key(connection), _Window())
        for target in (self._edge, window):
            target.count("embed")
            target.add("embed_tokens", tokens)
            for phase, seconds in phases.items():
                target.add(f"embed_{phase}", seconds * _MS)
        self._maybe_report(time.perf_counter())

    def edge_unembed_done(
        self,
        connection: tuple[int, int],
        seqno: int,
        rows: int,
        tokens: int,
        phases: dict[str, float],
    ) -> None:
        """One UNEMBED batch finished on the edge worker; ``phases`` holds
        post, wait, lm_head, select and total in seconds."""
        if not _ENABLED:
            return
        key = self._connection_key(connection)
        window = self._edge_connections.setdefault(key, _Window())
        enqueued = self._notify_times.pop((connection[0], connection[1], seqno), None)
        waited = time.perf_counter() - enqueued - phases.get("total", 0.0) if enqueued is not None else float("nan")
        for target in (self._edge, window):
            target.count("unembed")
            target.add("q_wait", max(waited, 0.0) * _MS)
            target.add("rows", rows)
            target.add("tokens", tokens)
            for phase, seconds in phases.items():
                target.add(phase, seconds * _MS)
        self._maybe_report(time.perf_counter())

    @staticmethod
    def _connection_key(connection: tuple[int, int]) -> str:
        return f"c{connection[0]}d{connection[1]}"

    # ------------------------------------------------------------------
    # Data plane
    # ------------------------------------------------------------------

    def note_transfer_submit(self, tag: str, future: Any) -> None:
        """A frame was queued on a data-plane send queue."""
        if not _ENABLED:
            return
        with self._transfer_lock:
            if len(self._transfer_submit) > _MAX_TRACKED:
                self._transfer_submit.clear()
            self._transfer_submit[id(future)] = (tag, time.perf_counter())

    def note_transfer_picked(self, tag: str, future: Any) -> None:
        """The sender thread took the frame: its queue dwell is known."""
        if _ENABLED:
            self.note_transfer(tag, "queue", time.perf_counter() - self._submitted_at(future))

    def note_transfer_done(self, tag: str, future: Any) -> None:
        """The completion callback of the frame ran on the IO thread."""
        if _ENABLED:
            self.note_transfer(tag, "latency", time.perf_counter() - self._submitted_at(future, pop=True))

    def note_transfer(self, tag: str, phase: str, seconds: float) -> None:
        """Account one phase of a data-plane send; any data-plane thread."""
        if not _ENABLED:
            return
        with self._transfer_lock:
            window = self._transfers.setdefault(tag, _Window())
            window.add(phase, seconds * _MS)

    def _submitted_at(self, future: Any, pop: bool = False) -> float:
        with self._transfer_lock:
            entry = self._transfer_submit.pop(id(future), None) if pop else self._transfer_submit.get(id(future))
        return entry[1] if entry is not None else time.perf_counter()

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def _maybe_report(self, now: float) -> None:
        if now - self._last_report < _REPORT_INTERVAL_S:
            return
        elapsed = now - self._last_report
        self._last_report = now
        if self.role in ("cloud", "base"):
            self._report_steps(elapsed)
        else:
            self._report_edge(elapsed)
        self._report_environment(elapsed)

    def _report_steps(self, elapsed: float) -> None:
        decode, mixed = self._decode, self._mixed

        def both(key: str) -> int:
            return decode.counts.get(key, 0) + mixed.counts.get(key, 0)

        lwd_azy_logger.info(
            "%s %s-5s rank=%d win=%.1fs steps=%d graph=%d toks=%s reqs=%s edges=%s rows=%s | "
            "wall=%s fwd=%s tail=%s gap=%s | pro=%s upd=%s inp=%s pre=%s fwdc=%s out=%s smp=%s ta=%s "
            "col=%s send=%s cpu=%s | ring=%d/%d blk: %s | mixed: n=%d toks=%s wall=%s fwd=%s tail=%s gap=%s "
            "pre=%s smp=%s | new=%d fin=%d preempt=%d | xfer: %s",
            _TAG,
            self.role,
            self.rank,
            elapsed,
            both("steps"),
            both("graph"),
            decode.stat("toks"),
            decode.stat("reqs"),
            decode.stat("edges"),
            decode.stat("rows"),
            decode.stat("wall"),
            decode.stat("fwd"),
            decode.stat("tail"),
            decode.stat("gap"),
            decode.stat("pro"),
            decode.stat("upd"),
            decode.stat("inp"),
            decode.stat("pre"),
            decode.stat("fwdc"),
            decode.stat("out"),
            decode.stat("smp"),
            decode.stat("ta"),
            decode.stat("col"),
            decode.stat("send"),
            decode.stat("cpu"),
            both("ring_same_step"),
            both("ring"),
            decode.blocks(),
            mixed.counts.get("steps", 0),
            mixed.stat("toks"),
            mixed.stat("wall"),
            mixed.stat("fwd"),
            mixed.stat("tail"),
            mixed.stat("gap"),
            mixed.stat("pre"),
            mixed.stat("smp"),
            both("new"),
            both("fin"),
            both("preempt"),
            self._transfer_text(),
        )
        decode.reset()
        mixed.reset()

    def _report_edge(self, elapsed: float) -> None:
        edge = self._edge
        connections = " ".join(
            f"{key}: n={window.counts.get('unembed', 0)} q_wait={window.stat('q_wait')} "
            f"wait={window.stat('wait')} select={window.stat('select')} total={window.stat('total')}"
            for key, window in sorted(self._edge_connections.items())
        )
        lwd_azy_logger.info(
            "%s edge-5s rank=%d win=%.1fs engine: iters=%d iter=%s sched=%s upd=%s | "
            "dispatch: embed=%d unembed=%d | unembed: n=%d q_wait=%s wait=%s lm_head=%s select=%s total=%s "
            "qlen=%s rows=%s tokens=%s | conn: %s | embed: n=%d toks=%s fwd=%s send=%s total=%s | blk: %s | xfer: %s",
            _TAG,
            self.rank,
            elapsed,
            edge.counts.get("iter", 0),
            edge.stat("iter"),
            edge.stat("sched"),
            edge.stat("upd"),
            edge.counts.get("embed", 0),
            edge.counts.get("unembed", 0),
            edge.counts.get("unembed", 0),
            edge.stat("q_wait"),
            edge.stat("wait"),
            edge.stat("lm_head"),
            edge.stat("select"),
            edge.stat("total"),
            _stat(edge.samples.get("queue_len", ())),
            edge.stat("rows"),
            edge.stat("tokens"),
            connections or "-",
            edge.counts.get("embed", 0),
            edge.stat("embed_tokens"),
            edge.stat("embed_fwd"),
            edge.stat("embed_send"),
            edge.stat("embed_total"),
            edge.blocks(),
            self._transfer_text(),
        )
        edge.reset()
        self._edge_connections.clear()

    def _transfer_text(self) -> str:
        with self._transfer_lock:
            windows = sorted(self._transfers.items())
            self._transfers.clear()
        if not windows:
            return "-"
        return " ".join(
            f"{tag}: queue={window.stat('queue')} acquire={window.stat('acquire')} "
            f"d2h={window.stat('d2h')} latency={window.stat('latency')}"
            for tag, window in windows
        )

    def _report_environment(self, elapsed: float) -> None:
        cpu, runqueue = self._traced_threads(elapsed)
        worker, busiest = self._thread_table()
        stacks = self._sampler.report(elapsed) if self._verbose else "n/a"
        lwd_azy_logger.info(
            "%s env-5s rank=%d win=%.1fs cpus=%s load=%s psi_cpu=%s mlock_mb=%s traced_cpu: %s "
            "traced_rq_wait: %s worker_cpu=%s | threads: %s | stacks: %s",
            _TAG,
            self.rank,
            elapsed,
            _cpus_allowed(),
            _loadavg(),
            _cpu_pressure(),
            _locked_memory_mb(),
            cpu,
            runqueue,
            f"{worker:.0f}%" if worker == worker else "n/a",
            busiest,
            stacks,
        )

    def _watch(self, name: str) -> None:
        """Trace the calling thread under ``name``."""
        tid = threading.get_native_id()
        self._tids.setdefault(name, tid)
        if self._verbose and self._sampler.watch(tid, name):
            self._schedstats[name] = _thread_schedstat(tid) or (0.0, 0.0)
            self._sampler.start()

    def _traced_threads(self, elapsed: float) -> tuple[str, str]:
        """``name=share`` of on-CPU time and of run-queue wait per traced
        thread since the last report."""
        cpu: list[str] = []
        runqueue: list[str] = []
        for name, tid in self._tids.items():
            current = _thread_schedstat(tid)
            before = self._schedstats.get(name)
            if current is None or before is None:
                continue
            self._schedstats[name] = current
            cpu.append(f"{name}={100.0 * (current[0] - before[0]) / _NS / elapsed:.0f}%")
            runqueue.append(f"{name}={100.0 * (current[1] - before[1]) / _NS / elapsed:.0f}%")
        return " ".join(cpu) or "n/a", " ".join(runqueue) or "n/a"

    def _thread_table(self) -> tuple[float, str]:
        """The ``worker`` thread's CPU share and the busiest threads since
        the last report."""
        now = time.perf_counter()
        totals = _thread_cpu_totals()
        previous, sampled = self._thread_totals, self._thread_sampled
        self._thread_totals, self._thread_sampled = totals, now
        if not totals or not previous:
            return float("nan"), "n/a"
        span = max(now - sampled, 1e-3)
        names = {thread.native_id: thread.name for thread in threading.enumerate()}
        names.update({tid: name for name, tid in self._tids.items()})
        shares: list[tuple[float, str]] = []
        worker = float("nan")
        for tid, (ticks, comm) in totals.items():
            before = previous.get(tid)
            if before is None:
                continue
            share = (ticks - before[0]) / self._clock_ticks / span
            name = names.get(tid, comm)
            shares.append((share, name))
            if name == "worker":
                worker = 100.0 * share
        shares.sort(reverse=True)
        busiest = " ".join(f"{name}={100.0 * share:.0f}%" for share, name in shares[:_TOP_THREADS] if share > 0.005)
        return worker, busiest or "n/a"


_TRACE: LwdPerfTrace | None = None


def lwd_perf_trace() -> LwdPerfTrace:
    """The process-wide trace; safe to call before ``set_role``."""
    global _TRACE
    if _TRACE is None:
        _TRACE = LwdPerfTrace()
    return _TRACE
