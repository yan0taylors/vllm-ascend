# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""[azy] performance trace of the LWD decode step (debug branch only).

Enabled once per process by ``VLLM_LWD_PERF_TRACE=1``. When disabled every
entry point returns at its first statement, so the hot path pays one call.

Cloud worker, one line per step and a five-second summary. A step's wall
interval is split into device-busy and device-idle parts with NPU events:

    wall      step interval on the worker main thread
    fwd_dev   device time of the model forward
    tail_dev  device time from the forward end to the end of the DOWN collect
    gap_dev   device idle between the previous step's end and this forward
    prep      CPU wall time from execute_model entry to the forward launch
    fwd_cpu   CPU wall time spent in the forward launch call
    smp_cpu   CPU wall time of the native sample_tokens (sampler and drafter)
    col       CPU wall time of the LWD DOWN collect
    send      CPU wall time of the DOWN send submission
    sync      CPU time blocked in the measured host-to-device sync points
    cpu       main-thread CPU time of the whole step

Edge worker, a five-second summary: time a c2e notify waits in the edge
queue, the DOWN frame wait, lm_head, the rank replay and the queue length.

Thread CPU percentages and the CPU affinity of the process come from
``/proc``, so the summaries only carry them on Linux.
"""

from __future__ import annotations

import os
import threading
import time
from functools import wraps
from statistics import fmean, median
from typing import Any

from vllm.lwd_logger import lwd_logger

_AZY_ENV = "VLLM_LWD_PERF_TRACE"
_ENABLED = os.getenv(_AZY_ENV, "0") == "1"
_TAG = "[LWD][azy]"
_REPORT_INTERVAL_S = 5.0
_RING_SYNC_LOG_MS = 2.0
_MAX_NOTIFY_ENTRIES = 4096
_TOP_THREADS = 8
_CLOCK_TICKS = 100.0


def lwd_perf_trace_enabled() -> bool:
    """Whether ``VLLM_LWD_PERF_TRACE`` turned the trace on in this process."""
    return _ENABLED


def _read_clock_ticks() -> float:
    try:
        return float(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, ValueError, OSError):
        return _CLOCK_TICKS


def _thread_cpu_totals() -> dict[int, tuple[int, str]]:
    """CPU clock ticks per thread of this process: ``tid -> (ticks, comm)``."""
    totals: dict[int, tuple[int, str]] = {}
    base = "/proc/self/task"
    try:
        tids = os.listdir(base)
    except OSError:
        return totals
    for entry in tids:
        try:
            with open(f"{base}/{entry}/stat") as handle:
                line = handle.read()
            left, sep, right = line.partition(")")
        except (OSError, ValueError):
            continue
        if not sep:
            continue
        fields = right.split()
        # fields[0] is the state (field 3); utime and stime are fields 14 and 15.
        if len(fields) < 13:
            continue
        try:
            total = int(fields[11]) + int(fields[12])
        except ValueError:
            continue
        totals[int(entry)] = (total, left.partition("(")[2])
    return totals


def _cpus_allowed() -> str:
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "n/a"


def _pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole > 0 else 0.0


def _fmt(values: list[float], digits: int = 1) -> str:
    """``mean/median`` of a list, or ``na`` when it is empty."""
    if not values:
        return "na"
    return f"{fmean(values):.{digits}f}/{median(values):.{digits}f}"


def _elapsed_ms(start: Any, end: Any) -> float:
    """Device milliseconds between two completed NPU events, else ``nan``."""
    try:
        return float(start.elapsed_time(end))
    except Exception:  # noqa: BLE001  a diagnostic must never break the step
        return float("nan")


class _CloudStep:
    """Measurements of one cloud step on the worker main thread."""

    __slots__ = (
        "index",
        "mixed",
        "num_tokens",
        "num_reqs",
        "padded_tokens",
        "graph_mode",
        "begin",
        "thread_begin",
        "wall_ms",
        "cpu_ms",
        "forward_launched",
        "forward_returned",
        "native_sample_done",
        "end",
        "fwd_start_event",
        "fwd_end_event",
        "end_event",
        "collect_ms",
        "send_ms",
        "sync_ms",
        "ring_sync_ms",
        "ring_sync_max_ms",
        "ring_sync_count",
        "down_frames",
    )

    def __init__(self, index: int) -> None:
        self.index = index
        self.mixed = False
        self.num_tokens = 0
        self.num_reqs = 0
        self.padded_tokens = 0
        self.graph_mode = "-"
        self.begin = 0.0
        self.thread_begin = 0.0
        self.wall_ms = 0.0
        self.cpu_ms = 0.0
        self.forward_launched = 0.0
        self.forward_returned = 0.0
        self.native_sample_done = 0.0
        self.end = 0.0
        self.fwd_start_event = None
        self.fwd_end_event = None
        self.end_event = None
        self.collect_ms = 0.0
        self.send_ms = 0.0
        self.sync_ms = 0.0
        self.ring_sync_ms = 0.0
        self.ring_sync_max_ms = 0.0
        self.ring_sync_count = 0
        self.down_frames = 0


class _CloudWindow:
    """Decode-only or mixed steps of one report interval."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.graph_steps = 0
        self.num_tokens: list[float] = []
        self.wall: list[float] = []
        self.fwd_dev: list[float] = []
        self.tail_dev: list[float] = []
        self.gap_dev: list[float] = []
        self.prep: list[float] = []
        self.smp_cpu: list[float] = []
        self.col: list[float] = []
        self.send: list[float] = []
        self.sync: list[float] = []
        self.cpu: list[float] = []

    def add(self, key: str, value: float) -> None:
        if value == value:  # drop nan
            getattr(self, key).append(value)


class _EdgeWindow:
    """Edge unembed and embed batches of one report interval."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.unembeds = 0
        self.embeds = 0
        self.queue_wait: list[float] = []
        self.wait_tensor: list[float] = []
        self.lm_head: list[float] = []
        self.select: list[float] = []
        self.total: list[float] = []
        self.embed_ms: list[float] = []
        self.queue_len_max = 0


class LwdPerfTrace:
    """Process-wide collector behind the ``[LWD][azy]`` lines."""

    def __init__(self) -> None:
        self._installed = False
        self.role = "?"
        self.rank = -1
        self._verbose = False
        self._step_index = 0
        self._current: _CloudStep | None = None
        self._pending: list[_CloudStep] = []
        self._previous_end_event: Any = None
        self._decode_window = _CloudWindow()
        self._mixed_window = _CloudWindow()
        self._last_report = time.perf_counter()
        self._thread_totals: dict[int, tuple[int, str]] = {}
        self._thread_sampled = self._last_report
        self._clock_ticks = _read_clock_ticks()
        self._main_tid = threading.get_native_id()
        self._notify_times: dict[tuple[int, int], float] = {}
        self._edge_window = _EdgeWindow()
        self._edge_last_report = self._last_report
        self.last_collect_ms = 0.0

    def set_role(self, role: str, rank: int) -> None:
        """Label this process once; a later call keeps the first role."""
        if not _ENABLED or self.role != "?":
            return
        self.role = role
        self.rank = rank
        # Every rank reports the five-second summary; only the driver rank
        # (TP0, the host of the data-plane threads) logs each step.
        self._verbose = rank == 0
        lwd_logger.info("%s trace on role=%s rank=%d pid=%d cpus=%s", _TAG, role, rank, os.getpid(), _cpus_allowed())

    # ------------------------------------------------------------------
    # Cloud worker
    # ------------------------------------------------------------------

    def install(self) -> None:
        """Time every NPUModelRunner step from the outside, so a centralized
        baseline and the LWD cloud report the same numbers."""
        if not _ENABLED or self._installed:
            return
        self._installed = True
        from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

        trace = self
        original_execute = NPUModelRunner.execute_model
        original_forward = NPUModelRunner._model_forward
        original_sample = NPUModelRunner.sample_tokens

        @wraps(original_execute)
        def execute_model(runner: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
            trace.cloud_step_begin(runner, scheduler_output)
            return original_execute(runner, scheduler_output, *args, **kwargs)

        @wraps(original_forward)
        def forward(runner: Any, *args: Any, **kwargs: Any) -> Any:
            trace.cloud_forward_begin(runner)
            try:
                return original_forward(runner, *args, **kwargs)
            finally:
                trace.cloud_forward_end()

        @wraps(original_sample)
        def sample_tokens(runner: Any, *args: Any, **kwargs: Any) -> Any:
            output = original_sample(runner, *args, **kwargs)
            trace.cloud_native_sample_done()
            return output

        NPUModelRunner.execute_model = execute_model  # type: ignore[method-assign]
        NPUModelRunner._model_forward = forward  # type: ignore[method-assign]
        NPUModelRunner.sample_tokens = sample_tokens  # type: ignore[method-assign]
        lwd_logger.info("%s trace installed on NPUModelRunner pid=%d cpus=%s", _TAG, os.getpid(), _cpus_allowed())

    def cloud_step_begin(self, runner: Any, scheduler_output: Any) -> None:
        if not _ENABLED:
            return
        now = time.perf_counter()
        step = self._current
        if step is not None:
            # The interval of a step is known only when the next one starts.
            step.wall_ms = (now - step.begin) * 1000.0
            step.cpu_ms = (time.thread_time() - step.thread_begin) * 1000.0
            self._pending.append(step)
        self._flush_pending()
        self._cloud_maybe_report(now)
        self._step_index += 1
        step = _CloudStep(self._step_index)
        step.begin = now
        step.thread_begin = time.thread_time()
        counts = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        step.num_reqs = len(counts)
        step.num_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        largest = max(counts.values(), default=0)
        uniform_decode = int(getattr(runner, "num_spec_tokens", 0) or 0) + 2
        step.mixed = largest > uniform_decode
        self.last_collect_ms = 0.0
        self._current = step

    def _flush_pending(self) -> None:
        """Log finished steps once their end event completed on the device."""
        while self._pending:
            step = self._pending[0]
            if step.end_event is not None and not step.end_event.query():
                break
            self._pending.pop(0)
            self._finish_cloud_step(step)

    def cloud_forward_begin(self, runner: Any) -> None:
        if not _ENABLED:
            return
        step = self._current
        if step is None or step.fwd_start_event is not None:
            return
        try:
            from vllm.forward_context import get_forward_context

            context = get_forward_context()
            mode = getattr(context, "cudagraph_runtime_mode", None)
            step.graph_mode = getattr(mode, "name", str(mode) or "-")
            descriptor = getattr(context, "batch_descriptor", None)
            step.padded_tokens = int(getattr(descriptor, "num_tokens", 0) or 0)
        except Exception:  # noqa: BLE001  diagnostics only
            pass
        import torch

        step.fwd_start_event = torch.npu.Event()
        step.fwd_start_event.record()
        step.forward_launched = time.perf_counter()

    def cloud_forward_end(self) -> None:
        if not _ENABLED:
            return
        step = self._current
        if step is None or step.fwd_start_event is None:
            return
        import torch

        step.fwd_end_event = torch.npu.Event()
        step.fwd_end_event.record()
        step.forward_returned = time.perf_counter()

    def cloud_native_sample_done(self) -> None:
        """Native sample_tokens returned. A centralized run ends the step here;
        the LWD collect extends it later through ``cloud_collect_done``."""
        if not _ENABLED or self._current is None:
            return
        step = self._current
        step.native_sample_done = time.perf_counter()
        if step.end == 0.0:
            self._mark_step_end(step)

    def cloud_collect_done(self, collect_ms: float, send_ms: float, frames: int) -> None:
        """LWD DOWN collect and send submission finished for this step."""
        if not _ENABLED or self._current is None:
            return
        step = self._current
        step.collect_ms = collect_ms
        step.send_ms = send_ms
        step.down_frames = frames
        self._mark_step_end(step)

    @staticmethod
    def _mark_step_end(step: _CloudStep) -> None:
        import torch

        step.end = time.perf_counter()
        step.end_event = torch.npu.Event()
        step.end_event.record()

    def note_sync(self, waited_s: float) -> None:
        """Account one measured host wait for the device in the current step."""
        if not _ENABLED or self._current is None:
            return
        self._current.sync_ms += waited_s * 1000.0

    def note_collect(self, collect_ms: float) -> None:
        """CPU wall time of this step's LWD DOWN collect."""
        if _ENABLED:
            self.last_collect_ms = collect_ms

    def note_ring_sync(self, ring: str, index: int, waited_s: float) -> None:
        """One ``previous.synchronize()`` of a pinned staging ring."""
        if not _ENABLED:
            return
        waited_ms = waited_s * 1000.0
        if self._current is not None:
            step = self._current
            step.sync_ms += waited_ms
            step.ring_sync_ms += waited_ms
            step.ring_sync_max_ms = max(step.ring_sync_max_ms, waited_ms)
            step.ring_sync_count += 1
        if waited_ms >= _RING_SYNC_LOG_MS:
            lwd_logger.info("%s ring-sync ring=%s slot=%d wait=%.1fms", _TAG, ring, index, waited_ms)

    def _finish_cloud_step(self, step: _CloudStep) -> None:
        wall_ms = step.wall_ms
        cpu_ms = step.cpu_ms
        fwd_dev = tail_dev = gap_dev = float("nan")
        if step.fwd_start_event is not None and step.end_event is not None:
            fwd_dev = _elapsed_ms(step.fwd_start_event, step.fwd_end_event)
            tail_dev = _elapsed_ms(step.fwd_end_event, step.end_event)
            if self._previous_end_event is not None:
                gap_dev = _elapsed_ms(self._previous_end_event, step.fwd_start_event)
            self._previous_end_event = step.end_event
        prep_ms = (step.forward_launched - step.begin) * 1000.0 if step.forward_launched else float("nan")
        fwd_cpu_ms = (step.forward_returned - step.forward_launched) * 1000.0 if step.forward_returned else float("nan")
        smp_cpu_ms = (
            (step.native_sample_done - step.forward_returned) * 1000.0 if step.native_sample_done else float("nan")
        )
        window = self._mixed_window if step.mixed else self._decode_window
        window.count += 1
        window.graph_steps += step.graph_mode not in ("-", "NONE")
        window.add("num_tokens", step.num_tokens)
        window.add("wall", wall_ms)
        window.add("fwd_dev", fwd_dev)
        window.add("tail_dev", tail_dev)
        window.add("gap_dev", gap_dev)
        window.add("prep", prep_ms)
        window.add("smp_cpu", smp_cpu_ms)
        window.add("col", step.collect_ms)
        window.add("send", step.send_ms)
        window.add("sync", step.sync_ms)
        window.add("cpu", cpu_ms)
        if not self._verbose:
            return
        lwd_logger.info(
            "%s cloud-step rank=%d step=%d mixed=%d toks=%d pad=%d graph=%s wall=%.1f fwd_dev=%.1f tail_dev=%.1f "
            "gap_dev=%.1f prep=%.1f fwd_cpu=%.1f smp_cpu=%.1f col=%.1f send=%.1f sync=%.1f ring=%.1f/%d "
            "cpu=%.1f frames=%d",
            _TAG,
            self.rank,
            step.index,
            step.mixed,
            step.num_tokens,
            step.padded_tokens,
            step.graph_mode,
            wall_ms,
            fwd_dev,
            tail_dev,
            gap_dev,
            prep_ms,
            fwd_cpu_ms,
            smp_cpu_ms,
            step.collect_ms,
            step.send_ms,
            step.sync_ms,
            step.ring_sync_max_ms,
            step.ring_sync_count,
            cpu_ms,
            step.down_frames,
        )

    def _cloud_maybe_report(self, now: float) -> None:
        if now - self._last_report < _REPORT_INTERVAL_S:
            return
        elapsed = now - self._last_report
        self._last_report = now
        decode, mixed = self._decode_window, self._mixed_window
        main_cpu, threads = self._thread_table(now)
        lwd_logger.info(
            "%s cloud-5s rank=%d win=%.1fs cpus=%s main_cpu=%.0f%% decode: n=%d graph=%d toks=%s wall=%s fwd=%s "
            "tail=%s gap=%s prep=%s smp=%s col=%s send=%s sync=%s cpu=%s | mixed: n=%d wall=%s fwd=%s gap=%s | "
            "threads: %s",
            _TAG,
            self.rank,
            elapsed,
            _cpus_allowed(),
            main_cpu,
            decode.count,
            decode.graph_steps,
            _fmt(decode.num_tokens, 0),
            _fmt(decode.wall),
            _fmt(decode.fwd_dev),
            _fmt(decode.tail_dev),
            _fmt(decode.gap_dev),
            _fmt(decode.prep),
            _fmt(decode.smp_cpu),
            _fmt(decode.col),
            _fmt(decode.send),
            _fmt(decode.sync),
            _fmt(decode.cpu),
            mixed.count,
            _fmt(mixed.wall),
            _fmt(mixed.fwd_dev),
            _fmt(mixed.gap_dev),
            threads,
        )
        decode.reset()
        mixed.reset()

    def _thread_table(self, now: float) -> tuple[float, str]:
        """Main-thread CPU share and the busiest threads since the last report."""
        totals = _thread_cpu_totals()
        previous, sampled = self._thread_totals, self._thread_sampled
        self._thread_totals, self._thread_sampled = totals, now
        if not totals or not previous:
            return float("nan"), "n/a"
        elapsed_s = max(now - sampled, 1e-3)
        shares: list[tuple[float, str, int]] = []
        for tid, (ticks, comm) in totals.items():
            before = previous.get(tid)
            if before is None:
                continue
            share = (ticks - before[0]) / self._clock_ticks / elapsed_s
            shares.append((share, comm, tid))
        shares.sort(reverse=True)
        main = next((share for share, _comm, tid in shares if tid == self._main_tid), float("nan"))
        busiest = " ".join(f"{comm}={100.0 * share:.0f}%" for share, comm, _tid in shares[:_TOP_THREADS] if share > 0.0)
        return 100.0 * main, busiest or "n/a"

    # ------------------------------------------------------------------
    # Edge worker
    # ------------------------------------------------------------------

    def edge_notify_enqueue(self, dp_idx: int, seqno: int) -> None:
        """Control-plane IO thread: a c2e notify entered the edge queue."""
        if not _ENABLED:
            return
        if len(self._notify_times) > _MAX_NOTIFY_ENTRIES:
            self._notify_times.clear()
        self._notify_times[(dp_idx, seqno)] = time.perf_counter()

    def note_unembed_queue_len(self, length: int) -> None:
        if not _ENABLED:
            return
        self._edge_window.queue_len_max = max(self._edge_window.queue_len_max, length)

    def edge_embed_done(self, seqno: int, tokens: int, duration_s: float) -> None:
        if not _ENABLED:
            return
        self._edge_window.embeds += 1
        self._edge_window.embed_ms.append(duration_s * 1000.0)
        lwd_logger.info("%s edge-embed seqno=%d tokens=%d total=%.1fms", _TAG, seqno, tokens, duration_s * 1000.0)

    def edge_unembed_done(
        self,
        dp_idx: int,
        seqno: int,
        num_reqs: int,
        post_recv_s: float,
        wait_tensor_s: float,
        lm_head_s: float,
        select_s: float,
        total_s: float,
    ) -> None:
        """The rank replay of one c2e notify finished on the edge worker."""
        if not _ENABLED:
            return
        window = self._edge_window
        window.unembeds += 1
        enqueued = self._notify_times.pop((dp_idx, seqno), None)
        if enqueued is not None:
            # Time the notify sat in the edge queue before the worker took it.
            waited_ms = ((time.perf_counter() - enqueued) - total_s) * 1000.0
            window.queue_wait.append(max(waited_ms, 0.0))
        window.wait_tensor.append(wait_tensor_s * 1000.0)
        window.lm_head.append(lm_head_s * 1000.0)
        window.select.append(select_s * 1000.0)
        window.total.append(total_s * 1000.0)
        self.edge_maybe_report()

    def edge_maybe_report(self) -> None:
        if not _ENABLED:
            return
        now = time.perf_counter()
        if now - self._edge_last_report < _REPORT_INTERVAL_S:
            return
        elapsed = now - self._edge_last_report
        self._edge_last_report = now
        window = self._edge_window
        lwd_logger.info(
            "%s edge-5s rank=%d win=%.1fs unembed: n=%d rate=%.1f/s q_wait=%s wait_tensor=%s lm_head=%s select=%s "
            "total=%s qmax=%d | embed: n=%d ms=%s",
            _TAG,
            self.rank,
            elapsed,
            window.unembeds,
            window.unembeds / elapsed,
            _fmt(window.queue_wait),
            _fmt(window.wait_tensor),
            _fmt(window.lm_head),
            _fmt(window.select),
            _fmt(window.total),
            window.queue_len_max,
            window.embeds,
            _fmt(window.embed_ms),
        )
        window.reset()


_TRACE: LwdPerfTrace | None = None


def lwd_perf_trace() -> LwdPerfTrace:
    """The process-wide trace; safe to call before ``install()``."""
    global _TRACE
    if _TRACE is None:
        _TRACE = LwdPerfTrace()
    return _TRACE
