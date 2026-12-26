"""
A small in-process job queue.

Extracting a demo takes anywhere from seconds to minutes, so every long
operation (extraction, directory scan, thumbnail rebuild) runs on a worker
thread and the browser polls for progress.  This mirrors the pattern the
existing visualizer uses for ``/api/load``, but generalised so the library can
have several kinds of job and a real queue behind them.

Progress is coarse by design: ``demo_extract`` does not report progress from
inside its parse, so a job reports the *step* it is on plus elapsed time rather
than inventing a percentage.

Control (priority / pause / cancel)
-----------------------------------
Every job owns two small cooperative flags.  Worker code calls
:meth:`Job.checkpoint` at safe points (usually inside a progress callback):

* cancel requested -> :class:`JobCancelled` is raised;
* pause requested  -> :class:`JobPaused` is raised.

Both derive from :class:`JobControl`, which derives from ``BaseException`` on
purpose — the task code is full of ``except Exception`` guards that must not
turn a pause into a failed round.  The manager catches the two exceptions in
its worker loop and turns them into ``cancelled`` / ``paused`` states.

A pause *releases the worker slot*: the job keeps its submitted callable and
is put back in the ready queue when resumed.  That means a resumed task starts
its function again; the per-kind caches (AI rounds, downloaded ``.part``
files, avatars, ...) are what make that cheap.  Extraction has no mid-parse
checkpoint and re-parses on resume.

The ready queue is no longer FIFO: it is a small list ordered by
``(-priority, seq)``.  Priority is per manager (the UI calls these queues), and
the API's reorder endpoint rewrites a dense priority range from a complete
ordered list of the queue's pending jobs.

The worker count can also change while the manager is running (the library's
「提取并发数」 setting).  :meth:`JobManager.set_workers` starts extra workers
without dropping the queue; lowering the value only stops new jobs from being
dispatched once the in-flight count falls below the new cap.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import deque
from typing import Any, Callable, Iterable, Optional

#: How many finished jobs to keep for the UI's activity list.
_HISTORY = 40

#: Exceptions that mean "the process is going away", which a worker must not
#: convert into a job failure.
_FATAL = (KeyboardInterrupt, SystemExit, GeneratorExit)

#: States that still own a worker, a queue entry or a paused callable.
ACTIVE_STATES = frozenset({"queued", "running", "paused", "cancelling"})

#: States after which a job is done for good (unless a UI action re-submits).
TERMINAL_STATES = frozenset({"done", "error", "cancelled"})


def is_active_state(state: str) -> bool:
    """True for a job that still counts as unfinished."""
    return state in ACTIVE_STATES


def is_terminal_state(state: str) -> bool:
    return state in TERMINAL_STATES


class JobControl(BaseException):
    """Base class for the two cooperative control exceptions.

    Derived from ``BaseException`` deliberately: task code is liberal with
    ``except Exception`` around a single round or file.  A pause is not a
    failed round, so it has to pass those guards.  The worker loop catches it
    before the generic failure handler.
    """


class JobCancelled(JobControl):
    """Raised at a checkpoint after :meth:`JobManager.cancel` was requested."""


class JobPaused(JobControl):
    """Raised at a checkpoint after :meth:`JobManager.pause` was requested."""


class JobStateError(ValueError):
    """The requested control action is not legal in the job's current state."""


class Job:
    """One unit of background work."""

    __slots__ = (
        "id", "kind", "label", "subject", "state", "step", "error", "error_kind",
        "result", "created_at", "started_at", "finished_at", "progress",
        "priority", "seq", "_cancel_event", "_pause_event", "_cancel_hook",
    )

    def __init__(self, kind: str, label: str, subject: Any = None,
                 *, priority: int = 0) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.label = label
        #: Opaque key naming *what* this job works on, e.g. ``("demo", 7, "extract")``.
        #: Two jobs with the same subject do the same thing to the same thing, so
        #: the queue can refuse the second one -- see :meth:`JobManager.submit_unique`.
        self.subject = subject
        self.state = "queued"          # queued | running | paused | cancelling | done | error | cancelled
        self.step = "排队中…"
        self.error: Optional[str] = None
        #: 一类异常可能自带 `kind`（`app.ai.models.ModelUnavailable.kind == "models"`），
        #: 界面靠它把"没下权重"和"数据不合规"分成两种提示，而不是只显示一段红字。
        self.error_kind: Optional[str] = None
        self.result: Any = None
        self.progress: Optional[float] = None
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        #: 同一条队列内，数字越大越先；同优先级按 seq（提交顺序）稳定排序。
        self.priority = int(priority)
        self.seq = 0
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        #: Optional hook called when a *running* job is cancelled.  Extraction
        #: uses it to terminate its child process tree.
        self._cancel_hook: Optional[Callable[["Job"], None]] = None

    # -- progress API handed to the worker ---------------------------------
    def set_step(self, step: str, progress: Optional[float] = None) -> None:
        self.step = step
        if progress is not None:
            self.progress = max(0.0, min(1.0, float(progress)))

    def checkpoint(self) -> None:
        """Yield to a pending cancel/pause.  Call between indivisible steps.

        Cancellation wins over pausing: a cancel requested while the job was
        already pausing must still end it.
        """
        if self._cancel_event.is_set():
            raise JobCancelled()
        if self._pause_event.is_set():
            raise JobPaused()

    def attach_cancel_hook(self, hook: Optional[Callable[["Job"], None]]) -> None:
        """Register a callback for cancelling this running job.

        The hook can be attached a moment after submission; if a cancel got in
        first the hook is fired immediately so the child process still dies.
        """
        self._cancel_hook = hook
        if hook is not None and self._cancel_event.is_set():
            try:
                hook(self)
            except Exception:  # noqa: BLE001 - the queue must survive the hook
                traceback.print_exc()

    def clear_cancel_hook(self) -> None:
        self._cancel_hook = None

    def is_cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def is_pause_requested(self) -> bool:
        return self._pause_event.is_set()

    def to_dict(self) -> dict[str, Any]:
        now = time.time()
        end = self.finished_at or now
        state = self.state
        can = {
            "cancel": state in ("queued", "running", "paused"),
            "pause": state == "queued" or (
                state == "running" and not self._pause_event.is_set()
            ),
            "resume": state == "paused",
            "reorder": state == "queued",
        }
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "subject": list(self.subject) if isinstance(self.subject, tuple) else self.subject,
            "state": state,
            "step": self.step,
            "progress": self.progress,
            "error": self.error,
            "error_kind": self.error_kind,
            "result": self.result,
            "elapsed": round(end - (self.started_at or self.created_at), 1),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "priority": self.priority,
            "seq": self.seq,
            "cancel_requested": self._cancel_event.is_set(),
            "pause_requested": self._pause_event.is_set(),
            "can": can,
        }


class JobManager:
    """Fixed-size worker pool with a priority queue and a bounded history."""

    def __init__(self, workers: int = 1) -> None:
        #: 同时允许运行的任务数上限。减少时不会打断已经在跑的任务；见 set_workers。
        self._workers = max(1, int(workers))
        self._lock = threading.Lock()
        self._queue: list[tuple[Job, Callable[[Job], Any]]] = []
        #: Paused jobs keep their callable so resume can re-submit it.  They
        #: are deliberately not in ``_queue``: a paused job must not occupy a
        #: worker slot, and resuming starts its function again from the top.
        self._paused: dict[str, tuple[Job, Callable[[Job], Any]]] = {}
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque()
        self._threads: list[threading.Thread] = []
        self._wake = threading.Event()
        self._stopping = False
        self._running = 0
        self._seq = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Start the worker threads. Safe to call again after :meth:`stop`.

        The restartability matters: the test suite builds and tears down the
        whole app several times in one process, and a manager that could only
        ever run once would leave every later job stuck at "queued".
        """
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            if self._threads:
                return
            self._stopping = False
            self._spawn_workers_locked()

    def set_workers(self, workers: int) -> int:
        """Change how many jobs may run at the same time, without a restart.

        The manager used to bake ``workers`` into a fixed pool at construction.
        The extraction concurrency setting needs to move at runtime, and doing
        that by recreating the manager would lose queued / paused jobs.

        Increasing starts the missing worker threads right away.  Decreasing
        does not interrupt work that is already running: those jobs finish (or
        hit their own pause/cancel checkpoints), and only then does the lower
        cap apply to the next queued job.  Extra threads stay alive as sleepers
        so raising the value again is instant; the ``_running < _workers`` test
        in :meth:`_loop` is the real limit.
        """
        workers = max(1, int(workers))
        with self._lock:
            self._workers = workers
            if self._threads and not self._stopping:
                self._spawn_workers_locked()
        self._wake.set()
        return workers

    @property
    def workers(self) -> int:
        with self._lock:
            return self._workers

    def _spawn_workers_locked(self) -> None:
        """Top the live threads up to the current concurrency cap.

        Caller holds ``_lock`` (or is in ``start`` before any worker exists).
        An old, stopping worker can still be alive for a moment after ``stop``;
        pruning those here keeps a later ``start`` from counting them against
        the new pool.
        """
        self._threads = [t for t in self._threads if t.is_alive()]
        while len(self._threads) < self._workers:
            t = threading.Thread(
                target=self._loop,
                name=f"job-worker-{len(self._threads)}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 3.0) -> None:
        """Ask the workers to exit and wait briefly for them.

        A job already in flight is *not* interrupted -- ``_loop`` only checks
        the flag between jobs -- so ``timeout`` bounds the wait rather than
        guaranteeing the threads are gone. They are daemons, so a worker still
        draining a long extraction cannot hold up interpreter shutdown.

        Jobs still sitting in the queue or paused are dropped and marked
        cancelled.  They were never going to run, and keeping them would mean a
        later :meth:`start` silently resumes work that belongs to whoever
        queued it.  A paused job is just a queued callable that yielded its
        worker; it is dropped the same way.
        """
        self._stopping = True
        self._wake.set()
        with self._lock:
            dropped = [job for job, _ in self._queue]
            dropped += [job for job, _ in self._paused.values()]
            self._queue.clear()
            self._paused.clear()
            for job in dropped:
                job._cancel_event.set()
                job._pause_event.clear()
                self._mark_cancelled_locked(job)
                job.error = "服务已停止"
            threads = list(self._threads)
        for t in threads:  # joined outside the lock: _loop takes it too
            if t.is_alive():
                t.join(timeout=timeout)
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]

    # -- public API --------------------------------------------------------
    def submit(self, kind: str, label: str, fn: Callable[[Job], Any],
               *, subject: Any = None, priority: int = 0) -> Job:
        job = self._submit(kind, label, fn, subject=subject, unique=False,
                           priority=priority)
        assert job is not None      # unique=False never refuses
        return job

    def submit_unique(self, kind: str, label: str, fn: Callable[[Job], Any],
                      *, subject: Any, priority: int = 0) -> Optional[Job]:
        """Submit unless something for ``subject`` is already active.

        Returns ``None`` when the work is already spoken for.  This is what keeps
        one demo from being extracted twice: a manual 扫描 recovers every row
        that has no ``.csz`` yet, which includes the row a watcher poll queued
        two seconds ago, and handing that id to :func:`app.ingest.queue_extraction`
        again used to start a second full parse of the same file (58 s + 76 s for
        one demo in the report that found this).

        The check and the insert happen under one lock, so two threads racing to
        queue the same demo cannot both win.
        """
        return self._submit(kind, label, fn, subject=subject, unique=True,
                            priority=priority)

    def _submit(self, kind: str, label: str, fn: Callable[[Job], Any],
                *, subject: Any, unique: bool, priority: int = 0) -> Optional[Job]:
        with self._lock:
            if unique and subject is not None and self._active_for(subject):
                return None
            self._seq += 1
            job = Job(kind, label, subject, priority=priority)
            job.seq = self._seq
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > _HISTORY:
                old = self._order.popleft()
                stale = self._jobs.get(old)
                # Never evict something still in flight (paused / cancelling
                # count as in flight too).
                if stale is not None and is_active_state(stale.state):
                    self._order.append(old)
                    break
                self._jobs.pop(old, None)
            self._queue.append((job, fn))
        self._wake.set()
        return job

    def _active_for(self, subject: Any) -> bool:
        """Is a job for ``subject`` queued or running? (Call with ``_lock`` held.)"""
        return any(
            j.subject == subject and is_active_state(j.state)
            for j in self._jobs.values()
        )

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def find_active(self, subject: Any) -> Optional[Job]:
        """The unfinished job for ``subject``, if any.

        Used by callers that do not want to *replace* the work but to **watch**
        it: two browsers (or the replay page plus the stats tab) asking for the
        same round share one inference and one set of progress numbers instead
        of queueing a second identical job.
        """
        if subject is None:
            return None
        with self._lock:
            for j in self._jobs.values():
                if j.subject == subject and is_active_state(j.state):
                    return j
        return None

    def list(self, active_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            jobs = [self._jobs[i] for i in self._order if i in self._jobs]
        if active_only:
            jobs = [j for j in jobs if is_active_state(j.state)]
        return [j.to_dict() for j in reversed(jobs)]

    def has_active(self, kind: Optional[str] = None) -> bool:
        with self._lock:
            return any(
                is_active_state(j.state) and (kind is None or j.kind == kind)
                for j in self._jobs.values()
            )

    def pending_count(self) -> int:
        """Unfinished jobs, including paused and cancel-in-flight ones."""
        with self._lock:
            return sum(
                1 for j in self._jobs.values() if is_active_state(j.state)
            )

    def clear_finished(self) -> int:
        with self._lock:
            done = [
                jid for jid, j in self._jobs.items()
                if not is_active_state(j.state)
            ]
            for jid in done:
                self._jobs.pop(jid, None)
            self._order = deque(i for i in self._order if i in self._jobs)
        return len(done)

    # -- control -----------------------------------------------------------
    def _mark_cancelled_locked(self, job: Job) -> None:
        job.state = "cancelled"
        job.step = "已取消"
        job.error = None
        job.error_kind = None
        job._pause_event.clear()
        job.finished_at = time.time()
        job._cancel_hook = None

    def _drop_queued_locked(self, job_id: str) -> Optional[tuple[Job, Callable[[Job], Any]]]:
        """Remove a job from the ready queue; caller holds ``_lock``."""
        for i, entry in enumerate(self._queue):
            if entry[0].id == job_id:
                return self._queue.pop(i)
        return None

    def cancel(self, job_id: str) -> Job:
        """Request cancellation.  Returns the job in its immediate new state.

        A queued/paused job ends immediately.  A running job becomes
        ``cancelling`` and the worker flips it to ``cancelled`` at its next
        checkpoint (or after its cancel hook has taken effect).  We deliberately
        do not mark a running job terminal before its worker has unwound: the
        cleanup guards read this state.
        """
        hook: Optional[Callable[[Job], None]] = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            state = job.state
            if state in ("queued", "paused"):
                if state == "queued":
                    self._drop_queued_locked(job_id)
                else:
                    self._paused.pop(job_id, None)
                job._cancel_event.set()
                job._pause_event.clear()
                self._mark_cancelled_locked(job)
                return job
            if state == "running":
                job._cancel_event.set()
                job._pause_event.clear()
                job.state = "cancelling"
                hook = job._cancel_hook
            elif state == "cancelling":
                job._cancel_event.set()
                return job
            else:
                raise JobStateError("任务已经结束，不能取消")
        if hook is not None:
            try:
                hook(job)
            except Exception:  # noqa: BLE001 - control must not die on a hook
                traceback.print_exc()
        return job

    def pause(self, job_id: str) -> Job:
        """Pause a queued job now, or request a running job pause at a checkpoint."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            state = job.state
            if state == "queued":
                entry = self._drop_queued_locked(job_id)
                if entry is not None:
                    self._paused[job_id] = entry
                job._pause_event.set()
                job.state = "paused"
                return job
            if state == "running":
                job._pause_event.set()
                return job
            if state == "paused":
                return job
            raise JobStateError("这个任务当前不能暂停")

    def resume(self, job_id: str) -> Job:
        """Put a paused job back in the ready queue, keeping its priority."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.state != "paused":
                raise JobStateError("只有已暂停的任务可以恢复")
            entry = self._paused.pop(job_id, None)
            if entry is None:
                raise JobStateError("暂停任务的数据已不存在，请重新提交")
            job._pause_event.clear()
            job.state = "queued"
            self._queue.append(entry)
        self._wake.set()
        return job

    def reorder(self, job_ids: Iterable[str]) -> list[Job]:
        """Apply a complete order for the queued jobs of this manager.

        The caller must pass *every* currently queued job in the desired run
        order.  Requiring the exact set is what makes a stale UI list safe: if
        a job started/finished or a new one was added meanwhile, the request is
        rejected instead of silently shuffling an unexpected set.

        Priorities are rewritten densely (first id gets N, the last 1).  New
        submissions default to priority 0, so they go after manually arranged
        pending work until the user drags them too.
        """
        wanted = [str(x) for x in job_ids]
        if len(set(wanted)) != len(wanted):
            raise JobStateError("排序列表里有重复的任务")
        with self._lock:
            queued = {job.id: (job, fn) for job, fn in self._queue
                      if is_active_state(job.state)}
            if set(wanted) != set(queued):
                raise JobStateError("排队列表已经变化，请刷新后再试")
            n = len(wanted)
            ordered: list[tuple[Job, Callable[[Job], Any]]] = []
            for index, jid in enumerate(wanted):
                job, fn = queued[jid]
                job.priority = n - index
                ordered.append((job, fn))
            self._queue = ordered
            return [job for job, _ in ordered]

    # -- worker ------------------------------------------------------------
    def _pick_locked(self) -> Optional[tuple[Job, Callable[[Job], Any]]]:
        """Pop the highest-priority ready job.  Caller holds ``_lock``."""
        if not self._queue:
            return None
        best = min(
            range(len(self._queue)),
            key=lambda i: (-self._queue[i][0].priority, self._queue[i][0].seq),
        )
        return self._queue.pop(best)

    def _loop(self) -> None:
        while not self._stopping:
            item: Optional[tuple[Job, Callable[[Job], Any]]] = None
            with self._lock:
                # ``_running`` counts jobs that have been popped but not yet
                # reached a terminal / paused state.  Multiple workers share it,
                # so a lowered cap takes effect for every next dispatch, not
                # just for one thread.
                if self._queue and self._running < self._workers:
                    item = self._pick_locked()
                    if item is not None:
                        job, _fn = item
                        job.state = "running"
                        job.started_at = time.time()
                        job._pause_event.clear()
                        self._running += 1
            if item is None:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue

            job, fn = item
            job.set_step("开始…")
            try:
                job.checkpoint()
                result = fn(job)
            except JobPaused:
                with self._lock:
                    self._running -= 1
                    if job._cancel_event.is_set() or self._stopping:
                        job._cancel_event.set()
                        self._mark_cancelled_locked(job)
                    else:
                        job.state = "paused"
                        job._pause_event.set()
                        job._cancel_hook = None
                        self._paused[job.id] = (job, fn)
                continue
            except JobCancelled:
                with self._lock:
                    self._running -= 1
                    self._mark_cancelled_locked(job)
                continue
            except _FATAL:
                # Never swallow a real shutdown request.
                with self._lock:
                    self._running -= 1
                    job.state = "error"
                    job.error = "已中断"
                    job.step = "失败"
                    job.finished_at = time.time()
                    job._cancel_hook = None
                raise
            except BaseException as exc:  # noqa: BLE001 - surfaced to the UI
                # BaseException, not Exception, on purpose: demoparser2 is Rust
                # and panics on a malformed demo, and PyO3 surfaces that as
                # PanicException, which inherits from BaseException.  Catching
                # only Exception would let one corrupt .dem kill the worker
                # thread and wedge the queue with every later job stuck at
                # "queued" -- with the failing job left reading "running".
                with self._lock:
                    self._running -= 1
                    if job._cancel_event.is_set():
                        # Cancellation can make a blocking read / subprocess
                        # call raise as its side effect: that is still a
                        # cancelled job, not a failed one.
                        self._mark_cancelled_locked(job)
                        continue
                    if job._pause_event.is_set() and not self._stopping:
                        job.state = "paused"
                        job._cancel_hook = None
                        self._paused[job.id] = (job, fn)
                        continue
                    job.state = "error"
                    job.error = _concise(exc)
                    # 异常类可以自带 `kind`（AI 那边是 models / features），界面用它
                    # 区分"去下权重"和"这场数据算不了"，而不是只显示一段红字。
                    job.error_kind = getattr(exc, "kind", None)
                    job.step = "失败"
                    job.finished_at = time.time()
                    job._cancel_hook = None
                traceback.print_exc()
                continue
            else:
                with self._lock:
                    self._running -= 1
                    if job._cancel_event.is_set() or job.state == "cancelling":
                        # The cancel arrived after the work returned but before
                        # the worker could commit its result.  Keep the
                        # cancellation truthful; the side effects are whatever
                        # the function already completed.
                        job.result = result
                        self._mark_cancelled_locked(job)
                    else:
                        job.result = result
                        job.state = "done"
                        job.set_step(job.step if job.step != "开始…" else "完成", 1.0)
                        job.finished_at = time.time()
                        job._pause_event.clear()
                        job._cancel_hook = None

    # -- small helpers used by tests / callers -----------------------------
    def running_count(self) -> int:
        with self._lock:
            return self._running


def _concise(exc: BaseException, limit: int = 400) -> str:
    """Compress an exception into one actionable line for a toast.

    ``demo_extract``'s ``SideChannelError`` embeds a whole Go panic stack;
    pasting tens of KB into a toast helps nobody.
    """
    msg = str(exc).strip() or type(exc).__name__
    lines = [ln.rstrip() for ln in msg.splitlines() if ln.strip()]
    keep: list[str] = []
    for ln in lines:
        if ln.startswith(("goroutine ", "created by ", "runtime.", "reflect.")):
            break
        if "/pkg/mod/" in ln or ln.startswith(("panic(", "github.com/")):
            continue
        keep.append(ln)
        if len(keep) >= 4:
            break
    text = "\n".join(keep) if keep else (lines[0] if lines else type(exc).__name__)
    if len(text) > limit:
        text = text[:limit].rstrip() + " …"
    if "unable to find existing entity" in msg or "unexpected team" in msg:
        text += (
            "\n提示：火/烟辅助程序（sidechannel）的 demoinfocs 版本过旧，"
            "需要 v5.3.0（2026-11-11 之后录的 demo 尤其）。"
            "重新编译：bash tools/demo_extract/build_sidechannel.sh"
        )
    return text


#: Process-wide queue. One worker by default: extraction is CPU- and
#: memory-heavy and parallel runs mostly fight each other.
manager = JobManager(workers=1)
