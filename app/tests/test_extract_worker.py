#!/usr/bin/env python3
"""Extraction process boundary: progress protocol, error mapping, switch.

Demo parsing runs in a child process because demoparser2 holds the GIL for
seconds (see ``app/ingest.py``).  These checks use a stand-in child command, so
no real demo is parsed and nothing takes more than a fraction of a second.

Run:  python app/tests/test_extract_worker.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

from app import config, db, extract_child, ingest  # noqa: E402

_passed = 0
_failed: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  \u2713 {name}")
    else:
        _failed.append(name)
        print(f"  \u2717 {name}" + (f"\n      {detail}" if detail else ""))


def eq(name: str, got, want) -> None:
    check(name, got == want, f"got {got!r}, want {want!r}")


def scratch():
    base = _ROOT / ".build" / "test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    return base / uuid.uuid4().hex[:12]


@contextlib.contextmanager
def scratch_env():
    saved = {k: getattr(config, k) for k in
             ("DATA_DIR", "CONFIG_PATH", "LIBRARY_DB", "CSZ_DIR", "THUMB_DIR",
              "AVATAR_DIR")}
    tmp = scratch()
    tmp.mkdir()
    config.DATA_DIR = tmp
    config.CONFIG_PATH = tmp / "config.json"
    config.LIBRARY_DB = tmp / "library.db"
    config.CSZ_DIR = tmp / "csz"
    config.THUMB_DIR = tmp / "thumbs"
    config.AVATAR_DIR = tmp / "avatars"
    for p in (config.CSZ_DIR, config.THUMB_DIR, config.AVATAR_DIR):
        p.mkdir(parents=True, exist_ok=True)
    db.init_db()
    try:
        yield tmp
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        shutil.rmtree(tmp, ignore_errors=True)


class FakeJob:
    def __init__(self) -> None:
        self.step = ""
        self.progress = None
        self.error_kind = None
        self._cancelled = False
        self._paused = False

    def set_step(self, step, progress=None) -> None:
        self.step = str(step)
        if progress is not None:
            self.progress = float(progress)

    def checkpoint(self) -> None:
        from app import jobs

        if self._cancelled:
            raise jobs.JobCancelled()
        if self._paused:
            raise jobs.JobPaused()

    def attach_cancel_hook(self, hook) -> None:
        self._hook = hook

    def clear_cancel_hook(self) -> None:
        self._hook = None

    def is_cancel_requested(self) -> bool:
        return self._cancelled

    def is_pause_requested(self) -> bool:
        return self._paused


def _child_script(body: str) -> str:
    return (
        "import json, sys\n"
        f"P = {extract_child.REPORT_PREFIX!r}\n"
        "def emit(kind, **fields):\n"
        "    print(P + json.dumps({'type': kind, **fields}, ensure_ascii=False), flush=True)\n"
        + body
    )


def test_parent_mirrors_progress() -> None:
    print("\nparent mirrors the child's progress")
    body = (
        "emit('progress', step='解析 demo…', progress=0.25)\n"
        "print('a log line from the parser')\n"
        "emit('progress', step='写 .csz…', progress=0.7)\n"
        "emit('result', result={'demo_id': 7, 'rounds': 3, 'map': 'de_inferno'})\n"
    )
    original_argv = ingest._child_argv
    original_after = ingest._after_extraction
    followed: list[int] = []
    ingest._child_argv = lambda demo_id: [sys.executable, "-c", _child_script(body)]
    ingest._after_extraction = lambda demo_id, job, cfg=None: followed.append(demo_id)
    try:
        job = FakeJob()
        result = ingest._run_extraction_in_child(7, job)
        eq("the result dict comes back", result,
           {"demo_id": 7, "rounds": 3, "map": "de_inferno"})
        eq("the last progress line is on the job", job.step, "写 .csz…")
        eq("with its percentage", job.progress, 0.7)
        check("follow-ups run in the server process", followed == [7], str(followed))
    finally:
        ingest._child_argv = original_argv
        ingest._after_extraction = original_after


def test_child_error_reaches_row_and_job() -> None:
    print("\na child failure is an error, not a stuck 提取中")
    body = (
        "emit('error', error='demoparser2 exploded', error_kind='features')\n"
        "sys.exit(3)\n"
    )
    original_argv = ingest._child_argv
    ingest._child_argv = lambda demo_id: [sys.executable, "-c", _child_script(body)]
    try:
        with scratch_env() as tmp:
            src = tmp / "bad.dem"
            src.write_bytes(b"not a demo")
            demo_id = db.upsert_demo(str(src), filename="bad.dem",
                                     status="discovered")
            job = FakeJob()
            raised = None
            try:
                ingest._run_extraction_in_child(demo_id, job)
            except RuntimeError as exc:
                raised = str(exc)
            check("the job raises with the child's message",
                  raised == "demoparser2 exploded", str(raised))
            eq("the error kind survives for the UI", job.error_kind, "features")
            row = db.get_demo(demo_id)
            eq("the row is not left extracting", row["status"], db.STATUS_ERROR)
            eq("and carries the reason", row["error_msg"], "demoparser2 exploded")
    finally:
        ingest._child_argv = original_argv


def test_child_protocol() -> None:
    print("\nthe worker side writes the same protocol")
    original = ingest.run_extraction_here

    def fake(demo_id, job, *, followups=True):
        job.set_step("解析 demo…", 0.4)
        if followups:  # the real child must not start in-process follow-ups
            raise AssertionError("child asked for follow-ups")
        return {"demo_id": demo_id, "rounds": 2}

    ingest.run_extraction_here = fake
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = extract_child.worker(9)
        eq("worker exits 0", code, 0)
        records = []
        for line in buf.getvalue().split("\n"):
            if line.startswith(extract_child.REPORT_PREFIX):
                records.append(json.loads(line[len(extract_child.REPORT_PREFIX):]))
        check("progress and result records were written",
              [r["type"] for r in records] == ["progress", "result"], str(records))
        eq("result carries the return value", records[-1]["result"],
           {"demo_id": 9, "rounds": 2})
    finally:
        ingest.run_extraction_here = original


def test_switch() -> None:
    print("\nthe process boundary can be switched off")
    original_child = ingest._run_extraction_in_child
    original_here = ingest.run_extraction_here
    calls: list[str] = []
    ingest._run_extraction_in_child = lambda demo_id, job: calls.append("child") or {}
    ingest.run_extraction_here = lambda demo_id, job: calls.append("here") or {}
    saved = os.environ.pop(ingest.IN_PROCESS_ENV, None)
    try:
        ingest.run_extraction(1, FakeJob())
        eq("default runs in a child", calls[-1], "child")
        os.environ[ingest.IN_PROCESS_ENV] = "1"
        ingest.run_extraction(1, FakeJob())
        eq("the escape hatch runs it here", calls[-1], "here")
    finally:
        os.environ.pop(ingest.IN_PROCESS_ENV, None)
        if saved is not None:
            os.environ[ingest.IN_PROCESS_ENV] = saved
        ingest._run_extraction_in_child = original_child
        ingest.run_extraction_here = original_here


def test_frozen_entry() -> None:
    print("\na frozen build re-enters the exe with --extract-worker")
    from app import desktop

    original = extract_child.worker_main
    original_main = extract_child.main
    seen: list[list[str]] = []
    extract_child.worker_main = lambda argv: seen.append(list(argv)) or 42
    try:
        code = desktop.main(["--extract-worker", "--demo-id", "3",
                             "--data-dir", "C:/data"])
        eq("the worker's exit code is returned", code, 42)
        check("desktop hands the raw argv to the worker",
              seen and seen[0][0] == "--extract-worker", str(seen))
        check("the worker gets the normal arguments",
              seen and "--demo-id" in seen[0] and "3" in seen[0], str(seen))

        sent: list[list[str]] = []
        extract_child.worker_main = original
        extract_child.main = lambda argv: sent.append(list(argv)) or 0
        extract_child.worker_main(["--extract-worker", "--demo-id", "3"])
        check("worker_main strips the mode flag before argparse",
              sent and "--extract-worker" not in sent[0], str(sent))
    finally:
        extract_child.worker_main = original
        extract_child.main = original_main


def test_extraction_child_can_be_paused_and_cancelled() -> None:
    print("\npausing / cancelling a child-process extraction")
    from app import jobs as jobs_mod

    body = (
        "import time\n"
        "for i in range(400):\n"
        "    emit('progress', step=f'tick {i}', progress=0.1)\n"
        "    time.sleep(0.02)\n"
    )
    original_argv = ingest._child_argv
    ingest._child_argv = lambda demo_id: [sys.executable, "-c", _child_script(body)]
    manager = jobs_mod.JobManager(workers=1)
    manager.start()
    try:
        with scratch_env() as tmp:
            src = tmp / "slow.dem"
            src.write_bytes(b"x")
            demo_id = db.upsert_demo(str(src), filename="slow.dem",
                                     status=db.STATUS_DISCOVERED)

            def wait_state(job, states, timeout=8.0):
                deadline = time.time() + timeout
                while job.state not in states and time.time() < deadline:
                    time.sleep(0.01)
                return job.state

            job = manager.submit(
                "extract", "提取 slow.dem",
                lambda j: ingest._run_extraction_in_child(demo_id, j),
            )
            deadline = time.time() + 8.0
            while not (job.step.startswith("tick ") and job.state == "running") \
                    and time.time() < deadline:
                time.sleep(0.01)
            eq("the fake child is emitting ticks", job.step.startswith("tick "), True)
            # The child's own run_extraction_here marks the row while working.
            db.update_demo(demo_id, status=db.STATUS_EXTRACTING)
            manager.pause(job.id)
            eq("a pause kills the child and reaches paused",
               wait_state(job, ("paused",)), "paused")
            eq("the interrupted row goes back to discovered",
               db.get_demo(demo_id)["status"], db.STATUS_DISCOVERED)
            eq("cancelling a paused job is immediate",
               manager.cancel(job.id).state, "cancelled")

            # Now the running-cancel path: the child is alive and blocked on
            # its tick loop, the parent is blocked reading its stdout.
            job2 = manager.submit(
                "extract", "提取 slow.dem",
                lambda j: ingest._run_extraction_in_child(demo_id, j),
            )
            deadline = time.time() + 8.0
            while not (job2.step.startswith("tick ") and job2.state == "running") \
                    and time.time() < deadline:
                time.sleep(0.01)
            eq("second child is running", job2.state, "running")
            db.update_demo(demo_id, status=db.STATUS_EXTRACTING)
            manager.cancel(job2.id)
            check("running cancel starts in cancelling",
                  job2.state in ("cancelling", "cancelled"), job2.state)
            eq("the child is killed and the job cancelled",
               wait_state(job2, ("cancelled",)), "cancelled")
            eq("cancel is not an error", job2.error, None)
            eq("the row is not stuck in extracting",
               db.get_demo(demo_id)["status"], db.STATUS_DISCOVERED)
    finally:
        ingest._child_argv = original_argv
        manager.stop(timeout=2.0)


def main() -> int:
    test_parent_mirrors_progress()
    test_child_error_reaches_row_and_job()
    test_child_protocol()
    test_switch()
    test_frozen_entry()
    test_extraction_child_can_be_paused_and_cancelled()
    print()
    if _failed:
        print(f"{len(_failed)} failed / {_passed} passed")
        for name in _failed:
            print(f"  - {name}")
        return 1
    print(f"{_passed} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
