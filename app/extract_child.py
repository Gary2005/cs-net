"""Child-process entry for one demo extraction.

``app.ingest.run_extraction`` normally does not run in the web process: it
starts this module in a fresh interpreter and reads its progress from stdout.
The reason is the GIL -- see the long comment above ``run_extraction`` in
:mod:`app.ingest`.  demoparser2's Rust calls hold it for seconds at a time, so
a parse on a server thread freezes every HTTP request behind it.

Protocol
--------
One record per line, each prefixed with :data:`REPORT_PREFIX` and carrying a
JSON object::

    {"type": "progress", "step": "解析 demo（每个 tick）…", "progress": 0.1}
    {"type": "result",   "result": {"demo_id": 7, "rounds": 24, ...}}
    {"type": "error",    "error": "…", "error_kind": null}

Everything else on stdout is a normal log line and is forwarded by the parent.

The child does **not** queue avatars or the automatic AI analysis: those queues
live in the server process.  It only does the parse, the ``.csz``, the
obstruction cache, the metadata and the thumbnail, and reports the small result
dict.  The parent queues the follow-ups once it has seen ``result``.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

#: Tag that makes a stdout line a protocol record.  A third-party parser would
#: have to print this at the start of a line to be mistaken for one; the newline
#: itself is still the record separator (never use ``\x1e`` here: ``splitlines``
#: treats it as a line break, which quietly eats the prefix).
REPORT_PREFIX = "@@CSNET@@ "


def _emit(kind: str, **fields: Any) -> None:
    record = {"type": kind, **fields}
    sys.stdout.write(
        REPORT_PREFIX + json.dumps(record, ensure_ascii=False, default=str) + "\n"
    )
    sys.stdout.flush()


class _ChildJob:
    """The slice of :class:`app.jobs.Job` that ``run_extraction_here`` uses."""

    id = "child"
    kind = "extract"
    label = ""
    state = "running"
    step = ""
    error: Optional[str] = None
    error_kind: Optional[str] = None
    progress: Optional[float] = None

    def set_step(self, step: str, progress: Optional[float] = None) -> None:
        self.step = str(step)
        if progress is not None:
            self.progress = float(progress)
        _emit("progress", step=self.step, progress=self.progress)

    def checkpoint(self) -> None:
        """The child has no queue controls; the parent stops it by killing it."""
        return None


def worker(demo_id: int) -> int:
    """Run one extraction and report it.  Returns a process exit code."""
    from . import ingest, jobs

    job = _ChildJob()
    try:
        result = ingest.run_extraction_here(demo_id, job, followups=False)
    except BaseException as exc:  # noqa: BLE001 - reported, never swallowed
        traceback.print_exc()
        _emit("error", error=jobs._concise(exc),
              error_kind=getattr(exc, "kind", None))
        return 1
    _emit("result", result=result)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m app.extract_child",
        description="Extract one demo out of the server process (internal).",
    )
    ap.add_argument("--demo-id", type=int, required=True)
    ap.add_argument("--data-dir", required=True,
                    help="the library the row lives in (the parent passes its DATA_DIR)")
    args = ap.parse_args(argv)

    # stdout is a pipe read as UTF-8 by the parent; do not leave it on cp936.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    # The child must open the same library as the parent.  This rebinds the
    # module-level path constants before `ingest` reads any of them.
    from . import config

    config.use_library(Path(args.data_dir))
    return worker(args.demo_id)


def worker_main(argv: Optional[list[str]] = None) -> int:
    """Entry point for a frozen build (``cs-net.exe --extract-worker ...``)."""
    args = list(sys.argv[1:] if argv is None else argv)
    args = [a for a in args if a != "--extract-worker"]
    return main(args)


if __name__ == "__main__":
    raise SystemExit(main())
