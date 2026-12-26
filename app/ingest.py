"""
Discovery and ingestion: turn a ``.dem`` on disk into a library row.

The pipeline has two deliberate stages, matching how the reference tool works
and how the data actually becomes available:

1. **Register** (fast).  Walk a watch root, hash the file, read the demo header
   and team names via :mod:`app.probe`, and write a ``discovered`` row.  This is
   cheap enough to run over a whole directory tree on every scan, and it is why
   the library can show map / source / teams before anything is extracted.
2. **Extract** (slow).  ``demo_extract.extract`` -> ``.csz`` -> scoreboard,
   roster, watched players, radar thumbnail.  Only this stage needs the heavy
   parser, and it runs on the job queue.

Content deduplication happens at registration: if a byte-identical demo is
already in the library with a valid ``.csz``, the new row points at the same
``.csz`` instead of extracting a second time.  ``delete_csz`` therefore only
unlinks a file when no other row still references it.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from . import avatars, config, db, jobs, metadata, paths, probe, radar

#: Exceptions that mean "the process is going away", not "this demo is bad".
_FATAL = (KeyboardInterrupt, SystemExit, GeneratorExit)

# ── module plumbing ──────────────────────────────────────────────────────────

_TOOLS = config.ROOT / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))


def _demo_extract():
    """Import ``demo_extract`` lazily so a missing dep cannot break startup."""
    from demo_extract import codec, extract  # noqa: PLC0415

    return codec, extract


# ── small helpers ────────────────────────────────────────────────────────────

_SAFE = re.compile(r"[^A-Za-z0-9_.\u4e00-\u9fff-]+")


def safe_stem(name: str, limit: int = 80) -> str:
    """A filesystem-safe stem that still reads like the original name."""
    stem = Path(name).stem
    stem = _SAFE.sub("_", stem).strip("_")
    return (stem or "demo")[:limit]


def file_md5(path: Path, chunk: int = 4 << 20) -> str:
    """MD5 of a file, read in 4 MB blocks so a 500 MB demo does not load whole."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def csz_path_for(dem_path: Path, md5: str) -> Path:
    """Where the ``.csz`` for this demo lives.

    The digest is part of the name so two copies of the same demo land on one
    file, and the original stem stays readable for anyone browsing the folder.
    """
    return config.CSZ_DIR / f"{safe_stem(dem_path.name)}__{md5[:8]}.csz"


def _drop_other_encoding(path: Path) -> None:
    """写完 WebP 缩略图之后，删掉同一场留下的旧 PNG。

    换编码之后重新提取/重建一场，会在 ``demo_<id>.webp`` 旁边留下上次的
    ``demo_<id>.png``（170 KB 的垃圾，存储页还会把它算进占用）。文件名只由
    demo id 决定，所以同 stem 的 ``.png`` 一定是这一场的旧图。
    """
    if path.suffix.lower() != ".webp":
        return
    try:
        path.with_suffix(".png").unlink(missing_ok=True)
    except OSError:  # 只读 / 被占用：留到下次，不影响缩略图本身
        pass


def thumb_suffix() -> str:
    """``.webp`` when this Pillow can write it, else ``.png``.

    Checked rather than assumed: a Pillow built without libwebp makes ``save``
    raise, ingest swallows that (a thumbnail must never fail an extraction), and
    the library would silently end up with no thumbnails at all.
    """
    try:
        from PIL import features
    except Exception:  # pragma: no cover - Pillow missing entirely
        return ".png"
    try:
        return ".webp" if features.check("webp") else ".png"
    except Exception:  # pragma: no cover - older Pillow without features.check
        return ".png"


def thumb_path_for(demo_id: int) -> Path:
    return config.THUMB_DIR / f"demo_{demo_id}{thumb_suffix()}"


def legacy_thumb_path(path: Path) -> Optional[Path]:
    """Re-encode a pre-WebP PNG thumbnail in place; return the file to serve.

    Thumbnails used to be 640x640 lossless PNGs (~170 KB each, 10 MB for one
    page of cards).  New ones are written as WebP directly; the ones already on
    disk are converted here on their first request -- same pixels, ~1/5 of the
    bytes -- and the row's ``thumb_path`` is updated by the caller, so it happens
    exactly once per demo.

    Returns ``None`` when there is nothing to do, and on *any* failure: a broken
    file, a read-only folder or a Pillow without libwebp must still get the old
    picture served, because a thumbnail disappearing is worse than a big one.
    """
    if path.suffix.lower() != ".png":
        return None
    target = path.with_suffix(".webp")
    if target.is_file():
        # 已经转过了（并发请求里的后来者、或者上次删 PNG 失败）——直接发新的。
        return target
    if not path.is_file():
        return None
    try:
        from PIL import Image
    except Exception:  # pragma: no cover
        return None
    tmp = target.with_name(target.name + ".tmp")
    try:
        with Image.open(path) as im:
            im.convert("RGB").save(
                tmp, format="WEBP", quality=radar.THUMB_WEBP_QUALITY, method=4
            )
        tmp.replace(target)
    except Exception:  # noqa: BLE001 - 见 docstring
        tmp.unlink(missing_ok=True)
        return None
    path.unlink(missing_ok=True)
    return target


def _rel_or_abs(p: Path) -> str:
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


# ── registration ─────────────────────────────────────────────────────────────


def copy_into_library(src: Path, md5: Optional[str]) -> Path:
    """把 demo 复制进库里的 ``demos/``（设置里"复制 demo"打开时）。

    文件名带内容摘要，所以同一场比赛不会被复制第二遍；目标已存在且大小一致
    时直接复用。磁盘满、没有权限这类失败**不降级**：整次入库失败，错误
    原样报给用户（他说过要我报错，不要偷偷只存一半）。
    """
    dest_dir = config.demos_dir()
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"建不了库里的 demos 目录：{exc}") from exc

    digest = md5 or file_md5(src)
    dest = dest_dir / f"{safe_stem(src.name, 80)}__{digest[:8]}.dem"
    try:
        if dest.resolve() == src.resolve():
            return dest
        if dest.is_file() and dest.stat().st_size == src.stat().st_size:
            return dest
        shutil.copy2(src, dest)
    except OSError as exc:
        raise OSError(f"复制 demo 到库里失败（{dest}）：{exc}") from exc
    return dest


def move_into_library(src: Path, md5: str) -> Path:
    """上传件的落地版本：从暂存区挪进 ``demos/``，不复制第二遍。

    两边都在库里，同一个卷，``os.replace`` 是原子的重命名。
    """
    dest_dir = config.demos_dir()
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{safe_stem(src.name, 80)}__{md5[:8]}.dem"
        if dest.resolve() != src.resolve():
            os.replace(src, dest)
    except OSError as exc:
        raise OSError(f"把上传的 demo 移进库里失败：{exc}") from exc
    return dest


def discard_staging(row: dict[str, Any], cfg: Optional[config.Config] = None) -> bool:
    """提取成功后删掉上传暂存的 ``.dem``（"复制 demo"关着时库里只留 csz）。

    只碰 ``imports/`` 里的文件：扫描目录里的 demo 是用户自己的，不归库管。
    删除失败不抛：csz 已经写好了，留一份暂存最多占点空间，存储管理能清。
    """
    cfg = cfg or config.Config()
    if cfg.get("copy_demo", False):
        return False
    path = row.get("path")
    if not path:
        return False
    src = Path(path)
    try:
        if src.resolve().parent != config.imports_dir().resolve():
            return False
        src.unlink(missing_ok=True)
        return True
    except OSError as exc:
        print(f"[ingest] 暂存 demo 删除失败（{src}）：{exc}", flush=True)
        return False


def register_demo(
    path: str | Path,
    *,
    watch_root: Optional[str] = None,
    probe_file: bool = True,
    force_hash: bool = False,
    md5: Optional[str] = None,
    copy: bool = False,
    db_path: Optional[Path] = None,
) -> tuple[int, bool]:
    """Register (or refresh) a ``.dem`` in the library.

    Returns ``(demo_id, is_new)``.  A row that is already ``ready`` keeps its
    parsed metadata and user annotations -- only identity fields are refreshed,
    so a re-scan never destroys an edited display name or a note.

    Hashing a 300 MB demo costs about a second, which is far too much to repeat
    on every watcher poll, so an unchanged file reuses the digest already on its
    row.  Pass ``force_hash=True`` (the UI's "强制重新扫描") to override.

    ``md5`` is a digest the caller already computed while the bytes were being
    written -- that is how an upload lands on disk, one pass, hash as it goes.
    Supplying it saves reading the same 300 MB a second time just to hash it.

    ``copy=True`` (the "复制 demo" setting) copies the file into the library and
    points the row at the copy, remembering where it came from in
    ``source_path``.  A re-scan of the same source finds that column and returns
    the existing row instead of adding the match a second time.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no such demo: {p}")

    abs_path = _rel_or_abs(p)
    if copy:
        known = db.get_by_source(abs_path, db_path)
        if known is not None:
            return int(known["id"]), False

    existing = db.get_by_path(abs_path, db_path)
    is_new = existing is None
    if copy and existing is not None:
        # 这场之前已经按"不复制"入过库。设置只作用于新入库的 demo，这里不再
        # 复制一份、也不另开一行（否则重扫一次库里就多一条）。
        return int(existing["id"]), False
    size = p.stat().st_size

    fields: dict[str, Any] = {
        "filename": p.name,
        "file_size": size,
    }
    # The date on the row is the *file's* mtime until the user corrects it.  A
    # re-scan must not put the download time back over a date they typed.
    if (existing or {}).get("match_date_source") in (None, "", "file"):
        fields["match_date"] = metadata.match_date_from_file(p)
        fields["match_date_source"] = "file"
    if watch_root:
        fields["watch_root"] = watch_root

    # -- hash + content dedup ------------------------------------------------
    if md5 is None and not force_hash and existing and existing.get("content_md5") and \
            existing.get("file_size") == size:
        md5 = existing["content_md5"]
    elif md5 is None:
        try:
            md5 = file_md5(p)
        except OSError:
            md5 = None

    if md5:
        fields["content_md5"] = md5
        twin = db.get_by_md5(md5, db_path)
        if twin and twin["id"] != (existing or {}).get("id") and twin.get("csz_path"):
            if Path(twin["csz_path"]).is_file():
                if copy:
                    # 库里已经有同一份内容：复制模式下不再存第二份。
                    return int(twin["id"]), False
                # Same bytes, already extracted: reuse everything derived from
                # the .csz rather than parsing the same demo twice.
                fields.setdefault("csz_path", twin["csz_path"])
                for key in (
                    "map_name", "total_rounds", "duration_mins", "server_name",
                    "team_a_name", "team_b_name", "team_a_score", "team_b_score",
                    "players_json", "scoreboard_json",
                ):
                    if twin.get(key) is not None:
                        fields.setdefault(key, twin[key])
                fields.setdefault("status", db.STATUS_READY)
                fields.setdefault("parsed_at", twin.get("parsed_at"))

    if copy:
        stored = copy_into_library(p, md5)
        if stored.resolve() != p.resolve():
            fields["source_path"] = abs_path
        abs_path = _rel_or_abs(stored)
        existing = db.get_by_path(abs_path, db_path)
        is_new = existing is None

    # -- cheap probe ---------------------------------------------------------
    if probe_file and "status" not in fields:
        info = probe.probe_demo(p)
        if info.get("map_name"):
            fields["map_name"] = info["map_name"]
        if info.get("server_name"):
            fields["server_name"] = info["server_name"]
        fields["source"] = config.infer_source(info.get("server_name") or "", p.name)
    elif "source" not in fields and is_new:
        fields["source"] = config.infer_source(p.name)

    if is_new:
        fields["status"] = fields.get("status", db.STATUS_DISCOVERED)

    # A user-edited source must survive a re-scan.
    if existing and existing.get("source") and existing.get("status") == db.STATUS_READY:
        fields.pop("source", None)

    demo_id = db.upsert_demo(abs_path, db_path=db_path, **fields)
    return demo_id, is_new


# ── zip handling ─────────────────────────────────────────────────────────────


def extract_zip_demos(
    zip_path: Path, *, db_path: Optional[Path] = None
) -> tuple[list[Path], Optional[str]]:
    """Unpack every ``.dem`` inside a ``.zip`` next to the archive.

    Platform clients (5E in particular) hand you a zip rather than a demo.
    Returns ``(extracted_paths, error)``.  An already-extracted member is reused
    when its size matches, so a re-scan does not duplicate files.
    """
    out: list[Path] = []
    try:
        st = zip_path.stat()
    except OSError as exc:
        return out, f"无法读取 zip：{exc}"

    if db.zip_seen(_rel_or_abs(zip_path), st.st_mtime_ns, st.st_size, db_path):
        # Already unpacked; still report the members that exist so a scan can
        # register them if the library row was deleted.
        try:
            with zipfile.ZipFile(zip_path) as zf:
                for info in zf.infolist():
                    if info.filename.lower().endswith(".dem"):
                        cand = zip_path.parent / Path(info.filename).name
                        if cand.is_file():
                            out.append(cand)
        except (OSError, zipfile.BadZipFile):
            pass
        return out, None

    try:
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".dem"):
                    continue
                target = zip_path.parent / Path(info.filename).name
                if target.exists() and target.stat().st_size == info.file_size:
                    out.append(target)
                    continue
                if target.exists():
                    # Never clobber: keep both, clearly named.
                    target = target.with_name(
                        f"{target.stem}_fromzip_{safe_stem(zip_path.name, 24)}_{len(out)}.dem"
                    )
                tmp = target.with_suffix(".dem.partial")
                with zf.open(info) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 << 20)
                tmp.replace(target)
                out.append(target)
    except zipfile.BadZipFile as exc:
        return out, f"zip 损坏或缺少中央目录（部分 5E 回放包如此）：{exc}"
    except OSError as exc:
        return out, f"解压失败：{exc}"

    db.mark_zip(_rel_or_abs(zip_path), st.st_mtime_ns, st.st_size, db_path)
    return out, None


# ── scanning ─────────────────────────────────────────────────────────────────


def _iter_candidates(root: Path, depth: int) -> Iterable[Path]:
    """Yield ``.dem`` / ``.zip`` files under ``root``, at most ``depth`` deep."""
    if depth <= 0:
        for entry in sorted(root.iterdir()):
            if entry.is_file() and entry.suffix.lower() in (".dem", ".zip"):
                yield entry
        return
    root_depth = len(root.parts)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if len(path.parts) - root_depth > depth:
            continue
        if path.suffix.lower() in (".dem", ".zip"):
            yield path


def scan_roots(
    roots: Optional[list[dict]] = None,
    *,
    progress: Optional[Callable[[str, Optional[float]], None]] = None,
    checkpoint: Optional[Callable[[], None]] = None,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Walk every enabled watch root and register what is found.

    Returns a summary ``{scanned, registered, skipped, zips, errors, new_ids}``.
    ``new_ids`` is what the caller queues for extraction.
    """
    cfg = config.Config() if roots is None else None
    if roots is None:
        roots = [r for r in (cfg.get("watch_roots") or []) if r.get("enabled", True)]

    def report(msg: str, pct: Optional[float] = None) -> None:
        if progress:
            progress(msg, pct)

    def guard() -> None:
        if checkpoint is not None:
            checkpoint()

    summary: dict[str, Any] = {
        "scanned": 0, "registered": 0, "skipped": 0,
        "zips": 0, "errors": [], "new_ids": [], "recovered": 0,
    }

    for i, root in enumerate(roots):
        guard()
        raw = root.get("path")
        if not raw:
            continue
        base = Path(config.expand(raw))
        if not base.is_dir():
            summary["errors"].append(f"{raw}：目录不存在")
            continue
        depth = int(root.get("depth", 2) or 0)
        report(f"扫描 {base} …", i / max(1, len(roots)))
        try:
            candidates = list(_iter_candidates(base, depth))
        except OSError as exc:
            summary["errors"].append(f"{base}：{exc}")
            continue

        for cand in candidates:
            guard()
            if cand.suffix.lower() == ".zip":
                summary["zips"] += 1
                extracted, err = extract_zip_demos(cand, db_path=db_path)
                if err:
                    summary["errors"].append(f"{cand.name}：{err}")
                candidates_extra = extracted
            else:
                candidates_extra = [cand]

            for dem in candidates_extra:
                guard()
                summary["scanned"] += 1
                try:
                    demo_id, is_new = register_demo(
                        dem, watch_root=str(base), db_path=db_path
                    )
                except (OSError, ValueError) as exc:
                    summary["errors"].append(f"{dem.name}：{exc}")
                    continue
                if is_new:
                    summary["registered"] += 1
                    summary["new_ids"].append(demo_id)
                else:
                    summary["skipped"] += 1

    # Pick up work orphaned by a restart: a demo that was discovered (or was
    # mid-extraction) when the process died has no .csz and would otherwise sit
    # at "待入库" forever, because nothing re-queues an existing row.
    guard()
    orphans = [i for i in db.unfinished_ids(db_path) if i not in set(summary["new_ids"])]
    if orphans:
        summary["recovered"] = len(orphans)
        summary["new_ids"].extend(orphans)

    report("扫描完成", 1.0)
    guard()
    return summary


# ── the extraction pipeline ──────────────────────────────────────────────────


def _queue_auto_ai(demo_id: int, job: Optional[jobs.Job] = None,
                   cfg: Optional[config.Config] = None) -> Optional[str]:
    """入库之后自动排一次 AI 分析（设置项 ``auto_ai``，默认开）。

    单独一个函数只为了能直接测：``run_extraction`` 本身要真的解析一份 demo。
    没下权重 / 没装 torch 时 :func:`app.ai.prewarm.queue_demo` 安静返回 ``None``
    —— AI 的可用性不该拖垮提取，装好权重后在库页面点一次「一键分析」就能把历史
    的补上。任何意外也只打印，提取已经成功了。
    """
    cfg = config.Config() if cfg is None else cfg
    if not cfg.get("auto_ai", True):
        return None
    try:
        from .ai import prewarm

        job_id = prewarm.queue_demo(demo_id)
    except Exception as exc:  # noqa: BLE001
        print(f"[ai] demo {demo_id} 排队失败：{type(exc).__name__}: {exc}")
        return None
    if job_id and job is not None:
        job.set_step("已排队 AI 分析", 0.98)
    return job_id


def _ticker(job: jobs.Job, base: str):
    """Context manager that keeps a job's step text counting up while it blocks.

    ``demo_extract.extract`` gives no progress callbacks, so the honest thing to
    show is which phase we are in and how long it has been running.
    """
    import contextlib
    import threading

    @contextlib.contextmanager
    def _cm():
        stop = threading.Event()
        t0 = time.time()

        def run() -> None:
            while not stop.wait(1.0):
                job.set_step(f"{base}（已用 {time.time() - t0:.0f}s）")

        th = threading.Thread(target=run, daemon=True)
        th.start()
        try:
            yield
        finally:
            stop.set()

    return _cm()


def run_extraction_here(demo_id: int, job: jobs.Job, *,
                        followups: bool = True) -> dict[str, Any]:
    """Extract one demo to ``.csz`` **inside this process**.

    This is the implementation the child process runs.  Nothing in the web
    server calls it directly: :func:`run_extraction` decides whether the work
    has to leave the process first (see :func:`_isolation_enabled`).

    Args:
        followups: queue avatars / the automatic AI analysis after a successful
            extraction.  The child passes ``False`` because those are
            **in-process** queues: a job submitted from a short-lived child
            would start a worker thread there and be gone before it ran.
            :func:`_run_extraction_in_child` queues them in the server process
            instead, after the child reported success.
    """
    row = db.get_demo(demo_id)
    if row is None:
        raise ValueError(f"demo {demo_id} 不在库里")

    job.checkpoint()
    src = Path(row["path"])
    if not src.is_file():
        db.update_demo(demo_id, status=db.STATUS_ERROR, error_msg="源文件不存在")
        raise FileNotFoundError(f"源文件不存在：{src}")

    db.update_demo(demo_id, status=db.STATUS_EXTRACTING, error_msg=None)

    codec, extract_demo = _demo_extract()
    cfg = config.Config()
    kwargs = cfg.extract_kwargs()

    job.set_step("读取 demo 头与队伍名…", 0.05)
    info = probe.probe_demo(src)

    job.checkpoint()
    job.set_step(f"解析 demo（{cfg.sampling_label()}）…", 0.1)
    t0 = time.time()
    # side-channel 的 blob 不再经过文件（走辅助程序的 stdout），这里只剩它的
    # tick 列表 —— 一个几十字节的文本，由本进程自己写。以前 blob 落在
    # `%TEMP%` 时，杀软 / 组策略 / 只放行工作区的沙箱不让未知 exe 往那儿写，
    # 报错是 `side-channel failed (exit 1): ... Access is denied`；换成库里的
    # `tmp\` 也只是把问题从一个目录挪到另一个。现在 tick 文件放库里 `tmp\`
    # （和 `.csz` 同盘同权限），库不可写就自动退到系统临时目录。
    scratch = Path(config.DATA_DIR) / "tmp"
    try:
        scratch.mkdir(parents=True, exist_ok=True)
    except OSError:
        scratch = Path(config.DATA_DIR)      # 数据目录本身可写就够
    try:
        with _ticker(job, f"解析 demo（{cfg.sampling_label()}）"):
            data = extract_demo(str(src), workdir=scratch, **kwargs)
    except _FATAL:
        db.update_demo(demo_id, status=db.STATUS_ERROR, error_msg="已中断")
        raise
    except BaseException as exc:
        # The row must not be left reading "提取中" forever.  BaseException
        # because demoparser2 panics on a truncated or corrupt demo and PyO3
        # raises that as PanicException, which is not an Exception.
        db.update_demo(
            demo_id, status=db.STATUS_ERROR,
            error_msg=probe._describe(exc, "解析失败"),
        )
        raise
    job.checkpoint()
    parse_s = time.time() - t0

    job.set_step(f"解析完成（{parse_s:.0f}s），写出 .csz…", 0.7)
    md5 = row.get("content_md5") or file_md5(src)
    csz = csz_path_for(src, md5)
    # 重新解析 = 换了一份 csz，槽位可能整体挪了位（比如 11 人去掉一个从没上场的
    # 人之后，后面所有人往前移一格）。旧的 `<csz>.obs` 是按旧文件算的，而 `ensure()`
    # 的命中条件只看地图 / 步长 / 帧数 —— 不先删掉就会静默复用到错球员的几何上。
    if csz.is_file():
        from . import obstruction as _obstruction

        _obstruction.discard(csz)
    codec.save(data, csz)

    # 逐帧遮挡缓存：跟着 csz 一起落盘。放在这里而不是"第一次点 AI 的时候"，
    # 是因为它只依赖 csz 里的几何 + 地图 mesh，和模型、采样窗口都无关 —— 算一次
    # 就够，之后推理 / 造数都只是读数组（推理从 3~4 s 降到 0.1 s，且不再建 BVH）。
    job.set_step("缓存逐帧遮挡…", 0.72)
    try:
        from . import obstruction as _obstruction

        def _obstruction_progress(frac, msg, _job=job):
            _job.checkpoint()
            _job.set_step(msg, 0.72 + 0.11 * float(frac))

        cache_info = _obstruction.build_demo(
            csz,
            data,
            progress=_obstruction_progress,
        )
        if cache_info.get("failed"):
            # 单个回合失败不算提取失败：那一回合下次用到时会重算。
            print(
                f"[obstruction] demo {demo_id} 有 {len(cache_info['failed'])} "
                f"个回合的遮挡缓存没建成"
            )
    except Exception as exc:  # noqa: BLE001 - 缓存失败绝不能让提取失败
        print(f"[obstruction] demo {demo_id} 遮挡缓存失败：{type(exc).__name__}: {exc}")

    # 图权 s(v)：导入时默认就算（`auto_map_control`，默认开）。同样只依赖 csz +
    # 地图体素，和模型 / 采样窗口无关；每个回合一份独立缓存，失败只记日志。
    if cfg.get("auto_map_control", True):
        job.set_step("缓存图权…", 0.83)
        try:
            from . import map_control as _map_control

            def _map_control_progress(frac, msg, _job=job):
                _job.checkpoint()
                _job.set_step(msg, 0.83 + 0.04 * float(frac))

            control_info = _map_control.build_demo(
                csz,
                data,
                progress=_map_control_progress,
            )
            if control_info.get("failed"):
                print(
                    f"[map-control] demo {demo_id} 有 {len(control_info['failed'])} "
                    f"个回合的图权缓存没建成"
                )
        except Exception as exc:  # noqa: BLE001 - 图权是可视化派生数据，不能挡住导入
            print(f"[map-control] demo {demo_id} 图权缓存失败：{type(exc).__name__}: {exc}")

    job.checkpoint()
    job.set_step("统计比分与选手数据…", 0.88)
    md = metadata.build_metadata(
        data,
        filename=src.name,
        watched_players=cfg.get("watched_players") or [],
        clans=probe.clan_by_steamid(info),
    )
    if info.get("server_name"):
        md["server_name"] = info["server_name"]
    job.checkpoint()

    thumb = None
    if cfg.get("make_thumbnails", True):
        job.set_step("生成雷达缩略图…", 0.93)
        try:
            out = thumb_path_for(demo_id)
            if radar.render_demo_thumbnail(
                data,
                map_name=md.get("map_name") or "",
                team_names=(md.get("team_a_name") or "Team A", md.get("team_b_name") or "Team B"),
                score=(md.get("team_a_score"), md.get("team_b_score")),
                out_path=out,
            ):
                _drop_other_encoding(out)
                thumb = str(out)
        except Exception as exc:  # noqa: BLE001 - a thumbnail must never fail ingest
            print(f"[thumb] demo {demo_id} 缩略图失败：{type(exc).__name__}: {exc}")

    # The user may have corrected the source by hand; only fill it in when the
    # row has nothing yet.
    updates: dict[str, Any] = {
        **md,
        "csz_path": str(csz),
        "content_md5": md5,
        "status": db.STATUS_READY,
        "parsed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "error_msg": None,
    }
    if thumb:
        updates["thumb_path"] = thumb
        updates["thumb_key"] = md5
    if not row.get("source") or row.get("source") == "本地":
        updates["source"] = config.infer_source(
            info.get("server_name") or "", src.name
        )
    db.update_demo(demo_id, **updates)

    if followups:
        _after_extraction(demo_id, job, cfg)
    # 上传暂存的 .dem 用完就删：默认只把派生物留在库里，用户的 demo 不归库管。
    discard_staging(row, cfg)

    job.set_step("完成", 1.0)
    return {
        "demo_id": demo_id,
        "csz": str(csz),
        "map": md.get("map_name"),
        "rounds": md.get("total_rounds"),
        "score": [md.get("team_a_score"), md.get("team_b_score")],
        "parse_seconds": round(parse_s, 1),
        "csz_mb": round(csz.stat().st_size / 1e6, 1) if csz.is_file() else None,
    }


def _after_extraction(demo_id: int, job: jobs.Job,
                      cfg: Optional[config.Config] = None) -> None:
    """Queue the work that follows a successful extraction.

    Deliberately split from :func:`run_extraction_here`: when the extraction
    ran in a child process, **this** process owns the job queues, so the
    follow-ups have to be submitted here.  A queue started in the child would
    die with it.
    """
    cfg = cfg or config.Config()
    # Steam avatars for the roster that just became known.  Deliberately not
    # part of this job: it is network-bound, and one job that both parses and
    # fetches would hold the extraction queue for the duration of ten HTTP
    # round trips.  queue_sync coalesces, so a scan that finishes 60 demos
    # still results in about two avatar jobs, not 60.
    try:
        avatars.queue_sync()
    except Exception as exc:  # noqa: BLE001 - a face must never fail an extract
        print(f"[avatars] 排队失败：{type(exc).__name__}: {exc}")

    # AI 预测：设置里的「入库后自动运行 AI」（`auto_ai`，默认开）就是这一行。
    # 排队而不是在这里算：一整场要几分钟，而提取队列还要收下一个 demo；推理在
    # 另一个队列里跑（见 app/ai/queue.py）。
    _queue_auto_ai(demo_id, job, cfg)


# ── extraction process boundary ─────────────────────────────────────────────
#
# Why the parse is not a thread
# -----------------------------
# The web server and the job queue share one Python process, so a CPU-bound job
# on a worker thread competes for the GIL with every HTTP handler.  That is
# normally fine -- Python switches threads every switch interval -- but
# demoparser2 is a Rust extension whose `parse_ticks` calls do not release the
# GIL.  Measured on a 207 MB / 16-round demo: one `_bomb_carrier` pass over
# every tick blocked all other threads for **4.3 s** straight, and the main
# 26-column parse blocked for another 1.5 s.  While that happens `/library` can
# still be painted (it is already in the browser) but every request behind a
# click -- 设置 reads `/api/library/config` before it opens, 玩家 is a full
# navigation -- waits for the parse to end.  Users report exactly that as the
# UI "lagging" during an upload/analysis job.
#
# So the extraction runs here, in a short-lived child interpreter, and reports
# progress over stdout.  The HTTP process only does the cheap bookkeeping.

#: Environment switch for embedding / debugging: set to anything non-empty to
#: run the parse on the queue thread again (the old, UI-freezing behaviour).
IN_PROCESS_ENV = "CSNET_EXTRACT_IN_PROCESS"

_ACTIVE_CHILDREN: set[subprocess.Popen] = set()


def _terminate_child_process(proc: subprocess.Popen) -> None:
    """Stop an extraction child **and the helper process it spawned**.

    ``proc.terminate()`` only reaches the Python interpreter; demo_extract may
    be waiting on a demoinfocs side-channel Go process.  On POSIX the child is
    started in its own session so ``killpg`` reaches the whole tree.  Windows
    has no process-group kill in the stdlib, so ``taskkill /T /F`` is the
    supported hammer; the fallback is the plain ``kill()`` when it is absent.
    """
    try:
        if proc.poll() is not None:
            return
    except OSError:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        import signal

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            try:
                proc.terminate()
            except OSError:
                pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "nt":
                proc.kill()
            else:
                import signal

                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def _terminate_children() -> None:
    """Do not leave an extracting child behind when the server exits."""
    for proc in list(_ACTIVE_CHILDREN):
        try:
            if proc.poll() is None:
                proc.terminate()
        except OSError:
            pass


atexit.register(_terminate_children)


def _isolation_enabled() -> bool:
    return not os.environ.get(IN_PROCESS_ENV)


def run_extraction(demo_id: int, job: jobs.Job) -> dict[str, Any]:
    """Extract one demo, in a child process unless explicitly disabled.

    Kept as the single entry point the job queue submits, so tests and
    embedders that replace ``ingest.run_extraction`` keep working.
    """
    if _isolation_enabled():
        return _run_extraction_in_child(demo_id, job)
    # The escape hatch runs the parse on this worker thread; it can only see a
    # cancel/pause at the phase boundaries.  Keep the library row recoverable
    # there too -- the child path has its own restore in _run_extraction_in_child.
    before = db.get_demo(demo_id) or {}
    try:
        return run_extraction_here(demo_id, job)
    except jobs.JobControl:
        _restore_extraction_status(demo_id, before)
        raise


def _child_argv(demo_id: int) -> list[str]:
    """How to start this very installation as an extraction worker.

    A frozen (PyInstaller) build has no ``-m``; it re-enters the same exe with
    ``--extract-worker``, which :func:`app.desktop.main` handles before it
    touches the single-instance mutex or the server.  Split out as a function
    so a test can substitute a fake child script.
    """
    args = ["--demo-id", str(int(demo_id)), "--data-dir", str(config.DATA_DIR)]
    if paths.is_frozen():
        return [sys.executable, "--extract-worker", *args]
    return [sys.executable, "-m", "app.extract_child", *args]


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    # The worker reports Chinese step text; force UTF-8 on both ends instead of
    # depending on the console code page (cp936 would mangle every line).
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["CSNET_DATA_DIR"] = str(config.DATA_DIR)
    # The server process may be preloading torch; the worker does not need it and
    # paying that import inside a 30-second job is pure waste.
    env["CSNET_NO_PRELOAD"] = "1"
    root = str(config.ROOT)
    existing = env.get("PYTHONPATH") or ""
    env["PYTHONPATH"] = root + (os.pathsep + existing if existing else "")
    return env


def _run_extraction_in_child(demo_id: int, job: jobs.Job) -> dict[str, Any]:
    """Run :func:`run_extraction_here` in a child process and mirror progress."""
    from .extract_child import REPORT_PREFIX

    # Snapshot *before* the child starts.  A cancel/pause must put the library
    # row back exactly as it was instead of leaving it "提取中" forever, or
    # turning a perfectly usable .csz into an error just because this run was
    # stopped.
    before = db.get_demo(demo_id) or {}
    argv = _child_argv(demo_id)
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    tail: list[str] = []
    popen_kwargs: dict[str, Any] = dict(
        cwd=str(config.ROOT),
        env=_child_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        # killpg in _terminate_child_process needs a process group of our own.
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except OSError as exc:
        # The interpreter/exe itself could not be started.  The row must not be
        # left reading 提取中 until the next restart.
        message = f"启动提取进程失败：{exc}"
        _mark_extraction_failed(demo_id, message)
        raise RuntimeError(message) from exc
    _ACTIVE_CHILDREN.add(proc)
    job.attach_cancel_hook(lambda _job: _terminate_child_process(proc))
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            # A running child emits a progress line at least once a second (the
            # ticker in run_extraction_here), so this is also the point where a
            # pause/cancel request gets noticed even during the long Rust parse.
            job.checkpoint()
            if line.startswith(REPORT_PREFIX):
                try:
                    msg = json.loads(line[len(REPORT_PREFIX):])
                except ValueError:
                    continue
                kind = msg.get("type")
                if kind == "progress":
                    job.set_step(str(msg.get("step") or job.step),
                                 msg.get("progress"))
                elif kind == "result":
                    result = msg.get("result")
                elif kind == "error":
                    error = str(msg.get("error") or "提取失败")
                    job.error_kind = msg.get("error_kind")
                continue
            # Anything else is a log line from the parser / thumbnail code.  Keep
            # it visible (that is how a bad demo is diagnosed) but bounded.
            print(f"[extract {demo_id}] {line}", flush=True)
            tail.append(line)
            if len(tail) > 40:
                del tail[0]
    except jobs.JobPaused:
        # Pausing a child-process job means stopping the child: the parser has
        # no mid-call checkpoint.  resume re-runs the extraction from scratch.
        _terminate_child_process(proc)
        _restore_extraction_status(demo_id, before)
        raise
    except jobs.JobCancelled:
        _terminate_child_process(proc)
        _restore_extraction_status(demo_id, before)
        raise
    finally:
        _ACTIVE_CHILDREN.discard(proc)
        job.clear_cancel_hook()
        if proc.stdout is not None:
            proc.stdout.close()
        code = proc.wait()

    if job.is_cancel_requested():
        _restore_extraction_status(demo_id, before)
        raise jobs.JobCancelled()
    if job.is_pause_requested():
        _restore_extraction_status(demo_id, before)
        raise jobs.JobPaused()

    if code != 0 or result is None:
        message = error or (tail[-1] if tail else f"提取进程退出（code {code}）")
        _mark_extraction_failed(demo_id, message)
        raise RuntimeError(message)

    _after_extraction(demo_id, job)
    return result


def _restore_extraction_status(demo_id: int, before: dict[str, Any]) -> None:
    """Undo the "提取中" marker after a cancelled/paused child.

    Only the row the run itself changed is touched.  If the child finished
    before the stop request was noticed it has already written ``ready``; we
    must not turn that back into ``discovered``.
    """
    try:
        row = db.get_demo(demo_id)
        if row is None or row.get("status") != db.STATUS_EXTRACTING:
            return
        status = before.get("status") or db.STATUS_DISCOVERED
        if status not in (db.STATUS_DISCOVERED, db.STATUS_READY, db.STATUS_ERROR):
            status = db.STATUS_DISCOVERED
        db.update_demo(demo_id, status=status, error_msg=before.get("error_msg"))
    except Exception as exc:  # noqa: BLE001 - the job is already stopping
        print(f"[extract] 恢复取消任务的状态出错：{type(exc).__name__}: {exc}")


def _mark_extraction_failed(demo_id: int, message: str) -> None:
    """A child that died without touching the row must not leave 提取中 forever.

    Normally the child's own ``run_extraction_here`` writes the error first; this
    is the crash-before-that case (import error, killed process, no output).
    """
    try:
        row = db.get_demo(demo_id)
        if row is not None and row.get("status") != db.STATUS_ERROR:
            db.update_demo(demo_id, status=db.STATUS_ERROR,
                           error_msg=message[:400])
    except Exception as exc:  # noqa: BLE001 - the job error already says what happened
        print(f"[extract] 标记失败状态出错：{type(exc).__name__}: {exc}")


def _json_list(raw: Optional[str]) -> list:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except ValueError:
        return []


def resync_watched() -> dict[str, int]:
    """Re-derive ``watched_json`` for every row from its stored scoreboard.

    ``watched_json`` is derived data: the scoreboard crossed with the config's
    watched list.  The library cards, the ``watched=1`` filter and the
    thumbnail all read that stored copy rather than re-matching on every
    request, so editing the list leaves every existing row stale -- unfollowing
    a player kept the old matches highlighted until each one was refreshed by
    hand, which is exactly backwards: the user just said they are not
    interested any more.

    No ``.csz`` is needed.  The scoreboard is already in the database, so this
    is JSON work over rows (milliseconds for a library of any plausible size),
    not a re-parse, and it can run inside the request that changed the list.

    Rows whose value would not change are left alone, so this does not churn
    timestamps on a library-wide scale.
    """
    wanted = config.Config().get("watched_players") or []
    rows = db.scoreboard_rows()
    updates: list[tuple[str, int]] = []
    for row in rows:
        try:
            scoreboard = json.loads(row["scoreboard_json"] or "[]")
        except ValueError:
            continue
        if not isinstance(scoreboard, list):
            continue
        fresh = metadata.match_watched(scoreboard, wanted)
        encoded = json.dumps(fresh, ensure_ascii=False)
        if encoded != (row["watched_json"] or "[]"):
            updates.append((encoded, row["id"]))
    db.set_watched(updates)
    return {"checked": len(rows), "changed": len(updates)}


def refresh_metadata(demo_id: int, job: Optional[jobs.Job] = None) -> dict[str, Any]:
    """Re-derive scoreboard/roster/thumbnail from an existing ``.csz``.

    Used after the user edits the watched-player list, and after a manual
    re-parse.  Does not re-read the original demo.
    """
    row = db.get_demo(demo_id)
    if row is None:
        raise ValueError(f"demo {demo_id} 不在库里")
    csz = row.get("csz_path")
    if not csz or not Path(csz).is_file():
        raise FileNotFoundError("这个 Demo 还没有 .csz，请先提取")

    if job:
        job.checkpoint()
        job.set_step("读取 .csz…", 0.2)
    codec, _ = _demo_extract()
    data = codec.load(csz)
    if job:
        job.checkpoint()

    cfg = config.Config()
    info = probe.probe_demo(row["path"]) if Path(row["path"]).is_file() else {}

    if job:
        job.checkpoint()
        job.set_step("重算比分与选手数据…", 0.6)
    md = metadata.build_metadata(
        data,
        filename=row["filename"],
        watched_players=cfg.get("watched_players") or [],
        clans=probe.clan_by_steamid(info),
    )
    # Team names the user edited by hand win over a re-derivation.
    if row.get("team_a_name") and row["team_a_name"] not in ("", "Team A"):
        md["team_a_name"] = row["team_a_name"]
    if row.get("team_b_name") and row["team_b_name"] not in ("", "Team B"):
        md["team_b_name"] = row["team_b_name"]

    updates = {**md, "status": db.STATUS_READY, "error_msg": None}

    if cfg.get("make_thumbnails", True):
        if job:
            job.checkpoint()
            job.set_step("重建缩略图…", 0.85)
        try:
            out = thumb_path_for(demo_id)
            if radar.render_demo_thumbnail(
                data,
                map_name=md.get("map_name") or "",
                team_names=(md["team_a_name"], md["team_b_name"]),
                score=(md.get("team_a_score"), md.get("team_b_score")),
                out_path=out,
            ):
                _drop_other_encoding(out)
                updates["thumb_path"] = str(out)
                updates["thumb_key"] = row.get("content_md5")
        except Exception as exc:  # noqa: BLE001
            print(f"[thumb] demo {demo_id} 重建失败：{type(exc).__name__}: {exc}")

    if job:
        job.checkpoint()
    db.update_demo(demo_id, **updates)
    if job:
        job.set_step("完成", 1.0)
    return {"demo_id": demo_id, "watched": len(_json_list(md.get("watched_json")))}


# ── queue helpers ────────────────────────────────────────────────────────────


def extraction_subject(demo_id: int, stage: str = "extract") -> tuple:
    """The queue key that means "this demo, this kind of work".

    Keyed on the demo's *path* rather than its row id: the id is only unique
    inside one library, while the job queue is process-wide and outlives a
    library swap (the test suite points ``DATA_DIR`` at a fresh directory per
    group, and every one of them numbers its rows from 1 again -- an id-keyed
    subject made a brand-new demo inherit the refusal meant for an unrelated
    queued job).
    """
    row = db.get_demo(int(demo_id))
    return ("demo", str(row["path"]) if row else str(demo_id), stage)


def queue_extraction(demo_ids: Iterable[int], *, label: Optional[str] = None,
                     force: bool = False,
                     skipped: Optional[list[int]] = None) -> list[str]:
    """Submit extraction jobs for the given demo ids. Returns the job ids.

    A demo that already has a valid ``.csz`` is refreshed from it rather than
    re-parsed, so "提取" on a ready row is cheap and idempotent.

    ``force=True`` skips that shortcut and re-parses the ``.dem`` regardless.
    Without it there is **no way to re-extract a ready row**, which is what you
    need after changing the sampling settings: the shortcut would happily
    refresh metadata from the old, coarsely-sampled ``.csz`` and report success
    while the sampling setting had no effect at all.

    A demo whose extraction is **already queued or running** is skipped -- its id
    lands in ``skipped`` instead of getting a second job.  This is not a nicety:
    four different callers can ask for the same demo in the same few seconds
    (the watcher's poll, the manual 扫描's orphan sweep, the 提取 button, and
    打开回放's "queue the missing ``.csz``"), and each job is a full parse of a
    file that takes 30-90 s.  A refresh of a ready row is a *different* subject,
    so it is still allowed alongside an in-flight re-parse.
    """
    job_ids: list[str] = []
    for demo_id in demo_ids:
        demo = int(demo_id)
        row = db.get_demo(demo)
        if row is None:
            continue
        has_csz = bool(row.get("csz_path")) and Path(row["csz_path"]).is_file()
        name = row.get("display_name") or row["filename"]
        # A refresh only re-reads the .csz; it does not parse the demo, so it is
        # allowed to sit next to an extraction instead of being folded into it.
        stage = "refresh" if (has_csz and not force) else "extract"
        job = jobs.manager.submit_unique(
            stage,
            f"{'刷新' if stage == 'refresh' else ('重新解析' if has_csz else '提取')} {name}",
            (lambda j, i=demo: refresh_metadata(i, j)) if stage == "refresh"
            else (lambda j, i=demo: run_extraction(i, j)),
            subject=extraction_subject(demo, stage),
        )
        if job is None:
            if skipped is not None:
                skipped.append(demo)
            continue
        job_ids.append(job.id)
    return job_ids


def delete_demo_file_if_unreferenced(row: dict[str, Any],
                                     db_path: Optional[Path] = None) -> bool:
    """删掉库里的 demo 副本；库外的文件永远不动。

    只在 ``<库>/demos`` 这种库内路径上动作。扫描目录里的 demo 是用户自己的，
    删一条库记录不等于要删文件。
    """
    path = row.get("path")
    if not path:
        return False
    src = Path(path)
    try:
        src.resolve().relative_to(Path(config.DATA_DIR).resolve())
    except (ValueError, OSError):
        return False
    stored = db.store_path(path)
    with db.connect(db_path) as conn:
        others = conn.execute(
            "SELECT COUNT(*) AS n FROM demo_files WHERE path = ?", (stored,)
        ).fetchone()["n"]
    if others:
        return False
    try:
        src.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def delete_csz_if_unreferenced(csz_path: Optional[str],
                               db_path: Optional[Path] = None) -> bool:
    """Unlink a ``.csz`` only when no other library row still points at it."""
    if not csz_path:
        return False
    stored = db.store_path(csz_path)
    with db.connect(db_path) as conn:
        others = conn.execute(
            "SELECT COUNT(*) AS n FROM demo_files WHERE csz_path = ?", (stored,)
        ).fetchone()["n"]
    if others:
        return False
    from . import obstruction as _obstruction
    from .ai import cache as _ai_cache

    # AI 缓存目录名带 `.csz` 的 size+mtime，所以要在 unlink **之前**算出来。
    # 不清的话每删一场就在 app/data/ai/ 里留一个再也访问不到的目录。
    try:
        _ai_cache.discard(csz_path)
    except Exception as exc:  # noqa: BLE001 - 清缓存失败不该挡住删除
        print(f"[ai] 缓存目录清理失败（不影响删除）：{type(exc).__name__}: {exc}")
    try:
        Path(csz_path).unlink(missing_ok=True)
    except OSError:
        return False
    _obstruction.discard(csz_path)
    return True
