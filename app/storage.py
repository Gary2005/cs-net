"""
Disk usage of everything the app keeps for itself.

The library (a folder the user picked) holds both the records and the derived
files:

    csz/        one .csz per parsed demo -- by far the biggest thing here
    thumbs/     radar thumbnails, plus a per-map render cache in thumbs/_maps
    avatars/    Steam profile pictures
    ai/         cached AI predictions
    stats/      cached traditional statistics
    imports/    upload staging; cleared as soon as a demo is extracted

The original ``.dem`` files are deliberately *not* in the cache list.  They stay
where the user put them (a watch directory), and the library only points at
them; deleting one is a per-demo decision made in the Demo 库, not a cache
clear.

The exception is ``demos/``: when "复制 demo" is on, ingesting a demo leaves a
copy in the library, and that copy *is* this folder's disk usage.  It is listed
and counted, but it is not clearable either -- the library still needs it to
re-extract, and the per-demo delete in the Demo 库 takes it away.

Clearing a cache is a two-part operation: the files go, and the rows that
pointed at them are updated so the library does not keep claiming data it no
longer has.  Both halves are here so they cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from . import config, db

#: Everything the settings page is allowed to wipe, in display order.
CLEANABLE = ("csz", "thumbs", "avatars", "ai", "stats", "imports")


def ai_cache_dir() -> Path:
    """`<库>/ai/`：逐回合的 AI 预测 + 每场的汇总（见 :mod:`app.ai.cache`）。

    是个函数而不是常量：测试把 ``DATA_DIR`` 指到临时目录时，模块常量早就定死
    在 import 那一刻了。
    """
    return Path(config.DATA_DIR) / "ai"


def _measure(root: Path) -> tuple[int, int]:
    """``(files, bytes)`` under ``root``, ignoring anything unreadable."""
    files = 0
    total = 0
    if not root.is_dir():
        return files, total
    for entry in root.rglob("*"):
        try:
            if not entry.is_file():
                continue
            total += entry.stat().st_size
        except OSError:
            continue
        files += 1
    return files, total


def _unlink_tree(root: Path) -> dict[str, Any]:
    """Delete every file under ``root``, then the directories left behind.

    Returns ``{files, bytes, errors}``.  A file that will not delete is
    reported rather than raised: one locked avatar must not stop the other
    three hundred from going.
    """
    removed = 0
    freed = 0
    errors: list[str] = []
    if not root.is_dir():
        return {"files": 0, "bytes": 0, "errors": errors}

    for entry in sorted(root.rglob("*")):
        try:
            if not entry.is_file():
                continue
            size = entry.stat().st_size
            entry.unlink()
        except OSError as exc:
            errors.append(f"{entry.name}：{exc}")
            continue
        removed += 1
        freed += size

    # Deepest first, so ``thumbs/_maps`` empties before ``thumbs`` is tried.
    dirs = [e for e in root.rglob("*") if e.is_dir()]
    for entry in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        try:
            entry.rmdir()
        except OSError:
            pass
    return {"files": removed, "bytes": freed, "errors": errors}


def _entry(key: str, label: str, path: Path, note: str,
           *, removable: bool = True) -> dict[str, Any]:
    files, total = _measure(path)
    return {
        "key": key,
        "label": label,
        "path": str(path),
        "files": files,
        "bytes": total,
        "removable": removable,
        "note": note,
    }


def overview() -> dict[str, Any]:
    """Sizes of the caches, plus what the library points at."""
    usage = db.demo_usage(config.demos_dir())
    entries = [
        _entry("csz", "提取文件 .csz", config.CSZ_DIR, "清掉后需要重新提取"),
        _entry("thumbs", "雷达缩略图", config.THUMB_DIR, "清掉后会按需重建"),
        _entry("avatars", "Steam 头像", config.AVATAR_DIR, "清掉后会重新从 Steam 取"),
        _entry("ai", "AI 预测缓存", ai_cache_dir(), "清掉后打开 AI 面板会重新计算"),
        _entry("stats", "传统统计缓存", config.trad_stats_dir(),
               "清掉后打开传统统计会重新计算"),
        _entry("imports", "上传暂存", config.imports_dir(),
               "提取完的会自动删，清掉不影响库"),
        _db_entry(),
        # 入库时复制的 .dem 副本：占的是这里的空间，但按场在 Demo 库里删，
        # 不是"清掉一整类缓存"，所以只报大小、不给清理按钮。
        _entry("demos", "库内 demo 副本", config.demos_dir(),
               "入库时复制进来的，逐场在 Demo 库里删", removable=False),
    ]
    return {
        "data_dir": str(config.DATA_DIR),
        "total_bytes": sum(e["bytes"] for e in entries),
        "entries": entries,
        # 库外的原始录像（监听目录 / 用户自己的文件夹）：只报数量和大小，
        # 它们不占这里的空间，删一场也还是要在 Demo 库里做。
        "demos": usage["outside"],
    }


def _db_entry() -> dict[str, Any]:
    """The SQLite file and its WAL sidecars, as one row."""
    files = 0
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(config.LIBRARY_DB) + suffix)
        try:
            if p.is_file():
                total += p.stat().st_size
                files += 1
        except OSError:
            continue
    return {
        "key": "db",
        "label": "库数据库",
        "path": str(config.LIBRARY_DB),
        "files": files,
        "bytes": total,
        "removable": False,
        "note": "库记录本身",
    }


def _clean_csz() -> dict[str, Any]:
    result = _unlink_tree(config.CSZ_DIR)
    result["rows"] = db.forget_csz()
    return result


def _clean_thumbs() -> dict[str, Any]:
    result = _unlink_tree(config.THUMB_DIR)
    result["rows"] = db.forget_thumbs()
    return result


def _clean_avatars() -> dict[str, Any]:
    result = _unlink_tree(config.AVATAR_DIR)
    result["rows"] = db.forget_avatar_files()
    return result


def _clean_imports() -> dict[str, Any]:
    # 暂存区里没有库记录依赖的东西：csz 已经写好了，删掉只是省空间。
    return _unlink_tree(config.imports_dir())


def _clean_ai() -> dict[str, Any]:
    # The cache directory *is* the cache: nothing on the rows points at it, and
    # the next prediction recomputes whatever it needs (see app/ai/cache.py).
    return _unlink_tree(ai_cache_dir())


def _clean_stats() -> dict[str, Any]:
    # 和 AI 缓存同一回事：键是 `.csz` 的 size+mtime，文件没了就当场重算，
    # 库里没有任何一行指向它。
    return _unlink_tree(config.trad_stats_dir())


_CLEANERS = {
    "csz": _clean_csz,
    "thumbs": _clean_thumbs,
    "avatars": _clean_avatars,
    "ai": _clean_ai,
    "stats": _clean_stats,
    "imports": _clean_imports,
}


def clean(targets: Iterable[str]) -> dict[str, Any]:
    """Wipe the named caches.  Raises ``ValueError`` for an unknown target."""
    wanted = [t for t in dict.fromkeys(str(x or "") for x in targets) if t]
    unknown = [t for t in wanted if t not in CLEANABLE]
    if unknown:
        raise ValueError(f"不能清理：{'、'.join(unknown)}")
    if not wanted:
        raise ValueError("没有可清理的目标")

    cleaned = {key: _CLEANERS[key]() for key in wanted}
    return {"cleaned": cleaned, "overview": overview()}
