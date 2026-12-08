"""Demo 库 = 用户自己选的一个文件夹。

和 VS Code 打开项目是同一个思路：**数据在库里，程序在程序目录里**。程序目录
（``models\\``、``maps\\``、``_internal\\``）可以整个删掉换新版，库文件夹原样
留着就能继续用；库也可以整体拷到别的盘、拷给别人。

一个库文件夹的布局（路径一律相对库根，库里不存绝对路径）::

    library.json    标记 + 名字 + format 版本
    config.json     设置
    library.db      SQLite 库
    csz\\  thumbs\\  avatars\\  stats\\  ai\\  demos\\  imports\\  tmp\\  logs\\

``library.json`` 是唯一的判定依据：没有它就当"这不是一个库"，免得用户选错
文件夹往里面写东西。``format`` 比程序支持的版本新时拒绝打开，不做降级。

这个模块**只用标准库**：启动时要在起服务之前跑起来，不能把 Flask 或推理栈
拖进来。选择框在 :mod:`app.library_ui`（那边才 import tkinter）。

最近打开的库记在用户级状态里（``%LOCALAPPDATA%\\cs-net\\app.json``），
**不在**程序目录也不在库里：删程序不影响它，删它也只是丢"最近列表"。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

#: 标记文件名。有它才算一个库。
MARKER = "library.json"

#: 库格式版本。布局变到不兼容时才 +1；比它新的库直接拒绝打开。
FORMAT = 1

#: 库根下要有的目录，缺了就建（新建库时一次性建好）。
DIRS = (
    "csz",
    "thumbs",
    "avatars",
    "stats",
    "ai",
    "demos",
    "imports",
    "tmp",
    "logs",
)

#: 最近列表最多记几个。
MAX_RECENT = 8

#: 环境变量：测试用它把最近列表指到临时目录，别写进真实用户目录。
APP_HOME_ENV = "CSNET_APP_HOME"


class LibraryError(Exception):
    """选中的文件夹不是一个可用的库（或建不了库）。消息直接给用户看。"""


# ── 库本身 ───────────────────────────────────────────────────────────────────


def normalize(root: str | Path) -> Path:
    """绝对化 + 展开 ``~``；失败时退回原样（网络盘离线也要能显示路径）。"""
    try:
        return Path(root).expanduser().resolve()
    except OSError:
        return Path(root).expanduser()


def marker_path(root: str | Path) -> Path:
    return Path(root) / MARKER


def read_marker(root: str | Path) -> Optional[dict[str, Any]]:
    """读标记文件；不存在返回 None，内容坏了抛 :class:`LibraryError`。"""
    path = marker_path(root)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LibraryError(f"{MARKER} 读不出来：{exc}") from exc
    if not isinstance(data, dict):
        raise LibraryError(f"{MARKER} 的格式不对。")
    return data


def is_library(root: str | Path) -> bool:
    """只看标记文件，不打开、不写。"""
    try:
        return marker_path(root).is_file()
    except OSError:
        return False


def describe(root: str | Path) -> dict[str, Any]:
    """打开前的校验 + 描述。不做任何写入。"""
    root = normalize(root)
    if not root.exists():
        raise LibraryError(f"文件夹不存在：{root}")
    if not root.is_dir():
        raise LibraryError(f"这不是一个文件夹：{root}")

    marker = read_marker(root)
    if marker is None:
        # 没有标记，但有数据库：多半是从别处拷来的半个库，或者选错了文件夹。
        if (root / "library.db").exists():
            raise LibraryError(
                f"{root} 里有 library.db 但没有 {MARKER}，不能当作库打开。"
            )
        raise LibraryError(f"{root} 不是一个 Demo 库（缺少 {MARKER}）。")

    version = marker.get("format")
    if not isinstance(version, int):
        raise LibraryError(f"{MARKER} 里没有 format 版本号。")
    if version > FORMAT:
        raise LibraryError(
            f"这个库是更新版本的 cs-net 建的（format {version}，本程序只支持 {FORMAT}）。"
            "请更新 cs-net 后再打开。"
        )

    return {
        "root": root,
        "name": str(marker.get("name") or root.name),
        "format": version,
        "created": marker.get("created"),
    }


def ensure_dirs(root: str | Path) -> None:
    """把库目录补齐。新建的库里这些都是空目录。"""
    root = Path(root)
    for name in DIRS:
        try:
            (root / name).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise LibraryError(f"建不了库目录 {root / name}：{exc}") from exc


def create(root: str | Path) -> dict[str, Any]:
    """在一个文件夹里新建库；已经是一个库时直接打开它。

    不做"空文件夹"限制：和 VS Code 一样，用户选哪个文件夹就是哪个，里面
    只多出 ``library.json`` 和几个子目录。
    """
    root = normalize(root)
    if is_library(root):
        return open_library(root)
    if (root / "library.db").exists():
        raise LibraryError(
            f"{root} 里有 library.db 但没有 {MARKER}，不像是一个新文件夹。"
        )
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LibraryError(f"建不了文件夹 {root}：{exc}") from exc
    ensure_dirs(root)

    marker = {
        "format": FORMAT,
        "name": root.name or "Demo 库",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        marker_path(root).write_text(
            json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        raise LibraryError(f"写不了 {root / MARKER}：{exc}") from exc
    return describe(root)


def open_library(root: str | Path) -> dict[str, Any]:
    """校验并补齐目录，返回库的描述。调用方随后用 ``config.use_library()``。"""
    info = describe(root)
    ensure_dirs(info["root"])
    return info


def demo_count(root: str | Path) -> Optional[int]:
    """给选择框显示"多少场"；库还没建表 / 读不了时返回 None。"""
    import sqlite3

    db = Path(root) / "library.db"
    if not db.is_file():
        return 0
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2.0)
        try:
            row = conn.execute("SELECT COUNT(*) FROM demo_files").fetchone()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return None
    return int(row[0]) if row else 0


# ── 单实例锁 ─────────────────────────────────────────────────────────────────


class LibraryLock:
    """库根下的 ``library.lock``：同一个库同时只能有一个进程写。

    用操作系统的字节锁而不是"文件存在即占用"：进程崩掉时锁自动释放，不会
    留下一个假的"正在运行"。锁文件本身很小，留在库里不碍事。
    """

    def __init__(self, root: str | Path) -> None:
        self.path = Path(root) / "library.lock"
        self._fh = None

    def acquire(self) -> bool:
        try:
            fh = open(self.path, "a+")
        except OSError as exc:
            raise LibraryError(f"库文件夹不可写（{self.path}）：{exc}") from exc
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.flush()
        self._fh = fh
        return True

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass


#: 进程内持有的那把锁。退出时由操作系统兜底释放。
_ACTIVE: Optional[LibraryLock] = None


def claim(root: str | Path) -> LibraryLock:
    """取得这个库的写锁；已被别的进程占用时抛 :class:`LibraryError`。"""
    global _ACTIVE
    if _ACTIVE is not None:
        return _ACTIVE
    lock = LibraryLock(root)
    if not lock.acquire():
        raise LibraryError(
            f"这个库已经有一个 cs-net 在用了：{lock.path}。"
            "先关掉那个窗口，或者在启动器里选另一个库。"
        )
    _ACTIVE = lock
    return lock


def release() -> None:
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.release()
        _ACTIVE = None


# ── 最近打开的库（用户级状态） ───────────────────────────────────────────────


def app_home() -> Path:
    """库之外的应用状态（最近打开的库）。测试用 ``CSNET_APP_HOME`` 改。"""
    env = os.environ.get(APP_HOME_ENV)
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "cs-net"
        return Path.home() / "cs-net"
    return Path.home() / ".config" / "cs-net"


def state_path() -> Path:
    return app_home() / "app.json"


def read_state() -> dict[str, Any]:
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "recent": []}
    if not isinstance(data, dict):
        return {"version": 1, "recent": []}
    recent = data.get("recent")
    if not isinstance(recent, list):
        recent = []
    data["recent"] = [item for item in recent if isinstance(item, dict)]
    return data


def _write_state(state: dict[str, Any]) -> None:
    path = state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # 记住最近列表只是方便，写不了就算了（只读的用户目录）。
        pass


def recent() -> list[dict[str, Any]]:
    """最近打开的库，最新的在前。``exists`` 是本次读的时候现算的。"""
    out: list[dict[str, Any]] = []
    for item in read_state().get("recent") or []:
        raw = item.get("path")
        if not raw:
            continue
        root = Path(str(raw))
        out.append({
            "path": str(root),
            "name": str(item.get("name") or root.name),
            "opened_at": item.get("opened_at"),
            "exists": is_library(root),
            "demos": demo_count(root) if is_library(root) else None,
        })
    return out


def remember(root: str | Path) -> None:
    """记进最近列表（同一个路径只留一条，最新的排最前）。"""
    root = normalize(root)
    try:
        name = str((read_marker(root) or {}).get("name") or root.name)
    except LibraryError:
        name = root.name
    state = read_state()
    items = [i for i in state.get("recent") or []
             if normalize(str(i.get("path") or "")) != root]
    items.insert(0, {
        "path": str(root),
        "name": name,
        "opened_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    state["version"] = 1
    state["recent"] = items[:MAX_RECENT]
    _write_state(state)


def forget(root: str | Path) -> None:
    root = normalize(root)
    state = read_state()
    state["recent"] = [i for i in state.get("recent") or []
                       if normalize(str(i.get("path") or "")) != root]
    state["version"] = 1
    _write_state(state)
