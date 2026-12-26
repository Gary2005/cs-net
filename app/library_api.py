"""网页里的库选择：``/choose`` 页面背后的接口。

启动时服务不认识任何库，所有页面都会被引导到 ``/choose``：那里列出最近打开
过的库，也可以「新建库」或「打开文件夹」（自带一个服务端的文件夹浏览器，
因为浏览器拿不到本地路径）。选完之后 ``config.use_library()`` 把路径常量重绑
到这个库，页面跳到 ``/library``，整个应用就进入正常状态。
"""

from __future__ import annotations

import os
import string
from pathlib import Path
from typing import Any, Callable, Optional

from flask import Blueprint, current_app, jsonify, make_response, render_template, request

from . import config, db, jobs, library, preload, watcher

bp = Blueprint("libraries", __name__)


@bp.get("/choose")
def choose_page():
    """选择库的页面。还没有库时所有页面都会重定向到这里。"""
    resp = make_response(render_template("choose.html"))
    resp.headers["Cache-Control"] = "no-cache"
    return resp


def _bad(message: str, code: int = 400):
    return jsonify({"ok": False, "error": message}), code


def _current() -> Optional[dict[str, Any]]:
    if not config.library_ready():
        return None
    try:
        marker = library.read_marker(config.DATA_DIR) or {}
    except library.LibraryError:
        marker = {}
    return {
        "name": str(marker.get("name") or Path(config.DATA_DIR).name),
        "root": str(config.DATA_DIR),
    }


@bp.get("/api/libraries")
def api_libraries():
    return jsonify({
        "ok": True,
        "ready": config.library_ready(),
        "current": _current(),
        "recent": library.recent(),
    })


def _drives() -> list[dict[str, str]]:
    if os.name != "nt":
        return []
    out = []
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        try:
            if root.exists():
                out.append({"name": f"{letter}:\\", "path": f"{letter}:\\"})
        except OSError:
            continue
    return out


@bp.get("/api/libraries/browse")
def api_browse():
    """列出一个文件夹下的子目录；不给路径时列盘符。"""
    raw = (request.args.get("path") or "").strip()
    if not raw:
        return jsonify({"ok": True, "path": "", "parent": None, "entries": _drives()})
    path = Path(raw).expanduser()
    if not path.is_dir():
        return _bad(f"文件夹不存在：{path}", 404)
    try:
        entries = sorted(
            (p for p in path.iterdir() if p.is_dir()),
            key=lambda p: p.name.lower(),
        )
    except OSError as exc:
        return _bad(f"读不了这个文件夹：{exc}")
    parent = path.parent
    return jsonify({
        "ok": True,
        "path": str(path),
        "parent": None if parent == path else str(parent),
        "entries": [{"name": p.name, "path": str(p)} for p in entries],
    })


def _activate(opener: Callable[[str], dict[str, Any]], raw_path: Any):
    if not raw_path or not str(raw_path).strip():
        return _bad("先选一个文件夹")

    # 换库要动全局路径常量，正在跑的任务会继续往旧库写。等它们结束再换。
    from . import api as _api

    if any(manager.has_active() for _, manager in _api._job_queues()):
        return _bad("有后台任务在跑，等它结束再切换库", 409)

    try:
        info = opener(str(raw_path).strip())
        # 先把旧库的目录监听停掉，再放锁、锁新库。
        watcher.watcher.stop()
        library.release()
        library.claim(info["root"])
    except library.LibraryError as exc:
        return _bad(str(exc))

    config.use_library(info["root"])
    library.remember(info["root"])
    db.init_db()
    db.reset_stale_extracting()
    # 新库的「提取并发数」从新库的 config.json 来，而不是继续沿用旧库的值。
    jobs.manager.set_workers(config.Config().extract_workers())
    # 库刚打开，用户接下来几秒都在看库页面：趁这会儿把 AI 运行时装进进程。
    # 排在后台线程里，等两秒再开始，不耽误首屏（见 `app/preload.py`）。
    preload.start()
    if current_app.config.get("START_BACKGROUND"):
        jobs.manager.start()
        if config.Config().get("watch_enabled", True):
            watcher.watcher.start()
    return jsonify({
        "ok": True,
        "library": {"name": info["name"], "root": str(info["root"])},
    })


@bp.post("/api/libraries/pick")
def api_pick():
    """弹系统自带的文件夹对话框（在跑服务的这台机器上）。

    返回 ``{ok, path}``；用户取消时 ``path`` 是 null。弹不出来（无桌面环境）
    时返回 501 + ``unavailable``，页面退回内置浏览方式。
    """
    body = request.get_json(silent=True) or {}
    path, unavailable = _pick_native(body.get("initial"))
    if unavailable:
        return jsonify({"ok": False, "unavailable": True,
                        "error": "这台机器上没有可用的文件夹对话框"}), 501
    return jsonify({"ok": True, "path": path})


def _pick_native(initial: Any) -> tuple[Optional[str], bool]:
    """起一个短命子进程弹系统对话框。返回 ``(路径, 是否不可用)``。"""
    import subprocess
    import sys

    exe = sys.executable
    if getattr(sys, "frozen", False):
        cmd = [exe, "--pick-folder"]
    else:
        cmd = [exe, "-m", "app.picker"]
    if initial:
        cmd += ["--initial", str(initial)]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=600, env=env)
    except (OSError, subprocess.SubprocessError):
        return None, True
    if proc.returncode != 0:
        return None, True
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    return (lines[-1] if lines else None), False


@bp.post("/api/libraries/open")
def api_open():
    body = request.get_json(silent=True) or {}
    return _activate(library.open_library, body.get("path"))


@bp.post("/api/libraries/create")
def api_create():
    body = request.get_json(silent=True) or {}
    return _activate(library.create, body.get("path"))
