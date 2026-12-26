"""
cs-net — the demo library and replay workbench, as one web app.

``create_app`` builds the existing visualizer (unchanged, so its tests and
static assets keep working) and layers the demo library on top:

* ``/``          -> the demo library (see :mod:`app.api`)
* ``/players``   -> the player index, aggregated from every demo in the library
* ``/players/<steamid>`` -> one player's profile
* ``/replay``    -> the 3D replay page, the visualizer's own ``index.html``
* ``/api/library/*`` -> library API
* ``/api/*``     -> the visualizer's API, untouched

Run it::

    python -m app                        # 先选库（或 --library <文件夹>），再起服务
    python -m app.server --port 5000     # 已经用 CSNET_DATA_DIR 指定了库时
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

from flask import Flask, render_template

from . import __version__, api, config, db, jobs, preload, watcher

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def create_app(maps_dir: Optional[Path] = None, *, start_background: bool = True) -> Flask:
    """Assemble the full application."""
    from visualizer.server import create_app as create_visualizer_app

    app = create_visualizer_app(maps_dir=maps_dir, default_page="library")
    app.config["START_BACKGROUND"] = start_background

    # 还没有库时（网页里还没选）不建库、不起监听：只挂选择页，其余请求引导过去。
    if config.library_ready():
        db.init_db()
        # Nothing can be extracting at startup, so any row that says it is was
        # interrupted.  Left alone it reads "提取中" forever and nothing ever
        # finishes it, because the watcher only queues newly discovered files.
        stale = db.reset_stale_extracting()
        if stale:
            print(f"[cs-net] 上次中断了 {len(stale)} 个提取任务，已重新标记为待入库：{stale}")
        # 提取并发数是库自己的设置。即使调用方只要路由（START_BACKGROUND=False），
        # 也先把它读进 manager；这样测试和真实启动看到的都是同一个值，start() 时
        # 就会按这个数量派 worker。
        jobs.manager.set_workers(config.Config().extract_workers())

    from .library_api import bp as libraries_bp

    app.register_blueprint(libraries_bp)

    from flask import jsonify as _jsonify, redirect as _redirect, request as _request

    @app.before_request
    def _need_library():
        if config.library_ready():
            return None
        path = _request.path
        if path == "/choose" or path == "/healthz" or path.startswith(
            ("/static/", "/lib-static/", "/api/libraries")
        ):
            return None
        if path.startswith("/api/"):
            return _jsonify({"ok": False, "need_library": True,
                             "error": "还没有选择 demo 库"}), 409
        return _redirect("/choose")

    app.register_blueprint(api.bp)
    # AI 预测（aim / spatial_prediction）。单独的 blueprint：它要读回放会话，
    # 和库的 `/api/library/*` 是两件不相干的事。import 很轻 —— torch、numba
    # 都在路由函数里才 import，页面启动不受影响。
    from .ai.api import bp as ai_bp

    app.register_blueprint(ai_bp)
    # 图权 s(v) 的按回合读取接口。核心算法在 scripts/training_data，缓存入口在
    # app.map_control；这里只是当前回放会话 → sv 数组的小桥。
    from .map_control_api import bp as map_control_bp

    app.register_blueprint(map_control_bp)

    # 玩家页的两份统计（传统 / AI，每场明细 + 跨场合计）。单独一个 blueprint：
    # 它们要解码 .csz、跑模型、写磁盘缓存，和库的元数据接口是两件事。
    # 同样只在路由函数里 import 重的东西 —— 页面启动不受影响。
    from .stats_api import bp as stats_bp

    app.register_blueprint(stats_bp)

    def _page(template: str, **context):
        """Render one of the library's own pages.

        Rendered HTML gets no Cache-Control from Flask, and a heuristically
        cached page paired with a fresh .js is a confusing bug to chase.  Same
        reasoning as the visualizer's index route.
        """
        resp = app.make_response(render_template(template, **context))
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/library")
    def library_page():
        # 人已经在库页面上了，趁他挑比赛这段时间把 AI 运行时装进进程：
        # 第一次点 AI 页签时就不必再等 torch / CUDA 那几十秒。幂等，刷新多少次
        # 都只导一遍（见 `app/preload.py`）。
        preload.start()
        return _page(
            "library.html",
            sources=config.SOURCE_ORDER,
            source_labels=config.SOURCE_LABELS,
        )

    @app.get("/players")
    def players_page():
        return _page("players.html")

    @app.get("/players/<steamid>")
    def player_page(steamid: str):
        # The page is a shell; everything comes from /api/library/players/...
        # so an unknown SteamID renders the page and shows "not found" rather
        # than a bare 404 the user cannot navigate back from.
        return _page("player.html", steamid=steamid)

    @app.get("/healthz")
    def healthz():
        """存活探针 —— **还没选库的时候不碰数据库**。

        ``ok`` 回答的是"这个进程在正常服务 HTTP 吗"（选择页也是正常服务），
        库的状态单独放在 ``ready`` 里。

        为什么非得分两种情况：打包版第一次启动时数据目录是空的（``<exe>\\data\\``
        或 ``%LOCALAPPDATA%\\cs-net\\``），用户还没在网页里选库，``create_app``
        因此跳过了 :func:`db.init_db`；而无条件查 ``db.stats()`` 就是在那个空文件上
        ``SELECT ... FROM demo_files``，每一次探测都是一个 500
        （``sqlite3.OperationalError: no such table: demo_files``）。启动器
        （``app/desktop.py::_wait_healthy``）等的正是这个 200，等满 40 秒后抛
        "服务起来了但 /healthz 一直没响应"就退出了 —— 表现就是**打包版双击打不开、
        源码跑却没事**（源码的 ``app/data/library.db`` 早就被跑出表来了）。
        """
        if not config.library_ready():
            return {
                "ok": True,
                "ready": False,
                "demos": 0,
                "players": 0,
                "jobs_pending": jobs.manager.pending_count(),
            }
        return {
            "ok": True,
            "ready": True,
            "demos": db.stats()["total"],
            "players": db.list_players(limit=1)["total"],
            "jobs_pending": jobs.manager.pending_count(),
        }

    if start_background and config.library_ready():
        jobs.manager.start()
        if config.Config().get("watch_enabled", True):
            watcher.watcher.start()

    return app


def banner(host: str, port: int, *, maps: Optional[Path], data_dir: Path,
           sampling: str, columns: Optional[int] = None,
           color: Optional[bool] = None, library_name: Optional[str] = None) -> str:
    """启动横幅：logo 字符画 + 信息框。

    对齐、版式（并排还是上下）、要不要打颜色都由 :mod:`visualizer.banner` 决定 ——
    这里只准备内容，不做任何空格算术。``columns`` / ``color`` 是给测试用的：
    正常启动时传 None，让它按真实终端自己判断。
    """
    from visualizer.banner import startup

    return startup(
        [
            ("Demo 库:", f"http://{host}:{port}/library"),
            ("玩家:", f"http://{host}:{port}/players"),
            ("回放页:", f"http://{host}:{port}/replay"),
            None,
            ("库:", library_name or data_dir.name),
            ("库文件夹:", str(data_dir)),
            ("地图:", str(maps) if maps else "(未找到，回退到空地 + 网格)"),
            ("提取器:", f"demo_extract（{sampling}）"),
        ],
        title=f"cs-net v{__version__} · Demo 库 + 3D 回放",
        columns=columns,
        color=color,
    )


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=f"cs-net v{__version__} · Demo 库 + 3D 回放")
    ap.add_argument("--version", action="version", version=f"cs-net {__version__}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--maps-dir", default=None,
                    help="optimized_obj_files 目录；默认自动查找")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-watch", action="store_true",
                    help="不启动目录监听（仍可在界面里手动扫描）")
    args = ap.parse_args(argv)

    # 库是网页里选的，不是启动参数：没有库也照常起服务，第一屏就是选择页。
    if args.no_watch:
        config.Config().update({"watch_enabled": False})

    app = create_app(
        maps_dir=Path(args.maps_dir) if args.maps_dir else None,
        start_background=True,
    )
    from visualizer.server import _resolve_maps_dir

    maps = _resolve_maps_dir(args.maps_dir)
    print()
    print(banner(args.host, args.port, maps=maps, data_dir=config.DATA_DIR,
                 sampling=config.Config().sampling_label(),
                 library_name=_library_name()))
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    return 0


def _library_name() -> Optional[str]:
    from . import library

    if not config.library_ready():
        return "还没有选择（打开页面后选一个库）"
    try:
        return str((library.read_marker(config.DATA_DIR) or {}).get("name") or "")
    except library.LibraryError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
