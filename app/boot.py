"""``python -m app``：起服务。库默认在网页里选（第一屏就是选择页）。

``--library <文件夹>`` 可以跳过那一步，适合快捷方式和自动化：
文件夹是空的就在里面新建库，已经有 ``library.json`` 就打开它。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from . import library


def _say(text: str = "") -> None:
    print(text, flush=True)


def _pick(explicit: str) -> Optional[Path]:
    path = Path(explicit).expanduser()
    try:
        # 显式给了路径：空文件夹就当作"在这里新建库"（和网页里的「新建库」一致），
        # 已经是一个库就打开。路径不存在是打错了，直接报错。
        if path.is_dir() and not library.is_library(path):
            return library.create(path)["root"]
        return library.open_library(path)["root"]
    except library.LibraryError as exc:
        print(f"[cs-net] {exc}", file=sys.stderr, flush=True)
        return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="cs-net",
        description="cs-net · Demo 库 + 3D 回放（启动后在网页里选择库）",
    )
    ap.add_argument("--library", default=None,
                    help="直接打开这个库文件夹，跳过网页里的选择页")
    ap.add_argument("--list", action="store_true",
                    help="打印最近打开的库，然后退出")
    args, rest = ap.parse_known_args(argv)

    if args.list:
        items = library.recent()
        if not items:
            _say("还没有打开过库。")
        for item in items:
            state = "" if item.get("exists") else "  [文件夹不在了]"
            _say(f"{item['name']}\t{item['path']}{state}")
        return 0

    if args.library:
        root = _pick(args.library)
        if root is None:
            return 2
        from . import config

        try:
            library.claim(root)
        except library.LibraryError as exc:
            print(f"[cs-net] {exc}", file=sys.stderr, flush=True)
            return 2
        config.use_library(root)
        library.remember(root)
    elif not os.environ.get("CSNET_DATA_DIR"):
        pass          # 没有指定库：起服务，网页里选

    from . import server

    return server.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
