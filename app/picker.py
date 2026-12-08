"""系统自带的文件夹选择框：给网页的「新建库 / 打开文件夹」用。

浏览器不给网页绝对路径（``<input type=file>`` 的 value 是 ``C:\\fakepath\\…``，
``showDirectoryPicker()`` 只给文件夹名字），而服务端要用真实路径去打开库。
这个应用跑在本机，所以由**服务端进程**弹一个系统对话框，把选中的路径回给页面。

单独一个模块是为了让它能被当成一次性子进程跑（``python -m app.picker``）：
Tk 在请求线程里弹窗不总是可靠，起一个短命进程最干净，也不会把主进程拖住。
"""

from __future__ import annotations

import sys


def pick(initial: str | None = None) -> str | None:
    """弹系统文件夹对话框，返回选中的绝对路径；取消时返回 None。"""
    from . import dpi

    dpi.enable()                 # 先声明 DPI 感知，否则系统对话框会被位图拉伸

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    dpi.scale_tk(root)
    try:
        root.attributes("-topmost", True)
    except Exception:  # noqa: BLE001 - 有些窗口管理器不支持置顶
        pass
    try:
        chosen = filedialog.askdirectory(
            parent=root,
            title="选择 Demo 库文件夹",
            initialdir=initial or None,
            mustexist=True,
        )
    finally:
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass
    return chosen or None


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="cs-net-picker")
    ap.add_argument("--initial", default=None)
    args = ap.parse_args()
    try:
        path = pick(args.initial)
    except Exception as exc:  # noqa: BLE001 - 没有图形界面：告诉调用方不可用
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    if path:
        print(path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
