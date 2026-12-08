"""让本进程按系统缩放正确渲染（Windows DPI 感知）。

不声明 DPI 感知时，Windows 会把窗口当成 96 DPI 画好再整体位图放大 ——
在 125% / 150% 缩放下，tkinter 的对话框和系统文件夹选择框都会发虚。
这里在创建任何窗口之前调用一次，优先级从新到旧，失败就退到下一档。

非 Windows 直接跳过。
"""

from __future__ import annotations

import os


def enable() -> bool:
    """声明 DPI 感知。返回 True 表示至少有一档设置成功（或本来就已经感知）。"""
    if os.name != "nt":
        return False

    import ctypes

    # Windows 10 1703+：per-monitor v2，缩放切换时窗口会自己重画。
    try:
        user32 = ctypes.windll.user32
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except (AttributeError, OSError, ValueError):
        pass

    # Windows 8.1+：per-monitor。
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except (AttributeError, OSError, ValueError):
        pass

    # Vista+：system dpi aware，至少不会位图拉伸。
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return True
    except (AttributeError, OSError, ValueError):
        pass

    return False


def scale_tk(root) -> None:
    """让 tkinter 的控件尺寸跟真实 DPI 走（否则声明感知后会显得很小）。"""
    try:
        root.tk.call("tk", "scaling", root.winfo_fpixels("1i") / 72.0)
    except Exception:  # noqa: BLE001 - 拿不到 DPI 就保持默认
        pass
