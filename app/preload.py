"""打开库之后，在后台把 AI 那套运行时装进进程。

为什么要提前装
--------------
`import torch` 会连带映射整套 CUDA 运行库：本机实测 **110 个模块 / 4.0 GB**
（`torch_cuda.dll` 774 MB、`cublasLt` 643 MB、`cudnn` 459 MB…），常驻 471 MB。
热的时候 1.4 s，页不在内存里时要几十秒。而它**只和进程有关**：库里的预测缓存
（`<库>/ai/*.json`）省的是"跑模型"，省不了"把运行时装进来"。

用户感受到的就是：重启软件 → 打开库 → 第一次点 AI 页签，明明缓存都在，
还是要等很久。所以库一打开（人还在库页面挑比赛），就在后台把模块导进来；
等他点进去时它们已经在 `sys.modules` 里了。

和 :mod:`app.ai.prewarm` 的分工
------------------------------
`prewarm` 管的是**一场 demo**（缓存齐没齐、要不要排队、算完没有）；这里管的是
**进程**（运行时装没装进来）。两件事没有共同的状态。

只导模块，不加载权重
--------------------
`models/*.pt` 合计 665 MB，只有真正推理时才需要
（:func:`app.ai.stats.predict_match`）；缓存命中的页签一分钱都用不上。提前
`torch.load` 只会让常驻内存 +0.7 GB，换不来任何速度。

失败静默
--------
没装 torch、内存不够、导入中途抛异常 —— 都不影响任何功能：真正的请求会自己报
那条人话（`ModelUnavailable`）。这里只记一行日志，而且**失败后不再重试**（一个
坏掉的导入重试一百遍也是坏的）。
"""

from __future__ import annotations

import importlib
import os
import threading
import time
from typing import Optional

#: 提前导进来的模块。第一个就把 torch / numba / scipy / demo_extract 全带进来
#: 了（`app.ai.service` → `app.ai.features` → `scripts.training_data` → torch），
#: 第二个是传统统计要用的那层（numpy + `visualizer.stats`）。顺序无关紧要，
#: 全都要。
_MODULES = (
    "app.ai.service",
    "visualizer.stats",
)

#: 排上之后先等一会儿再开始导。库页面自己还有一批请求（列表 / 缩略图 / 地图）
#: 要跑，让它们先把首屏画完，别一上来就抢 GIL 和磁盘。
DELAY_SEC = 2.0

#: 置成 1 就整个关掉（测试用：一个测试进程里跑几十次切库，不该每次都等 torch）。
DISABLE_ENV = "CSNET_NO_PRELOAD"

_lock = threading.Lock()
_thread: Optional[threading.Thread] = None
#: idle → loading → ready / failed。别的模块只读它做诊断，不影响任何逻辑。
_state = "idle"
_error: Optional[str] = None
_elapsed_ms = 0.0


def _log(msg: str) -> None:
    print(f"[preload] {msg}", flush=True)


def start(*, delay: float = DELAY_SEC) -> bool:
    """排一次后台预热。返回 ``True`` = 这次真的排上了。

    幂等：一个进程只跑一次，重复调用是空操作（库页面每次刷新都会调它）。
    """
    global _thread, _state
    if os.environ.get(DISABLE_ENV):
        return False
    with _lock:
        if _thread is not None:
            return False
        _state = "loading"
        _thread = threading.Thread(target=_run, args=(float(delay),),
                                   name="ai-preload", daemon=True)
        _thread.start()
    return True


def _run(delay: float) -> None:
    global _state, _error, _elapsed_ms
    if delay > 0:
        time.sleep(delay)
    t0 = time.perf_counter()
    try:
        for name in _MODULES:
            importlib.import_module(name)
    except BaseException as exc:  # noqa: BLE001 - 预热失败不该带走任何东西
        _state, _error = "failed", f"{type(exc).__name__}: {exc}"
        _log(f"AI 运行时预热失败（不影响功能）：{_error}")
        return
    _elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _state = "ready"
    _log(f"AI 运行时已就绪 {_elapsed_ms:.0f} ms")


def state() -> str:
    """``idle`` / ``loading`` / ``ready`` / ``failed``。"""
    return _state


def ready() -> bool:
    return _state == "ready"


def error() -> Optional[str]:
    return _error


def elapsed_ms() -> float:
    return round(_elapsed_ms, 1)


def wait(timeout: Optional[float] = None) -> bool:
    """等预热结束（测试 / 诊断用）。返回"准备好了没有"。"""
    thread = _thread
    if thread is None:
        return _state == "ready"
    thread.join(timeout)
    return _state == "ready" and not thread.is_alive()


def reset() -> None:
    """忘掉这次预热（只有测试用；正在跑的线程停不下来，也不该停）。"""
    global _thread, _state, _error, _elapsed_ms
    with _lock:
        _thread = None
        _state = "idle"
        _error = None
        _elapsed_ms = 0.0
