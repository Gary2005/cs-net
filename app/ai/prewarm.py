"""AI 预测缓存的判定与排队：**这一场算过没有**、**入库后要不要排一场**。

全库批量不在这里
---------------
"把库里还没分析的 Demo 一次补齐"现在只有一份实现：:mod:`app.analysis` 的「一键
分析」（库页面和玩家索引页顶栏的按钮都打同一批接口）。它一场一场地把活交给 AI
队列，AI 那一半用的就是这里的 :func:`analyze_one` —— 所以两个按钮点同一场不会
算两遍。

这个模块只留三件和"一场"有关的事：

* :func:`demo_cached` —— 这一场的 AI 缓存齐了没（比赛级汇总 + **每个回合**的
  载荷，版本还要对得上）。只剩汇总、回合载荷被删掉的那种算没齐：`predict_match`
  会补缺的回合，已有的直接读盘。
* :func:`analyze_one` —— 把一场交给 AI 队列并等它跑完（批量控制器用）。
* :func:`queue_demo` —— 入库后给这一场排一次 AI 分析（设置里的 `auto_ai`）。

为什么是"一场一场"：AI 队列只有一个 worker（模型常驻显存，两个推理只会互相抢）。
把整库塞成一个任务会让它占住那个 worker 几十分钟到几小时，用户中途点开一场回放
就得排在整库后面。控制器自己占一个 worker（`app.analysis.manager`），因为它等
AI 队列时是睡着的：不能占提取队列（新 demo 还要入库），更不能占 AI 队列。

判断只读文件系统（`:mod:`app.ai.cache` 是轻量模块），所以页面一打开就能问"还有
几场没分析"，不会为了一个数字把 torch 拖进来。
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .. import db, jobs

#: 模型只吃固定 10 人（5v5）。和 `scripts.training_data.constants.N_PLAYERS`、
#: `demo_extract.recipes.MODEL_PLAYERS` 是同一个数 —— 这里不 import 它们，因为
#: 那两个包会把训练栈（numpy / demoparser2，~1 s）拖进"打开库页面"的路径。
MODEL_PLAYERS = 10

#: 等 AI 队列时多久看一次进度。比一帧慢、比人的耐心快得多。
_WAIT = 0.25

#: 表示"进程要退出"的异常，不能被当成"这一场分析失败"。
_FATAL = (KeyboardInterrupt, SystemExit, GeneratorExit)

_model_lock = threading.Lock()
#: 成功算出来的 `(ok, reason, model_key)`。失败不缓存：用户可能正要去下权重。
_model_cache: Optional[tuple[bool, Optional[str], Optional[str]]] = None


# ═══════════════════════════════════════════════════════════════════════════
# 模型 / 缓存状态（只碰文件，不加载权重）
# ═══════════════════════════════════════════════════════════════════════════


def roster_ok(row: dict[str, Any]) -> bool:
    """这一场的阵容能不能喂模型：`players_json` 正好 10 人。

    只读数据库里的球员名单，不解码 `.csz`、不加载权重 —— 「还有几场没分析」
    那个查询每打开一次库页面都会跑。不是 10 人的场（替补 / 换人 / 残局）AI 整场
    不做，`app.analysis` 把它们数进 `ai_unavailable` 并点名，不排注定失败的任务。

    **名单缺失 / 读不出来时返回 True（"看不出来，别在这里拦"）**：真正的判据
    永远是 `.csz` 里的人数（`features.require_model_roster`），这里只是一个不
    解码文件的快速预筛。老记录（提取早期没有 `players_json`）不该因此永远排不
    上 AI。
    """
    raw = row.get("players_json")
    if not raw:
        return True
    try:
        players = json.loads(raw)
    except (TypeError, ValueError):
        return True
    return isinstance(players, list) and len(players) == MODEL_PLAYERS


def model_status() -> tuple[bool, Optional[str], Optional[str]]:
    """``(能不能跑, 说明, 缓存键里的模型指纹)``。

    "能不能跑"只查两件事：写死的那两份权重在不在、装没装 torch。真正加载
    1.5 GB 权重是几分钟一次的事，不该在页面加载时做。
    """
    global _model_cache
    with _model_lock:
        if _model_cache is not None:
            return _model_cache
        from . import models

        if importlib.util.find_spec("torch") is None:
            _model_cache = (False, "AI 预测需要 torch（用 conda env cs-net-v5 启动）", None)
            return _model_cache
        try:
            aim = models.pinned_run("aim")
            spatial = models.pinned_run("spatial_prediction")
        except models.ModelUnavailable as exc:
            return (False, str(exc), None)
        _model_cache = (True, None, models.signature_key(aim, spatial))
        return _model_cache


def demo_cached(row: dict[str, Any], model_key: str, *,
                stride: int) -> bool:
    """这一场 Demo 的 AI 缓存齐了没（比赛级汇总 + 每个回合）。"""
    from . import cache

    csz = row.get("csz_path")
    if not csz:
        return False
    demo = cache.demo_key(csz, {})
    hit = cache.read_match_cache(
        cache.match_cache_path(demo, model_key, stride),
        round_version=cache.CACHE_VERSION,
    )
    if hit is None:
        return False
    rounds = int(row.get("total_rounds") or 0)
    if rounds <= 0:
        # 老记录没记回合数：汇总在就算齐了，逐回合再查也没有依据。
        return True
    return all(
        cache.cache_path(demo, model_key, stride, i).is_file()
        for i in range(rounds)
    )


# ═══════════════════════════════════════════════════════════════════════════
# 入库后给这一场排队
# ═══════════════════════════════════════════════════════════════════════════


def queue_demo(demo_id: int, *, stride: Optional[int] = None) -> Optional[str]:
    """入库之后给**这一场**排一次 AI 分析（设置里的 `auto_ai`）。

    没有权重 / 没有 torch 时安静返回 None：提取本身不能被 AI 的可用性拖累，
    用户装好权重之后在页面点一次「一键分析」就能把历史补上。
    """
    from . import queue as ai_queue
    from .cache import DEFAULT_STRIDE

    stride = int(stride or DEFAULT_STRIDE)
    ok, _reason, model_key = model_status()
    if not ok or not model_key:
        return None
    row = db.get_demo(int(demo_id))
    if row is None or not row.get("csz_path"):
        return None
    if not roster_ok(row):
        return None                     # 人数不对：AI 整场不做，别排一个注定失败的任务
    csz = Path(row["csz_path"])
    if not csz.is_file() or demo_cached(row, model_key, stride=stride):
        return None
    name = row.get("display_name") or row["filename"]
    job = ai_queue.submit(
        f"AI 分析 {name}",
        lambda worker: _predict_demo(int(demo_id), csz, stride, _reporter(worker)),
        subject=_demo_subject(csz, stride),
    )
    return job.id if job is not None else None


def _reporter(job: jobs.Job):
    """:meth:`jobs.Job.set_step` 的 ``(step, pct)`` → 推理那边的 ``(pct, step)``。

    两个回调的参数顺序是**反的**（`predict_match(progress)` 一直按
    `progress(0..1, 一句话)` 调），直接用 `set_step` 会把百分比当文案传进去。
    """

    def say(frac: float, msg: str) -> None:
        # Every inference step reports progress through this callback, so it is
        # also where a paused/cancelled AI job notices its control flags.  Do
        # this before set_step: a pause must not overwrite the saved step text
        # with the next stage before the worker catches the exception.
        job.checkpoint()
        job.set_step(msg, frac)

    return say


def _demo_subject(csz_path: str | Path, stride: int) -> tuple:
    """AI 队列里"这一场 Demo"的键（入库自动排的那次和批量那次共用，去重靠它）。"""
    from . import cache

    return ("ai", "demo", cache.demo_key(csz_path, {}), int(stride))


# ═══════════════════════════════════════════════════════════════════════════
# 交给 AI 队列并等它跑完
# ═══════════════════════════════════════════════════════════════════════════


def analyze_one(demo_id: int, *, stride: int, job: Optional[jobs.Job] = None,
                index: int = 0, total: int = 1, prefix: str = "AI 分析",
                progress_at: float = 0.0) -> str:
    """把**一场** Demo 交给 AI 队列并等它跑完。

    返回 ``"ok"`` / ``"skipped"`` / ``"cancelled"``；后者表示内层 AI 任务
    被单独取消了（外层批量控制器不算失败，可以继续下一场）。

    这是「一键分析」（:mod:`app.analysis`）用的入口：两个按钮点同一场不会算
    两遍（AI 队列按 `_demo_subject` 去重）。

    Args:
        prefix: 进度文案的开头（一键分析那边传「分析」）。
        progress_at: 这一场在总进度里已经走过的比例（0~1）。控制器先算完传统
            统计再交过来，传 0.25 让进度条从上一格**往前**接着走，而不是先跳
            上去再退回来。

    已经在算的那一场直接返回 ``"skipped"``，不排第二份。
    """
    from . import queue as ai_queue

    row = db.get_demo(demo_id)
    if row is None or not row.get("csz_path"):
        return "skipped"
    csz = Path(row["csz_path"])
    if not csz.is_file():
        raise FileNotFoundError("这个 Demo 的 .csz 不在了")

    name = row.get("display_name") or row["filename"]
    handoff = _Handoff()

    def run(worker: jobs.Job):
        # The same closure runs again after the inner job is paused and resumed.
        # Start each attempt with a clean handoff so a stale error/done flag
        # from the previous attempt cannot end the wait early.
        handoff.error = None
        handoff.result = None
        handoff.done.clear()
        try:
            handoff.result = _predict_demo(demo_id, csz, stride, _reporter(worker))
            return handoff.result
        except BaseException as exc:  # noqa: BLE001 - 原样交给控制器线程
            handoff.error = exc
            raise
        finally:
            handoff.done.set()

    inner = ai_queue.submit(f"AI 分析 {name}", run, subject=_demo_subject(csz, stride))
    if inner is None:
        # 这一场已经在算了（比如刚入库时自动排的那次）：等它也一样，别排第二份。
        return "skipped"

    final = _wait(inner, handoff, job, index=index, total=total, name=name,
                  prefix=prefix, progress_at=progress_at)
    if final == "cancelled":
        # The inner AI job was cancelled on its own (not via the outer batch).
        # Do not turn that into "this demo failed"; the controller can continue
        # with the next demo.
        return "cancelled"
    if final == "gone":
        raise RuntimeError("AI 任务不存在")
    if final == "error":
        if handoff.error is not None:
            raise handoff.error
        raise RuntimeError("AI 任务失败")
    if handoff.error is not None:
        raise handoff.error
    if handoff.result is None:
        raise RuntimeError("AI 任务没有返回结果")
    return "ok"


class _Handoff:
    """AI 队列里的那次推理把结果 / 异常交回控制器线程。"""

    __slots__ = ("done", "result", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: Optional[dict[str, Any]] = None
        self.error: Optional[BaseException] = None


def _wait(inner: jobs.Job, handoff: _Handoff, job: Optional[jobs.Job], *,
          index: int, total: int, name: str, prefix: str = "AI 分析",
          progress_at: float = 0.0) -> str:
    """一边等一边把内层任务的进度映到批量任务上（``progress_at`` 见 `analyze_one`）。

    Returns the inner job's terminal state (``done`` / ``error`` / ``cancelled``
    / ``gone``).  A directly-paused inner job is waited through: when it resumes
    the same ``run`` closure clears its handoff and continues.
    """
    from . import queue as ai_queue

    base = min(max(float(progress_at), 0.0), 0.95)
    while True:
        if job is not None:
            try:
                job.checkpoint()
            except jobs.JobControl:
                # The batch controller is being paused/cancelled while waiting
                # for its inner AI job.  Stop that job too: otherwise the
                # paused controller would leave a model-running worker behind.
                snap0 = ai_queue.manager.get(inner.id)
                if snap0 is not None and jobs.is_active_state(snap0.state):
                    try:
                        ai_queue.manager.cancel(inner.id)
                    except jobs.JobStateError:
                        pass  # it finished between the check and the cancel
                # Wait until the inner job is really terminal before letting
                # the outer one reach "paused".  On resume the controller
                # re-submits this demo's AI job and must not be refused as a
                # duplicate of the still-cancelling old one.
                while True:
                    snap = ai_queue.manager.get(inner.id)
                    if snap is None or not jobs.is_active_state(snap.state):
                        break
                    time.sleep(0.05)
                raise
        snap = ai_queue.manager.get(inner.id)
        state = snap.state if snap is not None else "gone"
        if state in ("error", "cancelled", "gone"):
            handoff.done.wait(1.0)
            return state
        if state == "done":
            # 状态已经翻成 done，`finally` 里那一下 set 就在后面几微秒内。
            handoff.done.wait(1.0)
            return "done"
        if state == "paused":
            # Paused on its own (from the drawer).  Wait for resume or cancel;
            # do not mistake the previous attempt's handoff for a result.
            time.sleep(_WAIT)
            continue
        # queued / running / cancelling
        if job is not None:
            frac = (index + base + (1.0 - base) * float(snap.progress or 0.0)
                    ) / max(1, total)
            job.set_step(f"{prefix} {index + 1}/{total} · {name} · {snap.step}", frac)
        # `done` may still be set from the attempt that paused the job until the
        # resumed closure clears it, so waiting on it blindly would busy-loop.
        if handoff.done.is_set():
            time.sleep(_WAIT)
        else:
            handoff.done.wait(_WAIT)


def _predict_demo(demo_id: int, csz: Path, stride: int, progress=None) -> dict[str, Any]:
    """解码一场 ``.csz``，把整场预测算完（逐回合载荷 + 比赛级汇总都落盘）。"""
    from ..ingest import _demo_extract
    from . import cache, service, stats as stats_mod

    codec, _extract = _demo_extract()
    data = codec.load(csz)

    # 模型加载失败必须**抛出**，不能留给 predict_match：那个函数把逐回合的异常
    # 记进 `errors` 然后照常返回一个空统计，汇总缓存一写，这一场就被永久标成
    # "分析过了"（换好权重也不会再算）。
    service.Predictor.instance().bundle()

    payload = stats_mod.predict_match(data, csz, stride=stride, progress=progress)
    stats_mod.write_match_cache(
        cache.match_cache_path(cache.demo_key(csz, data),
                               service.Predictor.instance().model_key, stride),
        payload,
    )
    return {
        "demo_id": int(demo_id),
        "rounds": payload.get("rounds_total"),
        "errors": len(payload.get("errors") or []),
    }
