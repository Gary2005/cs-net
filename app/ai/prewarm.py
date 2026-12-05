"""一键补齐 AI 预测缓存：把库里还没有缓存的 Demo 逐个分析完并落盘。

为什么要"逐个提交"而不是排一个大任务
----------------------------------
:mod:`app.ai.queue` 只有一个 worker（模型常驻显存，两个推理只会互相抢）。如果
把整库塞成**一个** AI 任务，它会占住这个 worker 几十分钟到几个小时；用户中途
想点开一场回放看某一回合的 AI，就得排在整库后面。

所以这里只有**控制器**：一次只把"这一场 Demo"交给 AI 队列，等它跑完再交下一场。
用户插进来的单回合请求最多排在当前这一场后面，而不是排在整库后面。

控制器自己也占一个 worker（:data:`manager`），因为它在等 AI 队列时是睡着的：
不能占提取队列（新 demo 还要入库），更不能占 AI 队列（那正是它要等的东西）。
它跑在「任务」抽屉里能看到的那条 `ai-batch` 任务上。

缓存怎么算"已经有了"
-------------------
一个 Demo 算分析过 = 比赛级汇总（`app.ai.cache.match_cache_path`）的版本对得上，
并且每个回合的载荷（`app.ai.cache.cache_path`）都在。只有汇总在、回合载荷被删掉
的那种，`predict_match` 会把缺的回合补上：已有的回合直接读盘，不重算。

判断只读文件系统（`:mod:`app.ai.cache` 是轻量模块），所以库页面一打开就能问
"还有几场没分析"，不会为了一个数字把 torch 拖进来。
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from typing import Any, Optional

from .. import db, jobs

#: 批量补齐的控制器队列。真正的推理在 `app.ai.queue`，这里只负责"交给它、等它"。
manager = jobs.JobManager(workers=1)

#: 任务类型（出现在「任务」抽屉里）。
KIND = "ai-batch"

#: 等 AI 队列时多久看一次进度。比一帧慢、比人的耐心快得多。
_WAIT = 0.25

#: 表示"进程要退出"的异常，不能被当成"这一场分析失败"。
_FATAL = (KeyboardInterrupt, SystemExit, GeneratorExit)

_model_lock = threading.Lock()
#: 成功算出来的 `(ok, reason, model_key)`。失败不缓存：用户可能正要去下权重。
_model_cache: Optional[tuple[bool, Optional[str], Optional[str]]] = None


def _log(msg: str) -> None:
    print(f"[ai] {msg}", flush=True)


def _one_line(exc: BaseException, limit: int = 200) -> str:
    text = " ".join(str(exc).split())
    return (text or type(exc).__name__)[:limit]


# ═══════════════════════════════════════════════════════════════════════════
# 模型 / 缓存状态（只碰文件，不加载权重）
# ═══════════════════════════════════════════════════════════════════════════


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


def pending_rows(*, stride: Optional[int] = None) -> list[dict[str, Any]]:
    """还没缓存 AI 的 Demo（新→旧）。模型不可用时返回全部 —— 它们确实都没缓存。"""
    from .cache import DEFAULT_STRIDE

    rows = db.ai_analysis_rows()
    ok, _reason, model_key = model_status()
    if not ok or not model_key:
        return rows
    stride = int(stride or DEFAULT_STRIDE)
    return [r for r in rows if not demo_cached(r, model_key, stride=stride)]


def status(*, stride: Optional[int] = None) -> dict[str, Any]:
    """库页面的「一键运行 AI」按钮要的全部信息。"""
    from .cache import DEFAULT_STRIDE

    stride = int(stride or DEFAULT_STRIDE)
    rows = db.ai_analysis_rows()
    ok, reason, model_key = model_status()
    if ok and model_key:
        pending = sum(1 for r in rows if not demo_cached(r, model_key, stride=stride))
    else:
        pending = len(rows)
    return {
        "ok": ok,
        "reason": reason,
        "stride": stride,
        "total": len(rows),
        "pending": pending,
        "cached": len(rows) - pending,
        "job": _active_job(),
    }


def _active_job() -> Optional[dict[str, Any]]:
    return next(
        (j for j in manager.list(active_only=True) if j.get("kind") == KIND), None
    )


# ═══════════════════════════════════════════════════════════════════════════
# 排队
# ═══════════════════════════════════════════════════════════════════════════


def queue_batch(*, stride: Optional[int] = None) -> dict[str, Any]:
    """给库里所有还没有缓存的 Demo 排一次分析。

    返回 ``{job_id, queued, pending, already}``；`job_id=None` 表示没有要做的活。
    模型不可用时抛 :class:`app.ai.models.ModelUnavailable`，路由把它变成 503 +
    `kind="models"`，界面直接引导去下权重。
    """
    from .cache import DEFAULT_STRIDE
    from .models import ModelUnavailable

    stride = int(stride or DEFAULT_STRIDE)
    ok, reason, model_key = model_status()
    if not ok or not model_key:
        raise ModelUnavailable(reason or "AI 模型不可用")

    rows = db.ai_analysis_rows()
    todo = [r for r in rows if not demo_cached(r, model_key, stride=stride)]
    active = _active_job()
    if active is not None:
        # 连点两下 / 两个浏览器：第二个跟着看已有的那个任务，不再排一份。
        return {"job_id": active["id"], "queued": 0, "pending": len(todo),
                "already": True}
    if not todo:
        return {"job_id": None, "queued": 0, "pending": 0, "already": False}

    ids = [int(r["id"]) for r in todo]
    manager.start()
    job = manager.submit_unique(
        KIND,
        f"AI 分析 {len(ids)} 个 Demo",
        lambda worker: _run_batch(worker, ids, stride),
        subject=(KIND, model_key, stride),
    )
    if job is None:                     # 刚好有人抢先提交了同一批
        active = _active_job()
        return {"job_id": active["id"] if active else None, "queued": 0,
                "pending": len(todo), "already": True}
    _log(f"批量 AI 分析入队：{len(ids)} 个 Demo（stride={stride}）")
    return {"job_id": job.id, "queued": len(ids), "pending": len(todo),
            "already": False}


def queue_demo(demo_id: int, *, stride: Optional[int] = None) -> Optional[str]:
    """入库之后给**这一场**排一次 AI 分析（设置里的 `auto_ai`）。

    没有权重 / 没有 torch 时安静返回 None：提取本身不能被 AI 的可用性拖累，
    用户装好权重之后在库页面点一次「AI 分析」就能把历史补上。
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
        job.set_step(msg, frac)

    return say


def _demo_subject(csz_path: str | Path, stride: int) -> tuple:
    """AI 队列里"这一场 Demo"的键（入库自动排的那次和批量那次共用，去重靠它）。"""
    from . import cache

    return ("ai", "demo", cache.demo_key(csz_path, {}), int(stride))


# ═══════════════════════════════════════════════════════════════════════════
# 控制器
# ═══════════════════════════════════════════════════════════════════════════


def _run_batch(job: jobs.Job, ids: list[int], stride: int) -> dict[str, Any]:
    total = len(ids)
    ok = failed = skipped = 0
    errors: list[str] = []
    for i, demo_id in enumerate(ids):
        row = db.get_demo(demo_id)
        name = " ".join(
            str((row or {}).get("display_name") or (row or {}).get("filename")
                or f"#{demo_id}").split()
        )
        job.set_step(f"AI 分析 {i + 1}/{total} · {name}", i / total)
        try:
            outcome = _analyze_one(demo_id, stride=stride, job=job, index=i, total=total)
        except _FATAL:
            raise
        except BaseException as exc:  # noqa: BLE001 - 一场失败不该停掉整批
            # BaseException 而不是 Exception：`.csz` 的解码栈里也有 Rust
            # （demoparser2 的 PanicException 不是 Exception），一份坏文件不该
            # 让整批停下，更不该把 worker 线程弄丢。
            failed += 1
            if len(errors) < 10:
                errors.append(f"{name}：{_one_line(exc)}")
            continue
        if outcome == "skipped":
            skipped += 1
        else:
            ok += 1

    tail = f"，{failed} 个失败" if failed else ""
    job.set_step(f"完成：{ok} 个成功{tail}", 1.0)
    _log(f"批量 AI 分析结束：{ok} 成功 / {failed} 失败 / {skipped} 跳过")
    return {"total": total, "ok": ok, "failed": failed, "skipped": skipped,
            "errors": errors}


def _analyze_one(demo_id: int, *, stride: int, job: Optional[jobs.Job] = None,
                 index: int = 0, total: int = 1) -> str:
    """把一场交给 AI 队列并等它跑完。返回 ``"ok"`` / ``"skipped"``。"""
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

    _wait(inner, handoff, job, index=index, total=total, name=name)
    if handoff.error is not None:
        raise handoff.error
    if handoff.result is None:
        raise RuntimeError("AI 任务被取消")
    return "ok"


class _Handoff:
    """AI 队列里的那次推理把结果 / 异常交回控制器线程。"""

    __slots__ = ("done", "result", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: Optional[dict[str, Any]] = None
        self.error: Optional[BaseException] = None


def _wait(inner: jobs.Job, handoff: _Handoff, job: Optional[jobs.Job], *,
          index: int, total: int, name: str) -> None:
    """一边等一边把内层任务的进度映到批量任务上。"""
    from . import queue as ai_queue

    while not handoff.done.wait(_WAIT):
        snap = ai_queue.manager.get(inner.id)
        state = snap.state if snap is not None else "gone"
        if state in ("error", "cancelled", "gone"):
            return
        if state == "done":
            # 状态已经翻成 done，`finally` 里那一下 set 就在后面几微秒内。
            handoff.done.wait(1.0)
            return
        if job is not None:
            frac = (index + float(snap.progress or 0.0)) / max(1, total)
            job.set_step(f"AI 分析 {index + 1}/{total} · {name} · {snap.step}", frac)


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
