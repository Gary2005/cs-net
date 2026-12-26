"""库页面 / 选手页共用的「一键分析」：传统统计 + AI 统计 + 图权缓存一次补齐。

为什么是"每一场"而不是"每个选手"
--------------------------------
玩家档案的两个页签（传统 / AI）都是"点开才算"：传统统计要解码一场 `.csz` 再
扫事件（第一场 5~10 s），AI 统计要逐回合跑模型（一场几分钟）。一个选手打过
二十场，就是二十场的活，所以"一个一个点进去"很慢。而这两份缓存的键都是**一场
比赛**（`app/data/stats/<key>.json` / `app/data/ai/<demo>/...`），和"哪个玩家"
无关 —— 库里每一场都算过，所有人的档案页就都是几十毫秒。所以这里做的是全库
预热，不是按玩家排队。

"已经缓存了"怎么判（只碰文件系统）
--------------------------------
两个页签自己读的是同一套版本号，这里用它们的判定函数，不另写一份：

* 传统：:func:`app.stats_api.trad_cached` —— `stats/<key>.json` 的
  `version == TRAD_VERSION` 且 `ok`；
* AI：:func:`app.ai.prewarm.demo_cached` —— 比赛级汇总 + **每个回合**的载荷都在，
  而且版本对得上（少一个回合文件就要重算）。

一个 Demo 只有在**三份**都齐了之后才算"分析过"：传统统计、AI 统计、以及 4Hz
图权 s(v) 缓存。待办里缺任何一份都算没完成（AI 不可用时仍沿用原来的规则，
不把算不出来的 AI 计进 pending，但图权是本地几何，没有这个豁免）。已经齐了
的一场一个字节都不碰。

AI 那一半为什么又是"逐个提交"
----------------------------
真正的推理交给 `app.ai.queue`（一个 worker，模型常驻），入口是
:func:`app.ai.prewarm.analyze_one`，所以两个页面的按钮、回放页 / 统计页点同一场
都不会算两遍。这里只是控制器：一场一场地交出去、等它跑完，再交下一场 —— 用户
中途点开的回放 / 统计最多排在当前这一场后面，而不是排在整库后面（理由同
:mod:`app.ai.prewarm`）。

传统统计在控制器线程里做（解码 + 扫事件），在把这一场交给 AI 队列**之前**做完，
所以两个解码不会同时进行、也不占两份内存。AI 那一步的进度从这一场的 25% 开始
（`analyze_one(progress_at=0.25)`），进度条不会先跳上去再退回来。

为什么用独立的 `manager`
-----------------------
它在等 AI 队列时是睡着的：不能占提取队列（新 demo 还要入库），更不能占 AI 队列
（那正是它要等的东西）。所以它有自己的 worker，出现在库页面「任务」抽屉里的
`analysis` 那一条上（`/api/library/jobs` 合并所有队列，见 `app/api.py::_job_queues`）。

没有权重 / 没装 torch 时**只补传统统计**，结果里写明 AI 被跳过（`ai_off`）——
传统统计不依赖模型，不该跟着一起失败。
"""

from __future__ import annotations

from typing import Any, Optional

from . import db, jobs

#: 「一键分析」的控制器队列。真正的推理在 `app.ai.queue`，这里只负责"交给它、等它"。
manager = jobs.JobManager(workers=1)

#: 任务类型（出现在「任务」抽屉里）。
KIND = "analysis"

#: 表示"进程要退出"的异常，不能被当成"这一场分析失败"。
_FATAL = (KeyboardInterrupt, SystemExit, GeneratorExit)


def _log(msg: str) -> None:
    print(f"[analysis] {msg}", flush=True)


def _one_line(exc: BaseException, limit: int = 200) -> str:
    text = " ".join(str(exc).split())
    return (text or type(exc).__name__)[:limit]


# ═══════════════════════════════════════════════════════════════════════════
# 状态：缺什么（只读文件，不解码、不加载权重）
# ═══════════════════════════════════════════════════════════════════════════


def _pending(rows: list[dict[str, Any]], *, stride: int, ok: bool,
             model_key: Optional[str]) -> tuple[list[int], int, int, int, int]:
    """``(待办 id, 缺传统几场, 缺 AI 几场, AI 不可用几场, 缺图权几场)``。

    顺序就是 `ai_analysis_rows()` 的顺序（新→旧）。阵容不是 10 人的场不计进
    "缺 AI"（它们的 AI 永远算不出来），单独数在第四项里，界面上说明原因。
    """
    from . import map_control
    from .ai import prewarm
    from .stats_api import trad_cached

    trad_n = ai_n = unavailable_n = control_n = 0
    ids: list[int] = []
    for row in rows:
        need_trad = not trad_cached(row.get("csz_path"))
        need_control = not map_control.demo_cached(
            row.get("csz_path"), int(row.get("total_rounds") or 0),
            str(row.get("map_name") or ""),
        )
        roster_ok = prewarm.roster_ok(row)
        usable = bool(ok and model_key and roster_ok)
        need_ai = bool(
            usable
            and not prewarm.demo_cached(row, model_key, stride=stride)
        )
        if not roster_ok:
            unavailable_n += 1
        trad_n += need_trad
        ai_n += need_ai
        control_n += need_control
        if need_trad or need_ai or need_control:
            ids.append(int(row["id"]))
    return ids, trad_n, ai_n, unavailable_n, control_n


def status(*, stride: Optional[int] = None) -> dict[str, Any]:
    """两个页面的按钮要的全部信息：几场、缺什么、批量任务在不在跑。

    `pending` 是"还缺传统统计、AI 统计或图权 s(v) 缓存任意一份"的场数 —— 和
    按钮的角标、点击后真正排队的那批是同一个数。模型不可用时 `ai_ok=false` +
    `reason`，而且 AI 那部分不计进 `pending`（现在就算不出来，用户得先下权重）；
    图权是本地几何，没有这个豁免，缺了就一直算没分析完。
    """
    from .ai import prewarm
    from .ai.cache import DEFAULT_STRIDE

    stride = int(stride or DEFAULT_STRIDE)
    rows = db.ai_analysis_rows()
    ok, reason, model_key = prewarm.model_status()
    ids, trad_n, ai_n, unavailable_n, control_n = _pending(
        rows, stride=stride, ok=ok, model_key=model_key
    )
    return {
        "ok": True,
        "ai_ok": bool(ok),
        "reason": reason,
        "stride": stride,
        "total": len(rows),
        "pending": len(ids),
        "trad_pending": trad_n,
        "ai_pending": ai_n,
        "map_control_pending": control_n,
        #: 阵容不是 10 人（替补 / 换人 / 残局）所以 AI 永远不可用的场数。
        "ai_unavailable": unavailable_n,
        "trad_cached": len(rows) - trad_n,
        "ai_cached": (len(rows) - ai_n) if ok else None,
        "map_control_cached": len(rows) - control_n,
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
    """给库里还没分析完的每一场排一次「一键分析」。

    返回 ``{job_id, queued, pending, already, ai_ok, reason}``；`job_id=None` 表示
    没有要做的活（三份都齐了，或者模型不可用但传统统计 / 图权也齐了）。连点
    两下、两个浏览器同时点：第二个跟着看第一个任务，不排第二份。
    """
    from .ai import prewarm
    from .ai.cache import DEFAULT_STRIDE

    stride = int(stride or DEFAULT_STRIDE)
    rows = db.ai_analysis_rows()
    ok, reason, model_key = prewarm.model_status()
    ids, _trad_n, _ai_n, _unavailable, _control_n = _pending(
        rows, stride=stride, ok=ok, model_key=model_key
    )

    active = _active_job()
    if active is not None:
        return {"job_id": active["id"], "queued": 0, "pending": len(ids),
                "already": True, "ai_ok": bool(ok), "reason": reason}
    if not ids:
        return {"job_id": None, "queued": 0, "pending": 0, "already": False,
                "ai_ok": bool(ok), "reason": reason}

    manager.start()
    job = manager.submit_unique(
        KIND,
        f"一键分析 {len(ids)} 场",
        lambda worker: _run_batch(worker, ids, stride, ai_ok=ok, model_key=model_key,
                                  reason=reason),
        subject=(KIND, stride),
    )
    if job is None:                     # 刚好有人抢先提交了同一批
        active = _active_job()
        return {"job_id": active["id"] if active else None, "queued": 0,
                "pending": len(ids), "already": True, "ai_ok": bool(ok),
                "reason": reason}
    _log(f"一键分析入队：{len(ids)} 场（stride={stride}，AI {'可用' if ok else '跳过'}）")
    return {"job_id": job.id, "queued": len(ids), "pending": len(ids),
            "already": False, "ai_ok": bool(ok), "reason": reason}


# ═══════════════════════════════════════════════════════════════════════════
# 控制器
# ═══════════════════════════════════════════════════════════════════════════


def _run_batch(job: jobs.Job, ids: list[int], stride: int, *,
               ai_ok: bool, model_key: Optional[str], reason: Optional[str] = None
               ) -> dict[str, Any]:
    from .ai import prewarm
    from .ai.models import ModelUnavailable
    from .stats_api import demo_trad_stats, trad_cached

    total = len(ids)
    ok = failed = skipped = 0
    built_trad = cached_trad = built_ai = cached_ai = skipped_ai = 0
    built_control = cached_control = 0
    #: 阵容不是 10 人、AI 整场不做的场（不是失败，原因直接给用户）。
    unavailable: list[str] = []
    errors: list[str] = []

    for i, demo_id in enumerate(ids):
        job.checkpoint()
        row = db.get_demo(demo_id)
        name = " ".join(
            str((row or {}).get("display_name") or (row or {}).get("filename")
                or f"#{demo_id}").split()
        )
        job.set_step(f"分析 {i + 1}/{total} · {name}", i / max(1, total))

        csz = (row or {}).get("csz_path")
        if row is None or not csz:
            skipped += 1
            continue
        bad = False

        # ── 传统统计：在控制器这边算，交给 AI 队列之前做完 ────────────────
        try:
            if trad_cached(csz):
                cached_trad += 1
            else:
                job.checkpoint()
                job.set_step(f"分析 {i + 1}/{total} · {name} · 传统统计…",
                             (i + 0.1) / max(1, total))
                demo_trad_stats(csz, demo_id=demo_id)
                built_trad += 1
        except jobs.JobControl:
            raise
        except _FATAL:
            raise
        except BaseException as exc:  # noqa: BLE001 - 传统失败不该拖住 AI 那一半
            bad = True
            if len(errors) < 10:
                errors.append(f"{name} · 传统统计：{_one_line(exc)}")
            _log(f"{name} 传统统计失败：{_one_line(exc)}")

        # ── 图权 s(v)：4Hz 逐回合缓存。缺缓存就算「这一场没分析完」──────────
        try:
            from . import map_control
            from .ingest import _demo_extract

            rounds = int(row.get("total_rounds") or 0)
            map_name = str(row.get("map_name") or "")
            if map_control.demo_cached(csz, rounds, map_name):
                cached_control += 1
            else:
                job.checkpoint()
                job.set_step(f"分析 {i + 1}/{total} · {name} · 图权…",
                             (i + 0.2) / max(1, total))
                codec, _ = _demo_extract()
                data = codec.load(csz)

                def _control_progress(frac, msg, _i=i, _total=total, _job=job):
                    _job.checkpoint()
                    _job.set_step(
                        msg, (_i + 0.2 + 0.05 * float(frac)) / max(1, _total)
                    )

                info = map_control.build_demo(
                    csz, data,
                    progress=_control_progress,
                )
                if info.get("failed"):
                    detail = info["failed"][0].get("error", "")
                    raise RuntimeError(
                        f"{len(info['failed'])} 个回合图权未完成"
                        + (f"：{detail}" if detail else "")
                    )
                if not map_control.demo_cached(csz, rounds, map_name):
                    raise RuntimeError("图权缓存没有写全")
                built_control += 1
                job.checkpoint()
        except jobs.JobControl:
            raise
        except _FATAL:
            raise
        except BaseException as exc:  # noqa: BLE001 - 一场失败不该停掉整批
            bad = True
            if len(errors) < 10:
                errors.append(f"{name} · 图权：{_one_line(exc)}")
            _log(f"{name} 图权失败：{_one_line(exc)}")

        # ── AI 统计：交给 AI 队列并等它（已经缓存 / 没有权重就跳过）────────
        try:
            if not ai_ok:
                pass
            elif not prewarm.roster_ok(row):
                # 不是 10 人（替补 / 换人 / 残局）：模型没有对应的输入形状。
                # 不排任务、不算失败，名字进 `ai_unavailable` 让界面说清楚。
                skipped_ai += 1
                unavailable.append(name)
            elif model_key and not prewarm.demo_cached(row, model_key, stride=stride):
                outcome = prewarm.analyze_one(
                    demo_id, stride=stride, job=job, index=i, total=total,
                    prefix="分析", progress_at=0.25,
                )
                if outcome == "ok":
                    built_ai += 1
                else:
                    skipped_ai += 1
            else:
                cached_ai += 1
            job.checkpoint()
        except jobs.JobControl:
            raise
        except _FATAL:
            raise
        except ModelUnavailable:
            # 模型 / GPU 不可用（没权重、或 context 已经烧了）：剩下的场一样跑不了，
            # 直接把这条人话交给任务，不演 N 遍"某某场失败"。
            raise
        except BaseException as exc:  # noqa: BLE001 - 一场失败不该停掉整批
            bad = True
            if len(errors) < 10:
                errors.append(f"{name} · AI 统计：{_one_line(exc)}")
            _log(f"{name} AI 统计失败：{_one_line(exc)}")

        if bad:
            failed += 1
        else:
            ok += 1

    parts = [f"{ok} 成功"]
    if failed:
        parts.append(f"{failed} 失败")
    if skipped:
        parts.append(f"{skipped} 跳过")
    if unavailable:
        parts.append(f"{len(unavailable)} 场 AI 不可用（不是 10 人）")
    job.set_step("完成：" + " / ".join(parts), 1.0)
    _log(
        f"一键分析结束：{' / '.join(parts)}；"
        f"传统 {built_trad} 新算 + {cached_trad} 已有，"
        f"图权 {built_control} 新算 + {cached_control} 已有，"
        f"AI {built_ai} 新算 + {cached_ai} 已有 + {skipped_ai} 跳过"
        + ("（没有权重，AI 未跑）" if not ai_ok else "")
    )
    return {
        "total": total,
        "ok": ok,
        "failed": failed,
        "skipped": skipped,
        "errors": errors,
        "trad_built": built_trad,
        "trad_cached": cached_trad,
        "map_control_built": built_control,
        "map_control_cached": cached_control,
        "ai_built": built_ai,
        "ai_cached": cached_ai,
        "ai_skipped": skipped_ai,
        #: 阵容不是 10 人、AI 不做的场（名字直接给人看）。
        "ai_unavailable": unavailable,
        #: 模型不可用时给界面的一句话（原因来自 `prewarm.model_status`）；可用时 None。
        "ai_off": None if ai_ok else (reason or "AI 模型不可用"),
    }
