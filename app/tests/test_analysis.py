#!/usr/bin/env python3
"""
玩家页「一键分析」的数据层：传统 + AI 两份缓存怎么判、怎么排、怎么跳。

这里**不加载权重、不跑模型、也不解码真的 `.csz`**：`prewarm.model_status` /
`prewarm._predict_demo` / `stats_api.demo_trad_stats` 都换成假的，其余是真实的
代码 —— 控制器、排队去重、"已经缓存就跳过"、"传统统计失败不拖住 AI"、没有
权重时只补传统统计，以及两条 HTTP 路由。这些才是容易悄悄出错的地方。

Run:  python app/tests/test_analysis.py
"""

from __future__ import annotations

import contextlib
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

from app import config, db  # noqa: E402

_passed = 0
_failed: list[str] = []

#: 假的模型指纹 / 假的分析函数记录下来的东西。
MODEL = "testmodel"
AI_CALLS: list[int] = []
TRAD_CALLS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  \u2713 {name}")
    else:
        _failed.append(name)
        print(f"  \u2717 {name}" + (f"\n      {detail}" if detail else ""))


def eq(name: str, got, want) -> None:
    check(name, got == want, f"got {got!r}, want {want!r}")


@contextlib.contextmanager
def scratch():
    base = _ROOT / ".build" / "test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    d = base / uuid.uuid4().hex[:12]
    d.mkdir()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def scratch_env():
    """Scratch dir + every config path pointed into it + a clean library."""
    saved = {k: getattr(config, k) for k in
             ("DATA_DIR", "CONFIG_PATH", "LIBRARY_DB", "CSZ_DIR", "THUMB_DIR",
              "AVATAR_DIR")}
    with scratch() as tmp:
        config.DATA_DIR = tmp
        config.CONFIG_PATH = tmp / "config.json"
        config.LIBRARY_DB = tmp / "library.db"
        config.CSZ_DIR = tmp / "csz"
        config.THUMB_DIR = tmp / "thumbs"
        config.AVATAR_DIR = tmp / "avatars"
        for d in (config.CSZ_DIR, config.THUMB_DIR, config.AVATAR_DIR):
            d.mkdir(parents=True, exist_ok=True)
        db.init_db()
        try:
            yield tmp
        finally:
            _stop_queues()
            for k, v in saved.items():
                setattr(config, k, v)


def _stop_queues() -> None:
    """停掉两条后台队列：每个测试用新的临时库，别让上一组的活带过来。"""
    from app import analysis
    from app.ai import queue as ai_queue

    analysis.manager.stop()
    ai_queue.manager.stop()


def make_demo(tmp: Path, name: str, *, rounds: int = 2) -> tuple[int, Path]:
    """一行"已提取"的库记录 + 一份假的 .csz（内容不需要真能解码）。"""
    csz = config.CSZ_DIR / f"{Path(name).stem}.csz"
    csz.write_bytes(b"x" * 64 + name.encode("utf-8"))
    demo_id = db.upsert_demo(
        str(tmp / name),
        filename=name, file_size=128, status=db.STATUS_READY,
        source="5E", map_name="de_mirage", total_rounds=rounds,
        csz_path=str(csz),
    )
    return demo_id, csz


def write_ai_cache(csz: Path, rounds: int, *, model: str = MODEL,
                   stride: int = 16) -> None:
    """写出"这一场已经跑过 AI"的全套缓存（回合载荷 + 比赛级汇总）。"""
    from app.ai import cache

    demo = cache.demo_key(csz, {})
    for i in range(rounds):
        cache.write_round_cache(
            cache.cache_path(demo, model, stride, i),
            {"version": cache.CACHE_VERSION, "ok": True, "round": i},
        )
    cache.write_match_cache(
        cache.match_cache_path(demo, model, stride),
        {"ok": True, "version": cache.MATCH_VERSION,
         "round_version": cache.CACHE_VERSION,
         "rounds_total": rounds, "players": []},
    )


def write_trad_cache(csz: Path, *, version: int | None = None) -> None:
    """写出"这一场已经算过传统统计"的缓存文件。"""
    from app import stats_api

    stats_api._write(stats_api.trad_cache_path(csz), {
        "ok": True, "version": version or stats_api.TRAD_VERSION,
        "demo": "", "players": [],
    })


def write_map_control_cache(csz: Path, rounds: int, *,
                            map_name: str = "de_mirage") -> None:
    """写出“这场已有图权缓存”的轻量占位文件。

    分析控制器只查 ``.sv.npz`` 的头部（basis / 回合数），并不读位图本体。
    真要算图权时另有 :mod:`scripts.training_data.map_control` 的测试，不在这里
    搬 1189 个体素 × 4000 帧。
    """
    import numpy as np

    from app import map_control

    b = map_control.basis(map_name)
    path = map_control.round_path(csz, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(rounds):
        np.savez(
            map_control.round_path(csz, i),
            basis=np.asarray(b), map_name=np.asarray(map_name),
            n_frames=np.int64(1), round_id=np.int64(i),
            sv=np.zeros((1, 1), dtype=np.uint16),
        )


@contextlib.contextmanager
def fake_models(ok: bool = True):
    from app.ai import prewarm

    saved = prewarm.model_status
    prewarm.model_status = lambda: (
        (True, None, MODEL) if ok else (False, "没有权重", None)
    )
    try:
        yield
    finally:
        prewarm.model_status = saved


@contextlib.contextmanager
def fake_ai(ok: bool = True):
    """把真正的推理换成"写缓存 + 记一笔"。"""
    from app.ai import prewarm

    saved = prewarm._predict_demo
    AI_CALLS.clear()

    def fake(demo_id, csz, stride, progress=None):
        if not ok:
            raise RuntimeError("假装推理失败")
        if progress:
            progress(0.5, "假装推理…")
        row = db.get_demo(demo_id) or {}
        rounds = int(row.get("total_rounds") or 0)
        write_ai_cache(csz, rounds, stride=stride)
        AI_CALLS.append(int(demo_id))
        return {"demo_id": int(demo_id), "rounds": rounds, "errors": 0}

    prewarm._predict_demo = fake
    try:
        yield
    finally:
        prewarm._predict_demo = saved


@contextlib.contextmanager
def fake_trad(fail: tuple[str, ...] = ()):
    """把"解码 + build_stats"换成"写缓存 + 记一笔"；``fail`` 里的文件名抛错。"""
    from app import stats_api

    saved = stats_api.demo_trad_stats
    TRAD_CALLS.clear()

    def fake(csz_path, *, refresh=False, progress=None, demo_id=None):
        name = Path(csz_path).name
        TRAD_CALLS.append(name)
        if name in fail:
            raise RuntimeError("假装解码失败")
        write_trad_cache(Path(csz_path))
        return {"ok": True, "version": stats_api.TRAD_VERSION, "players": []}

    stats_api.demo_trad_stats = fake
    try:
        yield
    finally:
        stats_api.demo_trad_stats = saved


def wait_job(manager, job_id: str, timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = manager.get(job_id)
        if job is None:
            return None
        if job.state in ("done", "error", "cancelled"):
            return job
        time.sleep(0.05)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# 缓存判定：两份都要齐，版本对不上就当没有
# ═══════════════════════════════════════════════════════════════════════════


def test_cache_helpers() -> None:
    from app import stats_api

    with scratch_env() as tmp:
        _demo_id, csz = make_demo(tmp, "a.dem")

        check("还没算 → trad_cached False", stats_api.trad_cached(csz) is False)
        eq("没有路径 → False", stats_api.trad_cached(None), False)

        write_trad_cache(csz)
        check("算完 → trad_cached True", stats_api.trad_cached(csz) is True)

        write_trad_cache(csz, version=stats_api.TRAD_VERSION - 1)
        check("版本对不上 → 当没算过", stats_api.trad_cached(csz) is False)

        write_trad_cache(csz)
        check("版本对上 → 又算有缓存", stats_api.trad_cached(csz) is True)
        check("两个键和 AI 缓存同一套",
              stats_api.trad_cache_path(csz).name
              == f"{stats_api._demo_key(csz)}.json",
              str(stats_api.trad_cache_path(csz)))


# ═══════════════════════════════════════════════════════════════════════════
# "还差几场"
# ═══════════════════════════════════════════════════════════════════════════


def test_status() -> None:
    from app import analysis

    with scratch_env() as tmp, fake_models():
        a, csz_a = make_demo(tmp, "a.dem", rounds=2)     # 两份都齐
        b, csz_b = make_demo(tmp, "b.dem", rounds=2)     # 只有 AI
        _c, _csz_c = make_demo(tmp, "c.dem", rounds=2)   # 两份都缺
        write_trad_cache(csz_a)
        write_ai_cache(csz_a, 2)
        write_ai_cache(csz_b, 2)
        write_map_control_cache(csz_a, 2)
        write_map_control_cache(csz_b, 2)

        st = analysis.status()
        eq("库里三场", st["total"], 3)
        eq("缺传统的两场", st["trad_pending"], 2)
        eq("缺 AI 的一场", st["ai_pending"], 1)
        eq("合起来还差两场", st["pending"], 2)
        eq("stride 用默认值", st["stride"], 16)
        check("模型可用", st["ai_ok"] is True)
        check("没有批量任务", st["job"] is None)
        eq("传统已缓存一场", st["trad_cached"], 1)
        eq("AI 已缓存两场", st["ai_cached"], 2)

        write_trad_cache(csz_b)
        eq("补上传统之后只剩一场缺 AI", analysis.status()["pending"], 1)
        eq("… 缺的是 c", analysis.status()["ai_pending"], 1)
        write_ai_cache(csz_a, 2)                         # 重复写：不该多算
        eq("重复写缓存不影响计数", analysis.status()["pending"], 1)

        # a 的 AI 缓存少一个回合文件 = 这场又算没分析完。
        from app.ai import cache

        demo = cache.demo_key(csz_a, {})
        cache.cache_path(demo, MODEL, 16, 1).unlink()
        eq("少一个回合文件 → 又缺 AI", analysis.status()["ai_pending"], 2)

        # 图权缓存也是「这一场分析完没有」的一部分：缺一场就算没完成。
        eq("还缺 c 一场图权", analysis.status()["map_control_pending"], 1)
        map_control_round = csz_a.with_suffix(".obs") / "r01.sv.npz"
        map_control_round.unlink()
        st = analysis.status()
        eq("再少一个图权回合 → 缺图权两场", st["map_control_pending"], 2)
        eq("… 仍算没分析完", st["pending"], 2)   # a 缺 AI+图权；c 还全缺

    with scratch_env() as tmp, fake_models(ok=False):
        _a, _csz = make_demo(tmp, "a.dem")
        st = analysis.status()
        check("没权重 → ai_ok False", st["ai_ok"] is False)
        check("带上原因", "没有权重" in (st["reason"] or ""), str(st["reason"]))
        eq("没权重时 AI 不计进待办", st["ai_pending"], 0)
        eq("… 只按传统统计算", st["pending"], 1)
        eq("AI 缓存数未知", st["ai_cached"], None)


# ═══════════════════════════════════════════════════════════════════════════
# 批量：两份都补，已有就跳
# ═══════════════════════════════════════════════════════════════════════════


def test_queue_batch() -> None:
    from app import analysis
    from app.ai import prewarm

    with scratch_env() as tmp, fake_models(), fake_ai(), fake_trad():
        a, csz_a = make_demo(tmp, "a.dem", rounds=2)     # 两份都齐
        b, csz_b = make_demo(tmp, "b.dem", rounds=2)     # 只有 AI
        c, csz_c = make_demo(tmp, "c.dem", rounds=2)     # 两份都缺
        write_trad_cache(csz_a)
        write_ai_cache(csz_a, 2)
        write_ai_cache(csz_b, 2)
        write_map_control_cache(csz_a, 2)
        write_map_control_cache(csz_b, 2)
        write_map_control_cache(csz_c, 2)

        r = analysis.queue_batch()
        check("排出一个任务", bool(r["job_id"]), str(r))
        eq("三场里排两场", r["queued"], 2)
        eq("pending 和排的一样多", r["pending"], 2)
        check("不是 already", r["already"] is False)

        job = wait_job(analysis.manager, r["job_id"])
        check("任务跑完了", job is not None and job.state == "done",
              str(job.state if job else None))
        eq("两场都成功", job.result["ok"], 2)
        eq("没有失败", job.result["failed"], 0)
        eq("缺传统的两场补了传统", job.result["trad_built"], 2)
        eq("只有 b 缺 AI", job.result["ai_built"], 1)
        eq("a 的 AI 没有重算", a in AI_CALLS, False)
        eq("AI 只跑了缺的那一场", sorted(AI_CALLS), [c])
        eq("传统跑了缺的两场", sorted(TRAD_CALLS), ["b.csz", "c.csz"])

        eq("全齐了 → pending 0", analysis.status()["pending"], 0)
        r2 = analysis.queue_batch()
        eq("没有可做的活 → 不排队", r2["job_id"], None)
        eq("queued 0", r2["queued"], 0)


def test_queue_batch_fills_map_control() -> None:
    """传统 + AI 都齐、只缺图权时仍要排进来；算完图权才算全部完成。"""
    from app import analysis, ingest, map_control

    class FakeCodec:
        def load(self, _path):
            return {}

    calls: list[str] = []
    saved_build = map_control.build_demo
    saved_extract = ingest._demo_extract

    def fake_build(csz, _data, progress=None):
        calls.append(str(csz))
        if progress:
            progress(0.5, "假图权")
        write_map_control_cache(Path(csz), 2)
        return {"rounds": 2, "built": 2, "cached": 0, "failed": []}

    with scratch_env() as tmp, fake_models(), fake_ai(), fake_trad():
        a, csz = make_demo(tmp, "a.dem", rounds=2)
        write_trad_cache(csz)
        write_ai_cache(csz, 2)
        try:
            map_control.build_demo = fake_build
            ingest._demo_extract = lambda: (FakeCodec(), None)
            st = analysis.status()
            eq("只缺图权也算没分析完", st["pending"], 1)
            eq("缺图权一场", st["map_control_pending"], 1)
            r = analysis.queue_batch()
            check("缺图权也能排进一键分析", bool(r["job_id"]), str(r))
            job = wait_job(analysis.manager, r["job_id"])
            check("任务完成", job is not None and job.state == "done",
                  str(job.state if job else None))
            eq("图权新算一场", job.result.get("map_control_built"), 1)
            eq("图权只算缺的那一场", calls, [str(csz)])
            eq("补完图权 pending 归零", analysis.status()["pending"], 0)
            eq("图权回合文件落盘", len(list(csz.with_suffix(".obs").glob("*.sv.npz"))), 2)
            check("这一场 AI 缓存没有被重算", a not in AI_CALLS, str(AI_CALLS))
        finally:
            map_control.build_demo = saved_build
            ingest._demo_extract = saved_extract


def test_trad_failure_does_not_block_ai() -> None:
    """传统统计坏了，这一场的 AI 照样要跑（它们互不依赖）。"""
    from app import analysis

    with scratch_env() as tmp, fake_models(), fake_ai(), fake_trad(fail=("a.csz",)):
        a, _csz = make_demo(tmp, "a.dem", rounds=2)

        job = wait_job(analysis.manager, analysis.queue_batch()["job_id"])
        check("任务本身没失败", job is not None and job.state == "done",
              str(job.state if job else None))
        eq("这一场算失败", job.result["failed"], 1)
        eq("但 AI 跑过了", sorted(AI_CALLS), [a])
        check("失败原因带上是哪一场、哪一半",
              "a.dem" in job.result["errors"][0]
              and "传统统计" in job.result["errors"][0],
              str(job.result["errors"]))
        eq("传统缓存没写成", analysis.status()["trad_pending"], 1)


def test_queue_batch_dedupes() -> None:
    """连点两下：第二个请求跟着看第一个任务，不排第二份。"""
    from app import analysis
    from app.ai import prewarm

    with scratch_env() as tmp, fake_models(), fake_ai(), fake_trad():
        make_demo(tmp, "a.dem")

        saved = prewarm._predict_demo
        release = threading.Event()

        def slow(demo_id, csz, stride, progress=None):
            release.wait(timeout=10.0)
            return saved(demo_id, csz, stride, progress)

        prewarm._predict_demo = slow
        first = None
        try:
            first = analysis.queue_batch()
            second = analysis.queue_batch()
            check("第二个请求认领同一个任务", second["already"] is True)
            eq("job_id 是同一个", second["job_id"], first["job_id"])
            check("正在跑的那条在列表里",
                  any(j["kind"] == analysis.KIND
                      for j in analysis.manager.list(active_only=True)))
            check("状态接口也看得到它",
                  (analysis.status()["job"] or {}).get("id") == first["job_id"])
        finally:
            release.set()
            if first is not None:
                wait_job(analysis.manager, first["job_id"])
            prewarm._predict_demo = saved


def test_no_models_trad_only() -> None:
    """没有权重：只补传统统计，并说清楚 AI 跳过了。"""
    from app import analysis

    with scratch_env() as tmp, fake_models(ok=False), fake_trad():
        _a, csz = make_demo(tmp, "a.dem")

        r = analysis.queue_batch()
        check("照样能排（传统统计不需要模型）", bool(r["job_id"]), str(r))
        eq("AI 标记为不可用", r["ai_ok"], False)

        job = wait_job(analysis.manager, r["job_id"])
        check("跑完了", job is not None and job.state == "done",
              str(job.state if job else None))
        eq("补了一场传统", job.result["trad_built"], 1)
        eq("AI 一场都没跑", job.result["ai_built"], 0)
        check("结果里写明 AI 没跑", bool(job.result["ai_off"]),
              str(job.result.get("ai_off")))
        check("传统缓存真的落盘了", analysis.status()["trad_pending"] == 0)


# ═══════════════════════════════════════════════════════════════════════════
# HTTP 路由
# ═══════════════════════════════════════════════════════════════════════════


def test_routes() -> None:
    from flask import Flask

    from app import analysis, api

    with scratch_env() as tmp, fake_models(), fake_ai(), fake_trad():
        app = Flask(__name__)
        app.register_blueprint(api.bp)
        client = app.test_client()
        _a, _csz = make_demo(tmp, "a.dem")
        write_map_control_cache(_csz, 2)

        r = client.get("/api/library/analysis")
        eq("状态 → 200", r.status_code, 200)
        body = r.get_json()
        eq("还差一场", body["pending"], 1)
        eq("… 缺传统一场", body["trad_pending"], 1)
        eq("… 缺 AI 一场", body["ai_pending"], 1)
        check("响应不缓存", r.headers.get("Cache-Control") == "no-store",
              str(r.headers.get("Cache-Control")))

        r = client.post("/api/library/analysis/prewarm")
        eq("排上了 → 200", r.status_code, 200)
        body = r.get_json()
        eq("说清楚排了几场", body["queued"], 1)
        job = wait_job(analysis.manager, body["job_id"])
        check("批量任务完成", job is not None and job.state == "done",
              str(job.state if job else None))

        body = client.get("/api/library/analysis").get_json()
        eq("之后没有待分析的", body["pending"], 0)

        r = client.post("/api/library/analysis/prewarm")
        eq("全齐了就 no-op", r.status_code, 200)
        eq("… 不排任务", r.get_json()["job_id"], None)

        # 两个页面共用这一批接口：旧的"只补 AI"入口已经删掉，别让它悄悄回来
        # 变成一个补了传统、另一个没补的两套实现。
        eq("旧的 /api/library/ai 已经没了",
           client.get("/api/library/ai").status_code, 404)

        print("\nthe job shows up in the task drawer")
        queues = dict(api._job_queues())
        check("队列里有 analysis", queues.get("analysis") is analysis.manager,
              str(sorted(queues)))
        check("没有第二个批量控制器", "ai-batch" not in queues, str(sorted(queues)))
        rows = client.get("/api/library/jobs").get_json()["jobs"]
        check("列表里能看到这条任务",
              any(j.get("kind") == analysis.KIND and j.get("queue") == "analysis"
                  for j in rows),
              str([(j.get("kind"), j.get("queue")) for j in rows]))
        check("按 id 也能查",
              client.get(f"/api/library/jobs/{job.id}").status_code == 200)


def test_cancel_batch_cascades_to_ai() -> None:
    """取消「一键分析」要停掉它正在等的内层 AI 任务，并标为 cancelled 而不是 error。"""
    from app import analysis
    from app.ai import prewarm
    from app.ai import queue as ai_queue

    with scratch_env() as tmp, fake_models(), fake_ai(), fake_trad():
        fast = prewarm._predict_demo
        attempts = [0]

        def slow(demo_id, csz, stride, progress=None):
            attempts[0] += 1
            for i in range(300):
                if progress:
                    progress(i / 300, f"slow {i}")
                time.sleep(0.002)
            return fast(demo_id, csz, stride, progress)

        prewarm._predict_demo = slow
        try:
            demo_id, csz = make_demo(tmp, "a.dem", rounds=2)
            write_trad_cache(csz)
            write_map_control_cache(csz, 2)
            r = analysis.queue_batch()
            check("batch queued", bool(r.get("job_id")), str(r))
            outer = analysis.manager.get(r["job_id"])

            inner = None
            deadline = time.time() + 8.0
            while time.time() < deadline:
                active = ai_queue.manager.list(active_only=True)
                if active:
                    inner = ai_queue.manager.get(active[0]["id"])
                    if inner is not None and inner.state == "running":
                        break
                time.sleep(0.01)
            check("inner AI job is running", inner is not None and inner.state == "running",
                  str(inner.state if inner else None))
            eq("the first AI attempt started", attempts[0], 1)

            analysis.manager.cancel(outer.id)
            check("outer cancel is accepted",
                  outer.state in ("cancelling", "cancelled"), outer.state)
            deadline = time.time() + 8.0
            while outer.state in ("queued", "running", "cancelling", "paused") \
                    and time.time() < deadline:
                time.sleep(0.02)
            eq("outer batch cancelled", outer.state, "cancelled")
            eq("cancel is not an error", outer.error, None)

            deadline = time.time() + 8.0
            while inner.state in ("queued", "running", "cancelling", "paused") \
                    and time.time() < deadline:
                time.sleep(0.02)
            eq("the inner AI job was cancelled too", inner.state, "cancelled")
            check("the cancellation stopped the inference",
                  attempts[0] == 1, str(attempts))
            check("cancelled batch wrote no AI cache",
                  not prewarm.demo_cached(db.get_demo(demo_id), MODEL, stride=16))
        finally:
            prewarm._predict_demo = fast
            for mgr in (analysis.manager, ai_queue.manager):
                for row in mgr.list(active_only=True):
                    try:
                        mgr.cancel(row["id"])
                    except Exception:
                        pass
            deadline = time.time() + 3.0
            while (analysis.manager.has_active() or ai_queue.manager.has_active()) \
                    and time.time() < deadline:
                time.sleep(0.02)


def main() -> int:
    print("玩家页一键分析（传统 + AI 缓存补齐）单元测试")
    for name, fn in [
        ("cache helpers", test_cache_helpers),
        ("status", test_status),
        ("queue batch", test_queue_batch),
        ("queue batch fills map control", test_queue_batch_fills_map_control),
        ("trad failure keeps ai", test_trad_failure_does_not_block_ai),
        ("queue batch dedupes", test_queue_batch_dedupes),
        ("no models -> trad only", test_no_models_trad_only),
        ("routes", test_routes),
        ("cancel batch cascades to ai", test_cancel_batch_cascades_to_ai),
    ]:
        print(f"\n[{name}]")
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback

            _failed.append(f"{name} raised {type(exc).__name__}")
            print(f"  \u2717 {name} raised {type(exc).__name__}: {exc}")
            traceback.print_exc()

    print(f"\n{_passed} passed, {len(_failed)} failed")
    for name in _failed:
        print(f"  FAILED: {name}")
    return 0 if not _failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
