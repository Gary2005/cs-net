#!/usr/bin/env python3
"""
库页面「AI 分析」按钮的数据层：缓存判定、排队、以及入库后的自动分析。

这里**不加载权重、不跑模型**：`prewarm.model_status` 和 `prewarm._predict_demo`
被替换成假的，其余全是真实代码 —— 队列、去重、缓存是否齐全的判定、HTTP 路由。
那三件事才是容易悄悄出错的地方（少写一个回合文件就会永远重算，判太松又会把
没算过的 Demo 标成已缓存）。

Run:  python app/tests/test_ai_prewarm.py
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

#: 假的模型指纹 / 假的分析函数记录下来的 demo id。
MODEL = "testmodel"
CALLS: list[int] = []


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
    """停掉两条后台队列：每个测试用的都是新的临时库，别让上一组的活带过来。"""
    from app.ai import prewarm, queue as ai_queue

    prewarm.manager.stop()
    ai_queue.manager.stop()


def make_demo(tmp: Path, name: str, *, rounds: int = 2,
              csz_bytes: bytes = b"x" * 64) -> tuple[int, Path]:
    """一行"已提取"的库记录 + 一份假的 .csz（内容不需要真能解码）。"""
    csz = config.CSZ_DIR / f"{Path(name).stem}.csz"
    csz.write_bytes(csz_bytes + name.encode("utf-8"))
    demo_id = db.upsert_demo(
        str(tmp / name),
        filename=name, file_size=128, status=db.STATUS_READY,
        source="5E", map_name="de_mirage", total_rounds=rounds,
        csz_path=str(csz),
    )
    return demo_id, csz


def write_cache(csz: Path, rounds: int, *, model: str = MODEL, stride: int = 16,
                match_version: int | None = None,
                round_version: int | None = None) -> None:
    """写出"这一场已经分析完"的全套缓存，用来构造已缓存状态。"""
    from app.ai import cache

    demo = cache.demo_key(csz, {})
    for i in range(rounds):
        cache.write_round_cache(
            cache.cache_path(demo, model, stride, i),
            {"version": round_version or cache.CACHE_VERSION, "ok": True, "round": i},
        )
    cache.write_match_cache(
        cache.match_cache_path(demo, model, stride),
        {"ok": True, "version": match_version or cache.MATCH_VERSION,
         "round_version": round_version or cache.CACHE_VERSION,
         "rounds_total": rounds, "players": []},
    )


@contextlib.contextmanager
def fake_models(ok: bool = True):
    """把 ``prewarm.model_status`` 换成"权重都在"或"权重缺失"。"""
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
def fake_analysis(ok: bool = True):
    """把真正的推理换成"写缓存 + 记一笔"。"""
    from app.ai import cache, prewarm

    saved = prewarm._predict_demo
    CALLS.clear()

    def fake(demo_id, csz, stride, progress=None):
        if not ok:
            raise RuntimeError("假装推理失败")
        if progress:
            progress(0.5, "假装推理…")
        row = db.get_demo(demo_id) or {}
        rounds = int(row.get("total_rounds") or 0)
        write_cache(csz, rounds, stride=stride)
        CALLS.append(int(demo_id))
        return {"demo_id": int(demo_id), "rounds": rounds, "errors": 0}

    prewarm._predict_demo = fake
    try:
        yield
    finally:
        prewarm._predict_demo = saved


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
# 缓存布局：路径 / 版本只有一份
# ═══════════════════════════════════════════════════════════════════════════


def test_cache_layout() -> None:
    from app.ai import cache, service, stats

    eq("版本号从 cache 出来（service 只是 re-export）",
       service.CACHE_VERSION, cache.CACHE_VERSION)
    eq("默认 stride 从 cache 出来", service.DEFAULT_STRIDE, cache.DEFAULT_STRIDE)
    eq("汇总版本从 cache 出来", stats.MATCH_VERSION, cache.MATCH_VERSION)
    eq("回合缓存路径两份实现一致",
       str(service.cache_path("d", "m", 16, 3)),
       str(cache.cache_path("d", "m", 16, 3)))
    eq("汇总缓存路径两份实现一致",
       str(stats.match_cache_path("d", "m", 16)),
       str(cache.match_cache_path("d", "m", 16)))
    check("缓存根指向 app/data/ai", str(cache.cache_root()).endswith(str(Path("ai"))),
          str(cache.cache_root()))

    with scratch() as tmp:
        path = cache.cache_path("d", "m", 16, 3, root=tmp)
        payload = {"version": cache.CACHE_VERSION, "ok": True, "round": 3}
        cache.write_round_cache(path, payload)
        check("回合载荷能写能读", bool(cache.read_round_cache(path)))
        cache.write_round_cache(path, dict(payload, version=cache.CACHE_VERSION + 1))
        eq("版本不对 → 当作没缓存", cache.read_round_cache(path), None)

        match = cache.match_cache_path("d", "m", 16, root=tmp)
        cache.write_match_cache(match, {"ok": True, "version": cache.MATCH_VERSION,
                                        "round_version": cache.CACHE_VERSION})
        check("汇总能写能读",
              bool(cache.read_match_cache(match, round_version=cache.CACHE_VERSION)))
        eq("回合版本不对 → 汇总不认",
           cache.read_match_cache(match, round_version=cache.CACHE_VERSION + 1), None)


def test_cache_discard() -> None:
    """删掉库记录时，那场的 AI 缓存目录一起走（否则磁盘上只增不减）。"""
    from app import ingest
    from app.ai import cache

    with scratch_env() as tmp:
        demo_id, csz = make_demo(tmp, "a.dem", rounds=2)
        write_cache(csz, 2)
        target = cache.cache_root() / cache.demo_key(csz, {})
        check("缓存目录建好了", target.is_dir(), str(target))

        eq("还有库记录指着 → 不动 .csz",
           ingest.delete_csz_if_unreferenced(str(csz)), False)
        check("缓存当然也还在", target.is_dir())

        db.delete_demo(demo_id)
        eq("没有记录指着 → 删掉 .csz",
           ingest.delete_csz_if_unreferenced(str(csz)), True)
        check(".csz 没了", not csz.exists())
        check("AI 缓存目录一起清掉", not target.exists())


# ═══════════════════════════════════════════════════════════════════════════
# "还有几场没缓存"
# ═══════════════════════════════════════════════════════════════════════════


def test_status_and_pending() -> None:
    from app.ai import prewarm

    with scratch_env() as tmp, fake_models():
        a, csz_a = make_demo(tmp, "a.dem", rounds=2)
        b, csz_b = make_demo(tmp, "b.dem", rounds=3)

        st = prewarm.status()
        eq("库里两场", st["total"], 2)
        eq("都还没缓存", st["pending"], 2)
        eq("缓存数 0", st["cached"], 0)
        check("模型可用", st["ok"] is True)
        check("没有批量任务", st["job"] is None)
        eq("stride 用默认值", st["stride"], 16)

        write_cache(csz_a, 2)
        eq("分析完一场 → pending 少一个", prewarm.status()["pending"], 1)
        eq("相等地，cached 多一个", prewarm.status()["cached"], 1)

        # 缺一个回合文件 = 没分析完：Replay 点进去那一回合还得现算。
        from app.ai import cache

        demo = cache.demo_key(csz_a, {})
        cache.cache_path(demo, MODEL, 16, 1).unlink()
        eq("少一个回合文件 → 又算没缓存", prewarm.status()["pending"], 2)

        write_cache(csz_a, 2)
        eq("补齐之后又算齐了", prewarm.status()["pending"], 1)

        # 汇总版本换代（改了 payload 口径）时，旧汇总不算数。
        from app.ai import cache

        write_cache(csz_b, 3, round_version=cache.CACHE_VERSION - 1)
        eq("回合版本对不上的汇总不算缓存", prewarm.status()["pending"], 1)
        eq("… 缺的就是 b",
           [int(r["id"]) for r in prewarm.pending_rows()], [b])
        eq("pending_rows 和 status 口径一致",
           len(prewarm.pending_rows()), prewarm.status()["pending"])

        write_cache(csz_b, 3)
        eq("版本对上了 → 全齐", prewarm.status()["pending"], 0)
        eq("b 也不在待分析里了", [int(r["id"]) for r in prewarm.pending_rows()], [])

    with scratch_env() as tmp, fake_models(ok=False):
        make_demo(tmp, "a.dem")
        st = prewarm.status()
        check("没权重 → ok False", st["ok"] is False)
        eq("没权重 → 全部算没缓存", st["pending"], 1)
        check("带上原因", "没有权重" in (st["reason"] or ""), str(st["reason"]))


# ═══════════════════════════════════════════════════════════════════════════
# 真正跑一场的那段（解码 → 整场预测 → 写汇总）
# ═══════════════════════════════════════════════════════════════════════════


def test_predict_demo_wiring() -> None:
    """`_predict_demo` 的顺序和它的失败守卫。

    这里不加载真权重：`codec.load` / `Predictor` / `predict_match` 都换成假的，
    但**函数本身**是真代码 —— 它决定了"模型加载失败时绝不能写汇总缓存"，写进去
    这一场就会被永久标成分析过（换好权重也不会再算）。
    """
    from types import SimpleNamespace

    from app import ingest
    from app.ai import cache, prewarm, service, stats as stats_mod
    from app.ai.models import ModelUnavailable

    with scratch_env() as tmp:
        demo_id, csz = make_demo(tmp, "a.dem", rounds=2)
        events: list = []
        fake_data = {"meta": {"map": "de_mirage"},
                     "rounds": [{"ticks": [1]}, {"ticks": [1]}]}

        class FakePredictor:
            model_key = MODEL

            def bundle(self, progress=None):
                events.append("bundle")
                return object()

        def fake_predict_match(data, csz_path=None, *, stride=None, refresh=False,
                               progress=None):
            events.append(("predict", stride, refresh, data is fake_data))
            if progress:
                progress(0.5, "半场")
            return {"ok": True, "version": cache.MATCH_VERSION,
                    "round_version": cache.CACHE_VERSION, "rounds_total": 2,
                    "players": [], "errors": []}

        saved = (ingest._demo_extract, service.Predictor.instance,
                 stats_mod.predict_match)
        ingest._demo_extract = lambda: (
            SimpleNamespace(load=lambda p: fake_data), None)
        service.Predictor.instance = classmethod(lambda cls: FakePredictor())
        stats_mod.predict_match = fake_predict_match
        try:
            said: list = []
            out = prewarm._predict_demo(
                demo_id, csz, 16, lambda frac, msg: said.append((frac, msg)))
            eq("先加载模型，再整场预测", events[:2], ["bundle", ("predict", 16, False, True)])
            eq("进度原样转出去", said, [(0.5, "半场")])
            eq("返回这一场算了几回合", out["rounds"], 2)
            eq("没有回合出错", out["errors"], 0)

            path = cache.match_cache_path(cache.demo_key(csz, {}), MODEL, 16)
            check("汇总缓存写到了该在的地方", path.is_file(), str(path))
            check("写进去的汇总能读回来",
                  bool(cache.read_match_cache(path,
                                              round_version=cache.CACHE_VERSION)))
        finally:
            ingest._demo_extract, service.Predictor.instance, \
                stats_mod.predict_match = saved

        print("\nmodel load failure must not poison the cache")
        match = cache.match_cache_path(cache.demo_key(csz, {}), MODEL, 16)
        match.unlink()

        class UnavailablePredictor:
            model_key = MODEL

            def bundle(self, progress=None):
                raise ModelUnavailable("没有权重")

        saved = (ingest._demo_extract, service.Predictor.instance,
                 stats_mod.predict_match)
        ingest._demo_extract = lambda: (
            SimpleNamespace(load=lambda p: fake_data), None)
        service.Predictor.instance = classmethod(lambda cls: UnavailablePredictor())
        stats_mod.predict_match = fake_predict_match
        try:
            try:
                prewarm._predict_demo(demo_id, csz, 16)
                check("模型不可用 → 抛出去", False)
            except ModelUnavailable:
                check("模型不可用 → 抛出去", True)
            check("而且一个字节的汇总缓存都没写", not match.is_file(), str(match))
        finally:
            ingest._demo_extract, service.Predictor.instance, \
                stats_mod.predict_match = saved


# ═══════════════════════════════════════════════════════════════════════════
# 批量排队
# ═══════════════════════════════════════════════════════════════════════════


def test_queue_batch() -> None:
    from app.ai import prewarm

    with scratch_env() as tmp, fake_models(), fake_analysis():
        a, csz_a = make_demo(tmp, "a.dem", rounds=2)
        b, _ = make_demo(tmp, "b.dem", rounds=2)
        c, csz_c = make_demo(tmp, "c.dem", rounds=2)
        write_cache(csz_a, 2)                     # a 已经算过

        r = prewarm.queue_batch()
        check("排出一个批量任务", bool(r["job_id"]), str(r))
        eq("只排没缓存的那两场", r["queued"], 2)
        eq("pending 也报对了", r["pending"], 2)
        check("不是 already", r["already"] is False)

        job = wait_job(prewarm.manager, r["job_id"])
        check("批量任务跑完了", job is not None and job.state == "done",
              str(job.state if job else None))
        eq("两场都成功", job.result["ok"], 2)
        eq("没有失败", job.result["failed"], 0)
        eq("按顺序各算一次", sorted(CALLS), sorted([b, c]))
        eq("已经缓存过的那场没有重算", a in CALLS, False)
        check("结果里带总数", job.result["total"] == 2, str(job.result))

        eq("全齐了 → pending 0", prewarm.status()["pending"], 0)
        r2 = prewarm.queue_batch()
        eq("没有可做的活 → 不排队", r2["job_id"], None)
        eq("queued 0", r2["queued"], 0)


def test_queue_batch_dedupes() -> None:
    """连点两下：第二个请求跟着看第一个任务，不排第二份。"""
    from app.ai import prewarm

    with scratch_env() as tmp, fake_models(), fake_analysis():
        make_demo(tmp, "a.dem")

        # 让第一场的分析停住，好观察"正在跑"时再点一次。
        saved = prewarm._predict_demo
        release = threading.Event()

        def slow(demo_id, csz, stride, progress=None):
            release.wait(timeout=10.0)
            return saved(demo_id, csz, stride, progress)

        prewarm._predict_demo = slow
        first = None
        try:
            first = prewarm.queue_batch()
            second = prewarm.queue_batch()
            check("第二个请求认领同一个任务", second["already"] is True)
            eq("job_id 是同一个", second["job_id"], first["job_id"])
            check("正在跑的那条在列表里",
                  any(j["kind"] == prewarm.KIND
                      for j in prewarm.manager.list(active_only=True)))
        finally:
            release.set()
            if first is not None:
                wait_job(prewarm.manager, first["job_id"])
            prewarm._predict_demo = saved


# ═══════════════════════════════════════════════════════════════════════════
# 入库后自动分析（单个 Demo）
# ═══════════════════════════════════════════════════════════════════════════


def test_queue_demo() -> None:
    from app.ai import prewarm
    from app.ai import queue as ai_queue

    with scratch_env() as tmp, fake_models(), fake_analysis():
        demo_id, _ = make_demo(tmp, "a.dem")

        job_id = prewarm.queue_demo(demo_id)
        check("入库后能排上一场", bool(job_id), str(job_id))
        job = wait_job(ai_queue.manager, job_id)
        check("这一场跑完了", job is not None and job.state == "done",
              str(job.state if job else None))
        eq("缓存写好了", prewarm.status()["pending"], 0)
        eq("再排一次 → 已经有缓存，不再排", prewarm.queue_demo(demo_id), None)

    with scratch_env() as tmp, fake_models(), fake_analysis(ok=False):
        demo_id, _ = make_demo(tmp, "b.dem")
        job_id = prewarm.queue_demo(demo_id)
        job = wait_job(ai_queue.manager, job_id)
        check("推理失败 → 任务报 error", job is not None and job.state == "error",
              str(job.state if job else None))
        eq("失败不写汇总 → 还是待分析", prewarm.status()["pending"], 1)

    with scratch_env() as tmp, fake_models(ok=False):
        demo_id, _ = make_demo(tmp, "c.dem")
        eq("没有权重 → 安静跳过", prewarm.queue_demo(demo_id), None)


def test_auto_ai_hook() -> None:
    """`run_extraction` 末尾那一行：设置开了才排，出什么错都不能拖垮提取。"""
    from app import ingest
    from app.ai import prewarm

    check("默认是开的", config.DEFAULTS.get("auto_ai") is True)

    with scratch_env() as tmp:
        cfg_on = config.Config(path=tmp / "config.json")
        cfg_off = config.Config(path=tmp / "config.json")
        cfg_off.update({"auto_ai": False})

        calls: list[int] = []
        saved = prewarm.queue_demo
        prewarm.queue_demo = lambda demo_id: (calls.append(int(demo_id)) or "job-1")
        try:
            eq("开着 → 排一个", ingest._queue_auto_ai(7, None, cfg_on), "job-1")
            eq("传下去的 demo id", calls, [7])
            eq("关掉 → 不排", ingest._queue_auto_ai(8, None, cfg_off), None)
            eq("关掉时连问都没问", calls, [7])

            class Boom:
                step = None

                def set_step(self, step, progress=None):
                    self.step = (step, progress)

            job = Boom()
            eq("排上了就把进度写成'已排队'", ingest._queue_auto_ai(9, job, cfg_on), "job-1")
            check("进度文案", job.step is not None and "已排队" in job.step[0],
                  str(job.step))

            def explode(demo_id):
                raise RuntimeError("AI 队列炸了")

            prewarm.queue_demo = explode
            eq("AI 那边出错 → 吞掉，提取照常完成",
               ingest._queue_auto_ai(10, None, cfg_on), None)
        finally:
            prewarm.queue_demo = saved


# ═══════════════════════════════════════════════════════════════════════════
# HTTP 路由
# ═══════════════════════════════════════════════════════════════════════════


def test_routes() -> None:
    from flask import Flask

    from app.ai import prewarm
    from app.api import bp as library_bp

    with scratch_env() as tmp, fake_models(ok=False):
        app = Flask(__name__)
        app.register_blueprint(library_bp)
        client = app.test_client()
        make_demo(tmp, "a.dem")

        r = client.get("/api/library/ai")
        eq("状态 → 200", r.status_code, 200)
        body = r.get_json()
        eq("没权重时 ok=False", body["ok"], False)
        eq("… 并且都算没缓存", body["pending"], 1)

        r = client.post("/api/library/ai/prewarm")
        eq("没权重时不让排 → 503", r.status_code, 503)
        eq("… 带上 kind=models", r.get_json().get("kind"), "models")

    with scratch_env() as tmp, fake_models(), fake_analysis():
        app = Flask(__name__)
        app.register_blueprint(library_bp)
        client = app.test_client()
        demo_id, _ = make_demo(tmp, "a.dem", rounds=2)

        r = client.post("/api/library/ai/prewarm")
        eq("排上了 → 200", r.status_code, 200)
        body = r.get_json()
        eq("说清楚排了几场", body["queued"], 1)
        job = wait_job(prewarm.manager, body["job_id"])
        check("批量任务完成", job is not None and job.state == "done",
              str(job.state if job else None))

        body = client.get("/api/library/ai").get_json()
        eq("之后没有待分析的", body["pending"], 0)
        eq("缓存的算一场", body["cached"], 1)

        r = client.post("/api/library/ai/prewarm")
        eq("全齐了就 no-op", r.status_code, 200)
        eq("… 不排任务", r.get_json()["job_id"], None)

        print("\nsettings round-trip")
        r = client.put("/api/library/config", json={"auto_ai": False})
        eq("设置里能关掉", r.status_code, 200)
        eq("存下来了", config.Config().get("auto_ai"), False)
        check("响应里带着新值", r.get_json().get("auto_ai") is False)

        print("\nthe batch job shows up in the task drawer")
        from app import api

        queues = dict(api._job_queues())
        check("三个队列都列上了", set(queues) == {"extract", "ai", "ai-batch"},
              str(sorted(queues)))
        check("批量控制器就是 prewarm 的 manager",
              queues["ai-batch"] is prewarm.manager)


def main() -> int:
    print("AI 预分析（一键补齐缓存）单元测试")
    for name, fn in [
        ("cache layout", test_cache_layout),
        ("cache discard", test_cache_discard),
        ("status / pending", test_status_and_pending),
        ("predict demo wiring", test_predict_demo_wiring),
        ("queue batch", test_queue_batch),
        ("queue batch dedupes", test_queue_batch_dedupes),
        ("queue demo", test_queue_demo),
        ("auto_ai hook", test_auto_ai_hook),
        ("routes", test_routes),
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
