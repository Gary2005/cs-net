#!/usr/bin/env python3
"""
打开库之后的后台预热（`app/preload.py`）。

这里验的是"预热这件事本身"：只排一次、跑在后台、失败不炸、关不掉的时候真的
不导。真正要提前装进来的那两个模块（torch / vergil 级的东西）在测试里换成临时
假模块，否则每跑一次测试都要等 4 GB 的 CUDA 运行库。

另外三条是**防回归**的文本检查：库页面打开时要触发预热、预热清单里要有
`app.ai.service`、`app/stats_api.py` 里不许再出现顶层的 `from .ai import service`
（那就是当初让"读 12 个缓存"变成"等 CUDA 装完"的那一行）。

Run:  python app/tests/test_preload.py
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

from app import config, db, preload  # noqa: E402

_passed = 0
_failed: list[str] = []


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
    """临时库目录：路径常量全指过去，`library_ready()` 因此为真。"""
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
            for k, v in saved.items():
                setattr(config, k, v)


@contextlib.contextmanager
def fake_runtime(tmp: Path, *, body: str = "MARK.write_text('x')\n"):
    """把预热的模块清单换成一个马上就能跑完的临时模块。"""
    name = f"preload_probe_{uuid.uuid4().hex[:8]}"
    (tmp / f"{name}.py").write_text(body, encoding="utf-8")
    marker = tmp / f"{name}.marker"
    module = (f"from pathlib import Path\nMARK = Path(r'{marker}')\n" + body)
    (tmp / f"{name}.py").write_text(module, encoding="utf-8")

    saved_modules = preload._MODULES
    saved_path = list(sys.path)
    # 测试跑在 `run_all.ps1` 里时整个进程是被关掉预热的；这里临时打开。
    saved_disable = os.environ.pop(preload.DISABLE_ENV, None)
    preload._MODULES = (name,)
    preload.reset()
    sys.path.insert(0, str(tmp))
    try:
        yield marker, name
    finally:
        sys.path[:] = saved_path
        sys.modules.pop(name, None)
        preload._MODULES = saved_modules
        preload.wait(10)
        preload.reset()
        if saved_disable is not None:
            os.environ[preload.DISABLE_ENV] = saved_disable


def test_background() -> None:
    print("\n后台预热：只排一次、跑在后台、装好了才 ready")
    with scratch() as tmp, fake_runtime(tmp) as (marker, name):
        before = time.perf_counter()
        started = preload.start(delay=0)
        warm = (time.perf_counter() - before) * 1000
        check("start() 立刻返回", warm < 2000, f"{warm:.0f} ms")
        check("start() 说排上了", started is True)
        check("回来时状态是 loading 或 ready", preload.state() in ("loading", "ready"),
              preload.state())
        check("等它做完", preload.wait(10), preload.state())
        eq("状态变 ready", preload.state(), "ready")
        check("模块真的被导进来了", name in sys.modules, str(list(sys.modules)[-3:]))
        check("模块代码真的执行了", marker.is_file())
        check("记下了耗时", preload.elapsed_ms() >= 0.0, str(preload.elapsed_ms()))

        check("再排一次不排（幂等）", preload.start(delay=0) is False)
        time.sleep(0.05)
        eq("没有导第二遍", len(marker.read_text(encoding="utf-8").splitlines()), 1)


def test_failure() -> None:
    print("\n预热失败：只记日志，不抛异常、不重试")
    with scratch() as tmp, fake_runtime(
            tmp, body="raise RuntimeError('boom')\n") as (_marker, _name):
        preload.start(delay=0)
        check("失败了也能等到结束", preload.wait(10) in (False, True))
        eq("状态变 failed", preload.state(), "failed")
        check("错误信息带原因", "boom" in (preload.error() or ""), str(preload.error()))
        check("失败后不再重排", preload.start(delay=0) is False)


def test_disable() -> None:
    print("\n关掉预热（测试 / 嵌入式）")
    saved = os.environ.get(preload.DISABLE_ENV)
    os.environ[preload.DISABLE_ENV] = "1"
    try:
        preload.reset()
        check("置了环境变量就不排", preload.start(delay=0) is False)
        eq("状态还是 idle", preload.state(), "idle")
        check("通知也就没线程可等", preload.wait(0.1) is False)
    finally:
        if saved is None:
            os.environ.pop(preload.DISABLE_ENV, None)
        else:
            os.environ[preload.DISABLE_ENV] = saved


def test_library_page() -> None:
    print("\n打开库页面 → 后台开始预热")
    with scratch_env() as tmp, fake_runtime(tmp) as (marker, name):
        from app.server import create_app

        app = create_app(start_background=False)
        client = app.test_client()
        r = client.get("/library")
        eq("库页面 200", r.status_code, 200)
        check("页面一打开就排上了预热",
              preload.state() in ("loading", "ready"), preload.state())
        check("预热跑完了", preload.wait(10), preload.state())
        check("假运行时装进进程了", name in sys.modules and marker.is_file())


def test_sources() -> None:
    print("\n接线上不能退回去（源码约定）")
    root = _ROOT
    server = (root / "app" / "server.py").read_text(encoding="utf-8")
    library_api = (root / "app" / "library_api.py").read_text(encoding="utf-8")
    stats_api = (root / "app" / "stats_api.py").read_text(encoding="utf-8")
    preload_src = (root / "app" / "preload.py").read_text(encoding="utf-8")

    check("库页面会触发预热", "preload.start()" in server)
    check("打开库的接口也会触发预热", "preload.start()" in library_api)
    check("预热清单里有推理栈", '"app.ai.service"' in preload_src)
    # 这一行曾经让"读 12 个缓存"变成"先等 CUDA 装完"。
    check("玩家统计端点不再顶层 import service",
          "from .ai import service" not in stats_api)
    check("缓存命中路径拿指纹不用 service", "prewarm.model_status()" in stats_api)
    check("缓存命中路径不 import torch", "from .ai import service" not in stats_api)


def main() -> int:
    print("后台预热（app/preload.py）")
    test_background()
    test_failure()
    test_disable()
    test_library_page()
    test_sources()

    print()
    if _failed:
        print(f"{_passed} passed, {len(_failed)} failed")
        for name in _failed:
            print(f"  - {name}")
        return 1
    print(f"{_passed} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
