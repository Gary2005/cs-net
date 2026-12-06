#!/usr/bin/env python3
"""Demo 库（文件夹）本身的检查：选库、标记、锁、最近列表、可搬家的路径。

改的是"程序目录和数据目录分家"这件事里最容易悄悄坏的部分：

* 库靠 ``library.json`` 认，别的文件夹一律拒绝写入
* 路径在库里存相对、库外存绝对 —— 整个库文件夹搬走之后还能打开
* AI / 统计缓存键用库内相对路径，搬家后缓存不会变成孤儿
* "复制 demo" 关着时不复制、开着时复制一份并且永远不改原文件
* 同一场比赛不会因为重扫而复制第二份

Run:  python app/tests/test_library_profiles.py
Exit code is non-zero if anything fails.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

from app import config, db, library  # noqa: E402

_failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    mark = "OK  " if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        _failures.append(name)


def eq(name: str, got, want) -> None:
    check(name, got == want, f"got {got!r}, want {want!r}")


def scratch() -> Path:
    base = _ROOT / ".build" / "test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"lib-{uuid.uuid4().hex[:12]}"
    path.mkdir()
    return path


class bound_library:
    """一个临时的库 + 应用状态目录，退出时把 config 常量还原。"""

    def __init__(self) -> None:
        self.root = scratch()
        self.home = scratch()
        self._env = {k: os.environ.get(k) for k in
                     ("CSNET_DATA_DIR", library.APP_HOME_ENV)}
        self._saved = {k: getattr(config, k) for k in
                       ("DATA_DIR", "CONFIG_PATH", "LIBRARY_DB", "CSZ_DIR",
                        "THUMB_DIR", "AVATAR_DIR")}
        self._active = config.ACTIVE_LIBRARY
        self._paths = None

    def __enter__(self) -> Path:
        import app.paths as paths

        self._paths = paths.DATA_DIR
        os.environ[library.APP_HOME_ENV] = str(self.home)
        library.create(self.root)
        config.use_library(self.root)
        db.init_db()
        return self.root

    def __exit__(self, *exc) -> None:
        import app.paths as paths

        library.release()
        for key, value in self._saved.items():
            setattr(config, key, value)
        config.ACTIVE_LIBRARY = self._active
        if self._paths is not None:
            paths.DATA_DIR = self._paths
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.home, ignore_errors=True)


# ── 标记 / 校验 ──────────────────────────────────────────────────────────────


def test_marker() -> None:
    print("\n库标记 / 打开校验")
    with bound_library() as root:
        info = library.describe(root)
        eq("名字默认取文件夹名", info["name"], root.name)
        eq("format 是当前版本", info["format"], library.FORMAT)
        check("标记文件写了", (root / library.MARKER).is_file())
        for name in library.DIRS:
            check(f"目录 {name}/ 建好了", (root / name).is_dir())

        again = library.create(root)
        eq("再建一次是打开，不是覆盖", again["root"], info["root"])

        # 空文件夹
        empty = scratch()
        try:
            library.describe(empty)
            check("空文件夹被拒绝", False)
        except library.LibraryError as exc:
            check("空文件夹被拒绝", "不是一个 Demo 库" in str(exc), str(exc))

        # 有 library.db 但没标记（拷了一半 / 选错目录）
        half = scratch()
        (half / "library.db").write_bytes(b"")
        try:
            library.describe(half)
            check("半个库被拒绝", False)
        except library.LibraryError as exc:
            check("半个库被拒绝", "library.json" in str(exc), str(exc))

        # 更新版本建的库
        newer = scratch()
        (newer / library.MARKER).write_text(
            json.dumps({"format": library.FORMAT + 1, "name": "x"}), encoding="utf-8")
        try:
            library.describe(newer)
            check("更新版本被拒绝", False)
        except library.LibraryError as exc:
            check("更新版本被拒绝", "更新版本" in str(exc), str(exc))

        # 标记坏了
        broken = scratch()
        (broken / library.MARKER).write_text("{not json", encoding="utf-8")
        try:
            library.describe(broken)
            check("坏标记被拒绝", False)
        except library.LibraryError as exc:
            check("坏标记被拒绝", "读不出来" in str(exc), str(exc))

        shutil.rmtree(empty, ignore_errors=True)
        shutil.rmtree(half, ignore_errors=True)
        shutil.rmtree(newer, ignore_errors=True)
        shutil.rmtree(broken, ignore_errors=True)


# ── use_library / 路径 ───────────────────────────────────────────────────────


def test_use_library() -> None:
    print("\nconfig.use_library 重绑路径")
    with bound_library() as root:
        eq("DATA_DIR", config.DATA_DIR, root)
        eq("CONFIG_PATH", config.CONFIG_PATH, root / "config.json")
        eq("LIBRARY_DB", config.LIBRARY_DB, root / "library.db")
        eq("CSZ_DIR", config.CSZ_DIR, root / "csz")
        eq("THUMB_DIR", config.THUMB_DIR, root / "thumbs")
        eq("AVATAR_DIR", config.AVATAR_DIR, root / "avatars")
        eq("imports_dir()", config.imports_dir(), root / "imports")
        eq("demos_dir()", config.demos_dir(), root / "demos")
        eq("环境变量也写上了", os.environ.get("CSNET_DATA_DIR"), str(root))

        import app.paths as paths

        eq("paths.DATA_DIR 跟着走", paths.DATA_DIR, root)
        check("paths.MODELS_DIR 没被改（模型跟程序走）",
              paths.MODELS_DIR == paths.bundle_dir() / "models")


def test_relative_paths() -> None:
    print("\n库内路径存相对 / 库外存绝对")
    with bound_library() as root:
        csz = root / "csz" / "a__deadbeef.csz"
        csz.write_bytes(b"CSZ5")
        did = db.upsert_demo(str(root / "a.dem"), filename="a.dem",
                             csz_path=str(csz))
        with db.connect() as conn:
            raw = conn.execute("SELECT path, csz_path FROM demo_files "
                               "WHERE id = ?", (did,)).fetchone()
        eq("path 在库里存成相对", raw["path"], "a.dem")
        eq("csz_path 同样", raw["csz_path"], "csz/a__deadbeef.csz")
        eq("读出来是绝对路径", db.get_demo(did)["csz_path"], str(csz))
        check("文件确实在那儿", Path(db.get_demo(did)["csz_path"]).is_file())

        outside = root.parent / (root.name + "-outside")
        outside.mkdir()
        try:
            src = outside / "b.dem"
            src.write_bytes(b"user demo")
            bid = db.upsert_demo(str(src), filename="b.dem")
            with db.connect() as conn:
                raw = conn.execute("SELECT path FROM demo_files WHERE id = ?",
                                   (bid,)).fetchone()
            eq("库外路径保持绝对", raw["path"], str(src))
        finally:
            shutil.rmtree(outside, ignore_errors=True)


def test_moving_the_library() -> None:
    """把整个库文件夹搬到别处，记录和缓存都应该还认得出来。"""
    print("\n搬家之后仍然可用")
    with bound_library() as root:
        csz = root / "csz" / "m__cafebabe.csz"
        csz.write_bytes(b"CSZ5")
        did = db.upsert_demo(str(root / "m.dem"), filename="m.dem",
                             csz_path=str(csz))
        from app.ai import cache as ai_cache

        key_before = ai_cache.demo_key(csz, {})

        moved = root.parent / (root.name + "-moved")
        shutil.move(str(root), str(moved))
        try:
            config.use_library(moved)
            db.init_db()
            row = db.get_demo(did)
            eq("csz_path 指向新位置", row["csz_path"], str(moved / "csz" / "m__cafebabe.csz"))
            check("文件还在", Path(row["csz_path"]).is_file())
            key_after = ai_cache.demo_key(Path(row["csz_path"]), {})
            eq("缓存键没变（搬家不丢缓存）", key_after, key_before)
        finally:
            shutil.move(str(moved), str(root))


# ── 锁 ───────────────────────────────────────────────────────────────────────


def test_lock() -> None:
    print("\n同一个库的写锁")
    with bound_library() as root:
        library.release()
        first = library.LibraryLock(root)
        check("第一把锁拿到了", first.acquire())
        eq("第二把拿不到", library.LibraryLock(root).acquire(), False)
        first.release()
        third = library.LibraryLock(root)
        check("释放之后又能拿", third.acquire())
        third.release()

        library.claim(root)             # 模块级那把，退出时由 bound_library 释放
        eq("claim 之后第二把还是拿不到",
           library.LibraryLock(root).acquire(), False)
        library.release()
        eq("claim 释放之后又能拿", library.LibraryLock(root).acquire(), True)


# ── 最近列表 ─────────────────────────────────────────────────────────────────


def test_recents() -> None:
    print("\n最近打开的库")
    with bound_library() as _root:
        a = scratch()
        b = scratch()
        try:
            library.create(a)
            library.create(b)
            library.remember(a)
            library.remember(b)
            items = library.recent()
            eq("最新的在前", [Path(i["path"]).name for i in items[:2]],
               [b.name, a.name])
            library.remember(a)
            items = library.recent()
            eq("再开一次会提到最前，不重复", [Path(i["path"]).name for i in items[:2]],
               [a.name, b.name])
            eq("条数不涨", len([i for i in items if Path(i["path"]).name in
                                (a.name, b.name)]), 2)
            check("能显示场数", isinstance(items[0]["demos"], int), str(items[0]))

            gone = scratch()
            library.create(gone)
            library.remember(gone)
            shutil.rmtree(gone, ignore_errors=True)
            item = next(i for i in library.recent()
                        if Path(i["path"]).name == gone.name)
            eq("文件夹不在了要标出来", item["exists"], False)

            library.forget(a)
            check("移除之后不再出现",
                  all(Path(i["path"]).name != a.name for i in library.recent()))

            # 坏掉的状态文件不能把选择框弄崩。
            library.state_path().write_text("{oops", encoding="utf-8")
            eq("坏状态文件当作空列表", library.recent(), [])
        finally:
            shutil.rmtree(a, ignore_errors=True)
            shutil.rmtree(b, ignore_errors=True)


# ── 复制 demo ────────────────────────────────────────────────────────────────


def test_copy_demo() -> None:
    print("\n复制 demo 设置")
    from app import ingest

    with bound_library() as root:
        outside = root.parent / (root.name + "-demos")
        outside.mkdir()
        try:
            src = outside / "match.dem"
            src.write_bytes(b"fake demo bytes")

            eq("默认不复制", config.DEFAULTS.get("copy_demo"), False)

            did, is_new = ingest.register_demo(src, copy=False)
            check("入库了", is_new)
            row = db.get_demo(did)
            eq("path 指向原文件", row["path"], str(src))
            eq("没有 source_path", row["source_path"], None)
            eq("库里没有副本", list((root / "demos").glob("*.dem")), [])

            did2, is_new2 = ingest.register_demo(src, copy=True)
            row2 = db.get_demo(did2)
            eq("复制模式下不再登记第二行", did2, did)
            eq("也不是新行", is_new2, False)

            # 换一场干净的，专门看复制。
            src2 = outside / "second.dem"
            src2.write_bytes(b"another demo")
            did3, _ = ingest.register_demo(src2, copy=True)
            row3 = db.get_demo(did3)
            check("path 指向库里的副本",
                  str(root / "demos" / row3["path"]).startswith(str(root)),
                  row3["path"])
            check("副本真的在 demos/ 里",
                  Path(row3["path"]).parent == root / "demos", row3["path"])
            eq("source_path 记着原位置", row3["source_path"], str(src2))
            check("原文件没被动", src2.read_bytes() == b"another demo")

            copies = list((root / "demos").glob("*.dem"))
            eq("只留一份副本", len(copies), 1)

            # 再扫一遍同一个源：还是同一行、还是只有一份副本
            did4, is_new4 = ingest.register_demo(src2, copy=True)
            eq("重扫认领已有的行", did4, did3)
            eq("不会重复", is_new4, False)
            eq("副本还是一份", len(list((root / "demos").glob("*.dem"))), 1)

            # 复制失败要报错，不降级
            third = outside / "third.dem"
            third.write_bytes(b"third")
            demos = root / "demos"
            shutil.rmtree(demos)
            demos.write_bytes(b"not a directory")
            try:
                ingest.register_demo(third, copy=True)
                check("复制失败要报错", False)
            except OSError as exc:
                check("复制失败要报错", "demos" in str(exc) or "复制" in str(exc), str(exc))
        finally:
            shutil.rmtree(outside, ignore_errors=True)


def test_delete_ownership() -> None:
    print("\n删除只碰库里的文件")
    from app import ingest

    with bound_library() as root:
        outside = root.parent / (root.name + "-user")
        outside.mkdir()
        try:
            user_demo = outside / "u.dem"
            user_demo.write_bytes(b"user")
            did = db.upsert_demo(str(user_demo), filename="u.dem")
            db.delete_demo(did)
            eq("库外文件不删",
               ingest.delete_demo_file_if_unreferenced({"path": str(user_demo)}), False)
            check("文件还在", user_demo.is_file())

            inner = root / "demos" / "i__abcd1234.dem"
            inner.parent.mkdir(parents=True, exist_ok=True)
            inner.write_bytes(b"copy")
            did = db.upsert_demo(str(inner), filename="i.dem")
            db.delete_demo(did)
            eq("库里副本删掉",
               ingest.delete_demo_file_if_unreferenced({"path": str(inner)}), True)
            check("副本文件没了", not inner.is_file())
        finally:
            shutil.rmtree(outside, ignore_errors=True)


def test_staging_cleanup() -> None:
    print("\n上传暂存用完就删")
    from app import ingest

    with bound_library() as root:
        cfg = config.Config()
        cfg.update({"copy_demo": False})
        staged = root / "imports" / "up__12345678.dem"
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(b"staged")
        eq("关着复制时删掉暂存",
           ingest.discard_staging({"path": str(staged)}, cfg), True)
        check("暂存文件没了", not staged.is_file())

        staged.write_bytes(b"staged")
        cfg.update({"copy_demo": True})
        eq("开着复制时不删（库里那份在 demos/）",
           ingest.discard_staging({"path": str(staged)}, cfg), False)
        check("暂存文件还在", staged.is_file())

        # 扫描目录里的 demo 永远不删，哪怕设置是关。
        cfg.update({"copy_demo": False})
        outside = root.parent / (root.name + "-scan")
        outside.mkdir()
        try:
            watched = outside / "w.dem"
            watched.write_bytes(b"w")
            eq("监听目录里的不删",
               ingest.discard_staging({"path": str(watched)}, cfg), False)
            check("原文件还在", watched.is_file())
        finally:
            shutil.rmtree(outside, ignore_errors=True)


def test_pick_endpoint() -> None:
    print("\n系统文件夹对话框的接口")
    import os as _os

    from app import library_api, server

    saved_env = _os.environ.pop("CSNET_DATA_DIR", None)
    saved_pick = library_api._pick_native
    try:
        c = server.create_app(start_background=False).test_client()
        library_api._pick_native = lambda initial: (None, False)
        eq("取消对话框返回空路径",
           c.post("/api/libraries/pick", json={}).get_json()["path"], None)
        library_api._pick_native = lambda initial: (str(Path.home()), False)
        eq("选中时把路径回给页面",
           c.post("/api/libraries/pick", json={}).get_json()["path"], str(Path.home()))
        library_api._pick_native = lambda initial: (None, True)
        eq("弹不出对话框时 501",
           c.post("/api/libraries/pick", json={}).status_code, 501)
    finally:
        library_api._pick_native = saved_pick
        if saved_env is not None:
            _os.environ["CSNET_DATA_DIR"] = saved_env


def test_switch_library() -> None:
    print("\n切换库")
    import os as _os

    from app import config as _config, server

    saved_env = _os.environ.pop("CSNET_DATA_DIR", None)
    first = scratch()
    second = scratch()
    try:
        app = server.create_app(start_background=False)
        c = app.test_client()
        r = c.post("/api/libraries/create", json={"path": str(first)})
        eq("先开一个库", r.status_code, 200)
        eq("第一个库生效", Path(_config.DATA_DIR), first.resolve())
        eq("库里已经有数据库", (first / "library.db").is_file(), True)

        r = c.post("/api/libraries/open", json={"path": str(second)})
        eq("第二个库不存在 → 拒绝", r.status_code, 400)

        library.create(second)
        r = c.post("/api/libraries/open", json={"path": str(second)})
        eq("切到第二个库", r.status_code, 200)
        eq("DATA_DIR 跟过去了", Path(_config.DATA_DIR), second.resolve())
        eq("新库的数据库也建好了", (second / "library.db").is_file(), True)
        eq("接口报的是新库", c.get("/api/libraries").get_json()["current"]["root"],
           str(second.resolve()))

        # 旧库的锁应该已经放掉：还能再切回去。
        r = c.post("/api/libraries/open", json={"path": str(first)})
        eq("还能切回第一个", r.status_code, 200)
    finally:
        library.release()
        _config.ACTIVE_LIBRARY = None
        if saved_env is not None:
            _os.environ["CSNET_DATA_DIR"] = saved_env
        shutil.rmtree(first, ignore_errors=True)
        shutil.rmtree(second, ignore_errors=True)


def main() -> int:
    print("Demo 库 / 库文件夹 单元测试")
    test_marker()
    test_use_library()
    test_relative_paths()
    test_moving_the_library()
    test_lock()
    test_recents()
    test_copy_demo()
    test_delete_ownership()
    test_staging_cleanup()
    test_pick_endpoint()
    test_switch_library()

    print()
    if _failures:
        print(f"{len(_failures)} failed:")
        for name in _failures:
            print(f"  - {name}")
        return 1
    print("all library checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
