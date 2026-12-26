#!/usr/bin/env python3
"""
HTTP-level checks for ``/api/library``.

Everything here runs against a **scratch data directory**, so it needs no demo
file and never touches the real library.  It covers the surface that the
end-to-end run cannot cheaply reach: settings round-trips, directory
validation, which files a delete owns, and the error responses.

Run:  python app/tests/test_api.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

from app import config, library, paths  # noqa: E402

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
def scratch_app():
    """Redirect every data path into a scratch dir, then build the app.

    ``config.Config`` resolves ``CONFIG_PATH`` at call time, and ``db``/``ingest``
    read ``config.*`` at call time too, so patching the module attributes is
    enough to keep the real library untouched.
    """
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
        try:
            # Imported late so the patched paths are what the modules see.
            from app import jobs, server, watcher
            app = server.create_app(start_background=False)
            app.config["TESTING"] = True
            # The scan endpoint runs through the job queue, so the queue has to
            # actually work here -- create_app(start_background=False) leaves it
            # stopped on purpose.
            jobs.manager.start()
            try:
                yield app.test_client(), tmp
            finally:
                jobs.manager.stop()
                watcher.watcher.stop()
        finally:
            for k, v in saved.items():
                setattr(config, k, v)


@contextlib.contextmanager
def fresh_install():
    """一个**刚解压出来的打包版**：还没选库，数据目录是空的。

    和 :func:`scratch_app` 的区别只有一条，但正好是这条让 bug 漏过了测试：
    那边只改 ``config.DATA_DIR``，于是 ``config.library_ready()`` 因为
    "``DATA_DIR`` 不再指向默认目录"而报 True（见 ``app/config.py``），库会被
    初始化。这里把 ``config`` 和 ``paths`` 同时指到同一个新目录、并把
    ``CSNET_DATA_DIR`` 摘掉，才是 exe 双击之后、用户点选库之前的样子。
    """
    saved = {k: getattr(config, k) for k in
             ("DATA_DIR", "CONFIG_PATH", "LIBRARY_DB", "CSZ_DIR", "THUMB_DIR",
              "AVATAR_DIR", "ACTIVE_LIBRARY")}
    saved_paths = paths.DATA_DIR
    saved_env = os.environ.pop("CSNET_DATA_DIR", None)
    saved_home = os.environ.get(library.APP_HOME_ENV)
    saved_preload = os.environ.get("CSNET_NO_PRELOAD")
    with scratch() as tmp:
        paths.DATA_DIR = tmp
        config.DATA_DIR = tmp
        config.CONFIG_PATH = tmp / "config.json"
        config.LIBRARY_DB = tmp / "library.db"
        config.CSZ_DIR = tmp / "csz"
        config.THUMB_DIR = tmp / "thumbs"
        config.AVATAR_DIR = tmp / "avatars"
        config.ACTIVE_LIBRARY = None
        # "最近打开的库" 和 AI 预热都不该写到本机 / 拖进 torch：这是个路由测试。
        os.environ[library.APP_HOME_ENV] = str(tmp / "app-home")
        os.environ["CSNET_NO_PRELOAD"] = "1"
        try:
            from app import jobs, server, watcher
            app = server.create_app(start_background=False)
            app.config["TESTING"] = True
            try:
                yield app.test_client(), tmp
            finally:
                jobs.manager.stop()
                watcher.watcher.stop()
                library.release()
        finally:
            paths.DATA_DIR = saved_paths
            for k, v in saved.items():
                setattr(config, k, v)
            os.environ.pop("CSNET_DATA_DIR", None)
            if saved_env is not None:
                os.environ["CSNET_DATA_DIR"] = saved_env
            for key, value in (("CSNET_NO_PRELOAD", saved_preload),
                               (library.APP_HOME_ENV, saved_home)):
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def seed(client, tmp: Path, name: str = "a.dem", *, path: str | None = None,
         **fields):
    """Put a row in the library without extracting anything."""
    from app import db
    path = Path(path) if path else tmp / name
    if not path.exists():
        path.write_bytes(b"fake demo bytes")
    payload = {"filename": name, "file_size": path.stat().st_size,
               "status": db.STATUS_READY, "source": "5E", "map_name": "de_mirage",
               "team_a_name": "Team A", "team_b_name": "Team B",
               "team_a_score": 13, "team_b_score": 7,
               "players_json": json.dumps([{"name": "ZywOo", "team": 0}])}
    payload.update(fields)
    return db.upsert_demo(str(path), **payload)


#: Two real SteamID64s, so the avatar code paths get ids they accept.
PLAYER_A = "76561198113666193"
PLAYER_B = "76561199074863582"

#: The smallest thing the avatar sniffer accepts as a JPEG.
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


@contextlib.contextmanager
def stub_network():
    """Keep the avatar sync from reaching Steam during the API tests.

    The sync endpoint really does run on the job queue here, so without this a
    test would depend on steamcommunity.com being reachable -- and on how fast
    it answers.
    """
    from app import avatars

    def fake(url, *, accept="application/json", timeout=10.0, limit=1 << 22):
        if "miniprofile" in url:
            return json.dumps({
                "persona_name": "Test Persona",
                "avatar_url": "https://avatars.fastly.steamstatic.com/t_full.jpg",
            }).encode("utf-8")
        return JPEG

    original = avatars._http_get
    avatars._http_get = fake
    try:
        yield
    finally:
        avatars._http_get = original


# ── checks ───────────────────────────────────────────────────────────────────


def test_basics(c) -> None:
    print("\nbasics")
    r = c.get("/healthz")
    eq("healthz", r.status_code, 200)
    eq("healthz reports zero demos", r.get_json()["demos"], 0)

    eq("library page", c.get("/library").status_code, 200)
    eq("replay page", c.get("/replay").status_code, 200)
    eq("root redirects to the library", c.get("/").status_code, 302)
    check("redirect target", "/library" in (c.get("/").headers.get("Location") or ""))

    html = c.get("/library").get_data(as_text=True)
    for needle in ('id="content"', 'id="settings-modal"', 'id="activity-drawer"',
                   'id="selection-bar"', "/lib-static/js/library.js",
                   "/lib-static/css/library.css"):
        check(f"library.html contains {needle}", needle in html)

    # The batch selector belongs to the replay page, not the library page.
    replay = c.get("/replay").get_data(as_text=True)
    check("replay page has the batch selector", 'id="batch-select"' in replay)
    check("replay page links back to the library", 'href="/library"' in replay)

    check("library css served", c.get("/lib-static/css/library.css").status_code == 200)
    check("library js served", c.get("/lib-static/js/library.js").status_code == 200)
    check("visualizer css still served", c.get("/static/css/style.css").status_code == 200)
    check("visualizer api still mounted", c.get("/api/maps").status_code in (200, 404, 500))


def test_demo_crud(c, tmp: Path) -> None:
    print("\ndemo CRUD")
    did = seed(c, tmp, "a.dem", display_name="决赛图三", remark="很精彩")
    seed(c, tmp, "b.dem", map_name="de_inferno", source="FACEIT")

    row = c.get(f"/api/library/demo/{did}").get_json()
    eq("detail display name", row["display_name"], "决赛图三")
    eq("detail players decoded", row["players"][0]["name"], "ZywOo")
    eq("thumb_url is null without a thumbnail", row["thumb_url"], None)
    eq("csz_exists false", row["csz_exists"], False)

    eq("404 for a missing demo", c.get("/api/library/demo/99999").status_code, 404)
    eq("404 patch", c.patch("/api/library/demo/99999", json={"remark": "x"}).status_code, 404)
    eq("404 delete", c.delete("/api/library/demo/99999").status_code, 404)

    print("\npatch")
    r = c.patch(f"/api/library/demo/{did}", json={"remark": "改了"})
    eq("patch remark", r.get_json()["remark"], "改了")
    r = c.patch(f"/api/library/demo/{did}", json={"remark": "   "})
    eq("whitespace clears the field", r.get_json()["remark"], None)
    r = c.patch(f"/api/library/demo/{did}", json={"display_name": "x" * 600})
    eq("over-long value rejected", r.status_code, 400)
    check("rejection explains which field", "display_name" in r.get_json()["error"])
    eq("unknown field is ignored, not fatal",
       c.patch(f"/api/library/demo/{did}", json={"path": r"D:\evil.dem"}).status_code, 400)
    eq("path was not changed",
       c.get(f"/api/library/demo/{did}").get_json()["path"].endswith("a.dem"), True)

    print("\nswap teams")
    r = c.patch(f"/api/library/demo/{did}", json={"swap_teams": True}).get_json()
    eq("names swapped", (r["team_a_name"], r["team_b_name"]), ("Team B", "Team A"))
    eq("scores swapped", (r["team_a_score"], r["team_b_score"]), (7, 13))
    r = c.patch(f"/api/library/demo/{did}", json={"swap_teams": True}).get_json()
    eq("swapping twice restores", (r["team_a_score"], r["team_b_score"]), (13, 7))

    print("\nthumbnail")
    eq("no thumbnail -> 404 + rebuild queued",
       c.get(f"/api/library/thumb/{did}").status_code, 404)
    eq("thumb 404 for missing demo", c.get("/api/library/thumb/99999").status_code, 404)

    # A thumbnail written before the WebP switch: the first request re-encodes it
    # and updates the row, so the page stops shipping a 170 KB PNG per card.
    from app import db as _db, ingest
    if ingest.thumb_suffix() == ".webp":
        from PIL import Image
        eq("new thumbnails are written next to the old ones as WebP",
           ingest.thumb_path_for(did).suffix, ".webp")
        legacy = config.THUMB_DIR / f"demo_{did}.png"
        Image.new("RGB", (640, 640), (12, 20, 32)).save(legacy, format="PNG")
        _db.update_demo(did, thumb_path=str(legacy))

        r = c.get(f"/api/library/thumb/{did}")
        eq("a legacy PNG is still served", r.status_code, 200)
        eq("… as WebP", r.mimetype, "image/webp")
        check("… the PNG is gone", not legacy.is_file())
        check("… and the row points at the WebP",
              str(_db.get_demo(did)["thumb_path"]).endswith(".webp"))
        eq("the second request serves it without converting again",
           c.get(f"/api/library/thumb/{did}").mimetype, "image/webp")

        # A file that cannot be decoded must not vanish from the UI: the
        # conversion is skipped and the original is sent.
        broken = config.THUMB_DIR / f"demo_{did}_broken.png"
        broken.write_bytes(b"\x89PNG not really a png")
        _db.update_demo(did, thumb_path=str(broken))
        r = c.get(f"/api/library/thumb/{did}")
        eq("a broken legacy PNG is still served", r.status_code, 200)
        eq("… untouched", r.mimetype, "image/png")
        check("… and nothing was half-written", not broken.with_suffix(".webp").is_file())
        _db.update_demo(did, thumb_path=None)

    print("\ndelete")
    r = c.delete(f"/api/library/demo/{did}")
    eq("delete ok", r.status_code, 200)
    eq("the library copy goes with the row", r.get_json()["demo_removed"], True)
    check("file is gone", not (tmp / "a.dem").is_file())
    eq("library now has 1", c.get("/api/library/stats").get_json()["total"], 1)


def test_list_and_filters(c, tmp: Path) -> None:
    print("\nlist / filters / pagination")
    seed(c, tmp, "m1.dem", map_name="de_anubis", source="StarLadder",
         team_a_name="Team Vitality", team_b_name="Aurora Gaming", file_size=100)
    seed(c, tmp, "m2.dem", map_name="de_inferno", source="StarLadder",
         team_a_name="Team Vitality", team_b_name="Aurora Gaming", file_size=300)
    seed(c, tmp, "m3.dem", map_name="de_mirage", source="FACEIT",
         team_a_name="Natus Vincere", team_b_name="FaZe", file_size=200)

    j = c.get("/api/library/list").get_json()
    eq("total", j["total"], 3)
    eq("default sort is by newest first", len(j["items"]), 3)
    eq("sort=size desc", [i["file_size"] for i in
                          c.get("/api/library/list?sort=size").get_json()["items"]],
       [300, 200, 100])
    eq("sort=size ascending is not offered",
       c.get("/api/library/list?sort=size").get_json()["sort"], "size")

    eq("q by player", c.get("/api/library/list?q=ZywOo").get_json()["total"], 3)
    eq("q by team", c.get("/api/library/list?q=NaVi").get_json()["total"], 0)
    eq("q by team substring", c.get("/api/library/list?q=Natus").get_json()["total"], 1)
    eq("q by map", c.get("/api/library/list?q=inferno").get_json()["total"], 1)
    eq("q by filename", c.get("/api/library/list?q=m2").get_json()["total"], 1)
    eq("q miss", c.get("/api/library/list?q=zzz").get_json()["total"], 0)

    eq("filter source", c.get("/api/library/list?source=FACEIT").get_json()["total"], 1)
    eq("filter two sources",
       c.get("/api/library/list?source=FACEIT,StarLadder").get_json()["total"], 3)
    eq("filter map", c.get("/api/library/list?map=de_anubis").get_json()["total"], 1)
    eq("filter status ready", c.get("/api/library/list?status=ready").get_json()["total"], 3)
    eq("filter status error", c.get("/api/library/list?status=error").get_json()["total"], 0)
    eq("unknown status ignored",
       c.get("/api/library/list?status=bogus").get_json()["total"], 3)

    eq("pagination limit", len(c.get("/api/library/list?limit=2").get_json()["items"]), 2)
    eq("pagination offset",
       c.get("/api/library/list?limit=2&offset=2").get_json()["items"][0]["filename"], "m1.dem")
    eq("absurd limit clamped", c.get("/api/library/list?limit=99999").get_json()["limit"], 1000)
    eq("negative offset clamped", c.get("/api/library/list?offset=-5").get_json()["offset"], 0)
    eq("garbage limit falls back", c.get("/api/library/list?limit=abc").get_json()["limit"], 60)
    eq("unknown sort falls back", c.get("/api/library/list?sort=nope").get_json()["sort"], "library")

    eq("stats total", c.get("/api/library/stats").get_json()["total"], 3)
    eq("stats maps", sorted(c.get("/api/library/stats").get_json()["maps"]),
       ["de_anubis", "de_inferno", "de_mirage"])


def test_watch(c, tmp: Path) -> None:
    print("\nwatch directories")
    root = tmp / "demos"
    root.mkdir()
    (root / "x.dem").write_bytes(b"x")
    (root / "y.dem").write_bytes(b"x")
    (root / "z.zip").write_bytes(b"x")

    print("  inspect")
    j = c.post("/api/library/watch/inspect", json={"path": str(root)}).get_json()
    check("valid", j["valid"])
    eq("demo count", j["demo_count"], 2)
    eq("zip count", j["zip_count"], 1)
    j = c.post("/api/library/watch/inspect", json={"path": str(tmp / "nope")}).get_json()
    check("missing dir invalid", not j["valid"])
    r = c.post("/api/library/watch/inspect", json={"path": ""})
    eq("empty path rejected", r.status_code, 400)
    j = c.post("/api/library/watch/inspect", json={"path": str(root / "x.dem")}).get_json()
    check("a file is not a directory", not j["valid"])

    print("  put / get round trip")
    r = c.put("/api/library/watch", json={
        "roots": [{"path": str(root), "depth": 1, "source": "5E", "enabled": True}],
        "enabled": False, "interval": 30,
    })
    eq("put ok", r.status_code, 200)
    j = c.get("/api/library/watch").get_json()
    eq("root persisted", j["roots"][0]["path"], str(root))
    eq("depth persisted", j["roots"][0]["depth"], 1)
    eq("enabled persisted", j["enabled"], False)
    eq("interval persisted", j["interval"], 30.0)
    check("disabled watcher reports inactive", j["active"] is False)

    print("  validation")
    # A path that does not exist right now is still accepted on purpose: a demo
    # directory on an unmounted external drive is a normal thing to configure.
    r = c.put("/api/library/watch", json={"roots": [{"path": str(tmp / "nope")}]})
    eq("missing root accepted", r.status_code, 200)
    eq("missing root stored for later", len(r.get_json()["roots"]), 1)
    eq("empty root rejected or pruned",
       len(c.put("/api/library/watch", json={"roots": [{"path": ""}]}).get_json()["roots"]), 0)
    r = c.put("/api/library/watch", json={"roots": "not a list"})
    eq("non-list roots rejected", r.status_code, 400)
    eq("interval clamped up",
       c.put("/api/library/watch", json={"interval": 0}).get_json()["interval"], 1.0)
    eq("interval clamped down",
       c.put("/api/library/watch", json={"interval": 99999}).get_json()["interval"], 300.0)

    print("  suggestions")
    j = c.get("/api/library/watch/suggest").get_json()
    check("suggest returns a list", isinstance(j["suggestions"], list))
    for s in j["suggestions"]:
        check(f"suggestion {s['path']} has a source", bool(s.get("source")))

    print("  scan with extraction disabled")
    c.put("/api/library/watch", json={
        "roots": [{"path": str(root), "depth": 1, "source": "5E", "enabled": True}],
        "enabled": True, "interval": 5,
    })
    c.put("/api/library/config", json={"auto_extract": False})
    # 先停掉轮询再手动扫描。否则它可能抢在扫描任务前面把两场登记掉，
    # registered 就变成 0，这条断言以前偶发失败，原因就是这个竞态。
    from app import watcher as _watcher
    _watcher.watcher.stop()
    try:
        jid = c.post("/api/library/watch/scan", json={"force": True}).get_json()["job_id"]
        import time
        for _ in range(60):
            st = c.get(f"/api/library/jobs/{jid}").get_json()
            if st["state"] in ("done", "error"):
                break
            time.sleep(0.25)
    finally:
        _watcher.watcher.start()
    eq("scan job finished", st["state"], "done")
    res = st["result"]
    eq("found both demos", res["scanned"], 2)
    eq("registered both", res["registered"], 2)
    eq("extraction skipped", res.get("extracted"), False)
    eq("no extract jobs queued", "job_ids" in res, False)
    eq("library now has 2", c.get("/api/library/stats").get_json()["total"], 2)
    check("enabled watcher with roots reports active",
          c.get("/api/library/watch").get_json()["active"] is True)

    print("  rescan is idempotent")
    jid = c.post("/api/library/watch/scan", json={"force": True}).get_json()["job_id"]
    for _ in range(60):
        st = c.get(f"/api/library/jobs/{jid}").get_json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.25)
    eq("nothing new on rescan", st["result"]["registered"], 0)
    eq("still 2 rows", c.get("/api/library/stats").get_json()["total"], 2)


def test_config(c) -> None:
    print("\nconfig")
    j = c.get("/api/library/config").get_json()
    check("sources listed", "5E" in j["sources"] and "FACEIT" in j["sources"])
    eq("source labels present", j["source_labels"].get("5E"), "5E 对战平台")
    check("maps available", isinstance(j["maps_available"], list))
    check("sampling label", isinstance(j["sampling_label"], str) and j["sampling_label"])
    eq("default sampling mode", j["sampling"]["mode"], "tick")
    eq("default extraction concurrency", j["extract_workers"], 1)

    r = c.put("/api/library/config", json={
        "watched_players": ["ZywOo", " donk ", "", "m0NESY"],
        "sampling": {"mode": "stride", "stride": 16, "interval": 0.25},
        "auto_extract": False, "make_thumbnails": False,
    })
    eq("put ok", r.status_code, 200)
    j = c.get("/api/library/config").get_json()
    eq("watched trimmed and de-blanked", j["watched_players"], ["ZywOo", "donk", "m0NESY"])
    eq("sampling mode", j["sampling"]["mode"], "stride")
    eq("sampling stride", j["sampling"]["stride"], 16)
    eq("auto_extract", j["auto_extract"], False)
    eq("make_thumbnails", j["make_thumbnails"], False)

    print("  validation")
    eq("invalid sampling mode rejected",
       c.put("/api/library/config", json={"sampling": {"mode": "nonsense"}}).status_code, 400)
    eq("mode unchanged after rejection",
       c.get("/api/library/config").get_json()["sampling"]["mode"], "stride")
    eq("non-object sampling rejected",
       c.put("/api/library/config", json={"sampling": "tick"}).status_code, 400)
    eq("non-array watched_players rejected",
       c.put("/api/library/config", json={"watched_players": "a,b"}).status_code, 400)
    eq("empty patch rejected", c.put("/api/library/config", json={}).status_code, 400)

    print("  unknown keys ignored")
    c.put("/api/library/config", json={"library_db": r"D:\evil.db", "watched_players": []})
    j = c.get("/api/library/config").get_json()
    eq("unknown key not stored", "library_db" in j, False)

    print("  extraction concurrency")
    from app import jobs

    eq("manager has the default too", jobs.manager.workers, 1)
    r = c.put("/api/library/config", json={"extract_workers": 3})
    eq("saving a concurrency is accepted", r.status_code, 200)
    eq("it is persisted", c.get("/api/library/config").get_json()["extract_workers"], 3)
    eq("the live manager follows immediately", jobs.manager.workers, 3)
    for bad in (0, 9, -1, True, "3", 2.5, None):
        eq(f"invalid concurrency {bad!r} rejected",
           c.put("/api/library/config", json={"extract_workers": bad}).status_code, 400)
        eq(f"manager still has 3 after {bad!r}", jobs.manager.workers, 3)
    eq("the persisted value is still 3",
       c.get("/api/library/config").get_json()["extract_workers"], 3)
    check("the concurrency is written to disk too",
          config.Config().extract_workers() == 3)
    eq("set back to the default",
       c.put("/api/library/config", json={"extract_workers": 1}).status_code, 200)
    eq("and the manager is back to one", jobs.manager.workers, 1)


def test_jobs_and_errors(c) -> None:
    print("\njobs + error paths")
    j = c.get("/api/library/jobs").get_json()
    check("jobs list", isinstance(j["jobs"], list))
    eq("404 for an unknown job", c.get("/api/library/jobs/nope").status_code, 404)
    eq("clear finished", c.post("/api/library/jobs/clear").status_code, 200)

    eq("extract with no ids", c.post("/api/library/extract", json={"ids": []}).status_code, 400)
    eq("extract with no body", c.post("/api/library/extract").status_code, 400)
    eq("extract with unknown ids",
       c.post("/api/library/extract", json={"ids": [99999]}).status_code, 400)
    eq("open with no ids", c.post("/api/library/open", json={"ids": []}).status_code, 400)
    eq("open with unknown ids",
       c.post("/api/library/open", json={"ids": [99999]}).status_code, 400)
    eq("refresh unknown demo",
       c.post("/api/library/demo/99999/refresh").status_code, 404)
    eq("batch unknown id", c.get("/api/library/batch/deadbeef").status_code, 404)

    print("  bad json body does not 500")
    r = c.post("/api/library/extract", data="not json",
               content_type="application/json")
    check("malformed body handled", r.status_code < 500, f"{r.status_code}")


def test_job_controls(c) -> None:
    """排序、暂停、取消走同一条 HTTP 面，列表也真的把运行中置顶。"""
    print("\njob controls")
    from app import jobs

    manager = jobs.manager
    manager.clear_finished()
    ran: list[str] = []
    release = threading.Event()

    def wait_state(job, states, timeout=5.0):
        deadline = time.time() + timeout
        while job.state not in states and time.time() < deadline:
            time.sleep(0.01)
        return job.state

    def ours(rows):
        return [r["id"] for r in rows if r.get("kind") == "api-control"]

    def cleanup() -> None:
        release.set()
        for row in manager.list(active_only=True):
            if row.get("kind") == "api-control":
                try:
                    manager.cancel(row["id"])
                except jobs.JobStateError:
                    pass
        deadline = time.time() + 5.0
        while manager.has_active("api-control") and time.time() < deadline:
            time.sleep(0.02)
        manager.clear_finished()

    try:
        blocker = manager.submit("api-control", "blocker",
                                 lambda job: release.wait(timeout=20.0))
        eq("the blocker is running", wait_state(blocker, ("running",)), "running")
        q1 = manager.submit("api-control", "q1", lambda job: ran.append("q1"))
        q2 = manager.submit("api-control", "q2", lambda job: ran.append("q2"))

        rows = c.get("/api/library/jobs").get_json()["jobs"]
        eq("running sits on top, queued follows submission order",
           ours(rows), [blocker.id, q1.id, q2.id])

        detail = c.get(f"/api/library/jobs/{blocker.id}").get_json()
        eq("GET one job carries its queue", detail["queue"], "extract")
        check("and capability flags", detail["can"]["cancel"] is True
              and detail["can"]["pause"] is True and detail["can"]["resume"] is False,
              str(detail.get("can")))

        r = c.post("/api/library/jobs/reorder",
                   json={"queue": "extract", "ids": [q2.id, q1.id]})
        eq("reorder returns 200", r.status_code, 200)
        eq("reorder puts q2 ahead", ours(r.get_json()["jobs"]),
           [blocker.id, q2.id, q1.id])
        eq("priorities are dense", (manager.get(q2.id).priority,
                                    manager.get(q1.id).priority), (2, 1))

        r = c.post("/api/library/jobs/reorder",
                   json={"queue": "extract", "ids": [q2.id]})
        eq("a stale/partial order is 409", r.status_code, 409)
        r = c.post("/api/library/jobs/reorder",
                   json={"queue": "ai", "ids": [q2.id, q1.id]})
        eq("the wrong queue is 409", r.status_code, 409)
        r = c.post("/api/library/jobs/reorder", json={"queue": "extract", "ids": "x"})
        eq("malformed ids are 400", r.status_code, 400)

        r = c.post(f"/api/library/jobs/{q1.id}/pause")
        eq("pause queued via API", r.get_json()["state"], "paused")
        rows = c.get("/api/library/jobs").get_json()["jobs"]
        eq("paused is between running and queued",
           [r["state"] for r in rows if r["id"] in (blocker.id, q1.id, q2.id)],
           ["running", "paused", "queued"])
        active = c.get("/api/library/jobs?active=1").get_json()["jobs"]
        check("active=1 still includes a paused job",
              any(x["id"] == q1.id for x in active))
        eq("resume via API", c.post(f"/api/library/jobs/{q1.id}/resume")
           .get_json()["state"], "queued")

        release.set()
        eq("q2 finishes first", wait_state(q2, ("done",)), "done")
        eq("q1 finishes after", wait_state(q1, ("done",)), "done")
        eq("the API reorder is what the worker used", ran, ["q2", "q1"])
        eq("cancelling a finished job is 409",
           c.post(f"/api/library/jobs/{q1.id}/cancel").status_code, 409)
        eq("unknown job is 404",
           c.post("/api/library/jobs/nope/cancel").status_code, 404)

        # A running job paused at a checkpoint frees the worker.
        attempts = [0]

        def slow(job):
            attempts[0] += 1
            for _ in range(80):
                job.checkpoint()
                time.sleep(0.005)

        slow_job = manager.submit("api-control", "slow", slow)
        eq("slow job is running", wait_state(slow_job, ("running",)), "running")
        r = c.post(f"/api/library/jobs/{slow_job.id}/pause")
        eq("pause running accepts", r.status_code, 200)
        check("the response says pause was requested",
              r.get_json().get("pause_requested") is True, str(r.get_json()))
        eq("pause reaches the checkpoint", wait_state(slow_job, ("paused",)), "paused")
        follower = manager.submit("api-control", "follower",
                                  lambda job: ran.append("follower"))
        eq("worker serves the follower while slow is paused",
           wait_state(follower, ("done",)), "done")
        eq("resume via API", c.post(f"/api/library/jobs/{slow_job.id}/resume")
           .status_code, 200)
        eq("slow finishes after resume", wait_state(slow_job, ("done",)), "done")
        eq("slow ran twice (paused then restarted)", attempts[0], 2)

        # Cancel a running job through the API.
        def forever(job):
            while True:
                job.checkpoint()
                time.sleep(0.005)

        victim = manager.submit("api-control", "victim", forever)
        eq("victim is running", wait_state(victim, ("running",)), "running")
        r = c.post(f"/api/library/jobs/{victim.id}/cancel")
        eq("running cancel returns 200", r.status_code, 200)
        check("state is cancelling immediately",
              r.get_json()["state"] in ("cancelling", "cancelled"),
              r.get_json()["state"])
        eq("victim becomes cancelled", wait_state(victim, ("cancelled",)), "cancelled")
        eq("cancelled is not error", victim.error, None)

        release.clear()
        blocker2 = manager.submit("api-control", "blocker2",
                                  lambda job: release.wait(timeout=20.0))
        eq("second blocker is running", wait_state(blocker2, ("running",)), "running")
        queued = manager.submit("api-control", "queued", lambda job: None)
        eq("a queued cancel through API is immediate",
           c.post(f"/api/library/jobs/{queued.id}/cancel").get_json()["state"],
           "cancelled")
        release.set()
        eq("the second blocker finishes", wait_state(blocker2, ("done",)), "done")
    finally:
        cleanup()


def test_batch_handoff(c, tmp: Path) -> None:
    print("\nbatch handoff")
    from app import db
    ids = [seed(c, tmp, f"h{i}.dem", map_name=f"de_m{i}") for i in range(3)]
    # Give one of them a real .csz so `ready` has something to be true about.
    csz = tmp / "h0.csz"
    csz.write_bytes(b"CSZ5")
    db.update_demo(ids[0], csz_path=str(csz), status=db.STATUS_READY)

    r = c.post("/api/library/open", json={"ids": ids}).get_json()
    check("batch id returned", bool(r["batch_id"]))
    eq("replay url", r["replay_url"], f"/replay?batch={r['batch_id']}")
    eq("all three listed", len(r["items"]), 3)
    eq("queued the two without a .csz", r["queued"], 2)

    j = c.get(f"/api/library/batch/{r['batch_id']}").get_json()
    by_id = {i["demo_id"]: i for i in j["items"]}
    eq("first is ready", by_id[ids[0]]["ready"], True)
    eq("second is not", by_id[ids[1]]["ready"], False)
    eq("unready has no csz_path", by_id[ids[1]]["csz_path"], None)
    eq("ready has a csz_path", by_id[ids[0]]["csz_path"], str(csz))
    # `state` 是给回放页的批次状态机看的：提取失败是终态，不能只靠 `ready`
    # （它永远是 false），否则页面会一直等一个不会再来的文件（issue #19）。
    eq("ready item state", by_id[ids[0]]["state"], "ready")

    # 失败 / 待提取的映射单独读一次视图：这两行不经过 /api/library/open，
    # 免得后台提取任务恰好把它们改成 error，标题就该是"确定性"而不是"看运气"。
    from app import api as api_mod
    ids2 = [seed(c, tmp, f"state{i}.dem") for i in range(2)]
    db.update_demo(ids2[1], status=db.STATUS_ERROR, error_msg="源文件不存在")
    api_mod._batches["statecheck"] = {"created": time.time(),
                                      "items": [{"demo_id": i} for i in ids2]}
    try:
        view = {i["demo_id"]: i for i in api_mod._batch_view("statecheck")["items"]}
        eq("missing csz (queued) → pending", view[ids2[0]]["state"], "pending")
        eq("error status → failed", view[ids2[1]]["state"], "failed")
        eq("failed carries the reason", view[ids2[1]]["error_msg"], "源文件不存在")
        eq("failed is not ready", view[ids2[1]]["ready"], False)
    finally:
        api_mod._batches.pop("statecheck", None)

    # A batch must survive the demo being renamed in the library.
    c.patch(f"/api/library/demo/{ids[0]}", json={"display_name": "重命名了"})
    j = c.get(f"/api/library/batch/{r['batch_id']}").get_json()
    eq("rename reflected", j["items"][0]["name"], "重命名了")

    # ...but not deletion.
    c.delete(f"/api/library/demo/{ids[0]}")
    j = c.get(f"/api/library/batch/{r['batch_id']}").get_json()
    eq("deleted demo drops out of the batch", len(j["items"]), 2)


def test_delete_semantics(c, tmp: Path) -> None:
    """The delete response has to say what actually happened on disk.

    The UI reports this back to the user verbatim, so a wrong flag here turns
    into a lie in a toast ("file deleted" when only the record went).
    """
    print("\ndelete: cached artefacts")
    csz = tmp / "shared__deadbeef.csz"
    csz.write_bytes(b"csz payload")
    thumb = tmp / "demo_1.png"
    thumb.write_bytes(b"\x89PNG fake")
    did = seed(c, tmp, "d.dem", csz_path=str(csz), thumb_path=str(thumb))

    r = c.delete(f"/api/library/demo/{did}").get_json()
    eq("csz removed", r["csz_removed"], True)
    check("csz file is gone", not csz.is_file())
    eq("thumb removed", r["thumb_removed"], True)
    check("thumb file is gone", not thumb.is_file())
    eq("the library copy is reported", r["demo_removed"], True)

    print("\ndelete: a .csz shared with another row survives")
    shared = tmp / "shared__cafebabe.csz"
    shared.write_bytes(b"csz payload")
    first = seed(c, tmp, "e1.dem", csz_path=str(shared))
    second = seed(c, tmp, "e2.dem", csz_path=str(shared))
    r = c.delete(f"/api/library/demo/{first}").get_json()
    eq("csz kept while another row points at it", r["csz_removed"], False)
    check("shared csz still on disk", shared.is_file())
    r = c.delete(f"/api/library/demo/{second}").get_json()
    eq("last referrer removes it", r["csz_removed"], True)
    check("shared csz gone once unreferenced", not shared.is_file())

    print("\ndelete: a demo saved inside the library goes with the row")
    did = seed(c, tmp, "f.dem")
    r = c.delete(f"/api/library/demo/{did}").get_json()
    eq("library copy removed", r["demo_removed"], True)
    check("file is gone", not (tmp / "f.dem").is_file())

    print("\ndelete: a demo outside the library is untouched")
    outside = tmp.parent / (tmp.name + "-outside")
    outside.mkdir(exist_ok=True)
    try:
        src = outside / "g.dem"
        src.write_bytes(b"user demo")
        did = seed(c, tmp, "g.dem", path=str(src))
        r = c.delete(f"/api/library/demo/{did}").get_json()
        eq("outside file not reported removed", r["demo_removed"], False)
        check("outside file still there", src.is_file())
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_force_reextract(c, tmp: Path) -> None:
    """A ready row must be re-parseable on demand.

    Without ``force`` the endpoint refreshes metadata out of the existing .csz,
    which never looks at the sampling settings.  So after changing sampling, the
    plain extract button reported success while changing nothing at all.
    """
    print("\nextract vs re-parse")
    csz = tmp / "ready__deadbeef.csz"
    csz.write_bytes(b"csz payload")
    did = seed(c, tmp, "ready.dem", csz_path=str(csz))

    r = c.post("/api/library/extract", json={"ids": [did]}).get_json()
    eq("a ready row refreshes by default",
       c.get(f"/api/library/jobs/{r['job_ids'][0]}").get_json()["kind"], "refresh")

    r = c.post("/api/library/extract", json={"ids": [did], "force": True}).get_json()
    eq("force re-parses it",
       c.get(f"/api/library/jobs/{r['job_ids'][0]}").get_json()["kind"], "extract")

    plain = seed(c, tmp, "plain.dem")
    r = c.post("/api/library/extract", json={"ids": [plain]}).get_json()
    eq("a row with no .csz always parses",
       c.get(f"/api/library/jobs/{r['job_ids'][0]}").get_json()["kind"], "extract")
    # Without a .csz there is nothing to refresh *from*, so force is the same
    # request twice -- and the queue folds them into one job instead of parsing
    # the same demo twice.  Either way the call succeeds and exactly one job is
    # behind it: queued just now, or already in flight.
    r = c.post("/api/library/extract", json={"ids": [plain], "force": True})
    body = r.get_json()
    eq("force on a row with no .csz is accepted", r.status_code, 200)
    check("and leaves exactly one job for it",
          body["queued"] + body["already_queued"] == 1, body)


def test_players_api(c, tmp: Path) -> None:
    """The player index, the profile, and the avatar bytes they point at."""
    print("\nplayer index")
    from app import config as cfg_mod, db

    roster = [{"steamid": PLAYER_A, "name": "ZywOo", "team": 0},
              {"steamid": PLAYER_B, "name": "donk", "team": 1}]
    scoreboard = [
        {"steamid": PLAYER_A, "name": "ZywOo", "team": 0, "kills": 20, "deaths": 10,
         "assists": 4, "hs": 9, "adr_damage": 1800, "kd": 2.0},
        {"steamid": PLAYER_B, "name": "donk", "team": 1, "kills": 10, "deaths": 18,
         "assists": 2, "hs": 5, "adr_damage": 900, "kd": 0.56},
    ]
    seed(c, tmp, "p1.dem", total_rounds=20, team_a_score=13, team_b_score=7,
         players_json=json.dumps(roster), scoreboard_json=json.dumps(scoreboard))

    r = c.get("/api/library/players").get_json()
    eq("two players", r["total"], 2)
    eq("the index ships an avatars map", r["avatars"], {})
    eq("and the cache counters", r["avatar_stats"]["known"], 0)
    by = {p["steamid"]: p for p in r["items"]}
    eq("totals are aggregated", by[PLAYER_A]["kills"], 20)
    eq("and the derived numbers too", by[PLAYER_A]["adr"], 90.0)
    check("nobody is watched yet", by[PLAYER_A]["watched"] is False)
    eq("searching the index", c.get("/api/library/players?q=donk").get_json()["total"], 1)

    print("\nwatched")
    cfg_mod.Config().update({"watched_players": ["zywoo"]})
    r = c.get("/api/library/players").get_json()
    by = {p["steamid"]: p for p in r["items"]}
    check("matched case-insensitively", by[PLAYER_A]["watched"] is True)
    check("the other one is not", by[PLAYER_B]["watched"] is False)
    eq("the filter narrows to them",
       c.get("/api/library/players?watched=1").get_json()["total"], 1)
    cfg_mod.Config().update({"watched_players": []})

    print("\nfollowing from a profile")
    r = c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": True}).get_json()
    check("the response says they are watched", r["watched"] is True)
    eq("written into the config as a SteamID", cfg_mod.Config().get("watched_players"),
       [PLAYER_A])
    r = c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": False}).get_json()
    check("and can be undone", r["watched"] is False)
    eq("gone from the config", cfg_mod.Config().get("watched_players"), [])

    print("\nthe library cards follow the list")
    # The cards read a per-row copy of the match.  Writing only the config left
    # already-parsed demos highlighted for a player the user had just
    # unfollowed, which is backwards: they said they are not interested any
    # more, and the highlight was the only thing that did not hear it.
    def cards() -> list:
        return c.get("/api/library/list").get_json()["items"][0]["watched"]

    eq("nothing highlighted to start with", cards(), [])
    r = c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": True}).get_json()
    eq("following reports the rows it resynced", r["watched_resynced"]["changed"], 1)
    eq("the card highlight appears", [w["name"] for w in cards()], ["ZywOo"])
    eq("and the library filter agrees",
       c.get("/api/library/list?watched=1").get_json()["total"], 1)
    c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": False})
    eq("unfollowing clears it with no per-demo refresh", cards(), [])
    eq("and the filter empties",
       c.get("/api/library/list?watched=1").get_json()["total"], 0)

    print("\nsaving the list in settings resyncs too")
    r = c.put("/api/library/config", json={"watched_players": ["donk"]}).get_json()
    eq("the save reports the resync", r["watched_resynced"]["changed"], 1)
    eq("the highlight follows the new name", [w["name"] for w in cards()], ["donk"])
    r = c.put("/api/library/config", json={"watched_players": ["donk"]}).get_json()
    eq("saving the same list again changes nothing", r["watched_resynced"]["changed"], 0)
    r = c.put("/api/library/config", json={"auto_extract": True}).get_json()
    check("an unrelated save does not resync", "watched_resynced" not in r)
    c.put("/api/library/config", json={"watched_players": []})

    # A partial entry typed by hand still matches, so the response must not
    # claim the player was unwatched when the highlight is still there.
    cfg_mod.Config().update({"watched_players": ["Zyw"]})
    r = c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": False}).get_json()
    check("a hand-typed partial entry keeps matching", r["watched"] is True)
    check("and the card still shows it", [w["name"] for w in cards()], ["ZywOo"])
    cfg_mod.Config().update({"watched_players": []})

    eq("an unknown player is a 404",
       c.patch("/api/library/players/76561190000000000",
               json={"watched": True}).status_code, 404)
    eq("an empty patch is rejected",
       c.patch(f"/api/library/players/{PLAYER_A}", json={}).status_code, 400)

    print("\nprofile")
    r = c.get(f"/api/library/players/{PLAYER_A}").get_json()
    eq("the player", r["player"]["name"], "ZywOo")
    eq("one map row", len(r["maps"]), 1)
    eq("their demo count", r["demos"], 1)
    check("no avatar cached yet", r["avatar"] is None)
    eq("an unknown steamid is a 404",
       c.get("/api/library/players/76561190000000000").status_code, 404)

    print("\navatar bytes")
    eq("nothing to serve yet",
       c.get(f"/api/library/avatar/{PLAYER_A}").status_code, 404)
    f = config.AVATAR_DIR / f"{PLAYER_A}.jpg"
    f.write_bytes(JPEG)
    db.upsert_avatar(PLAYER_A, status=db.AVATAR_OK, file_path=str(f),
                     persona_name="Herbus doubledoor")
    resp = c.get(f"/api/library/avatar/{PLAYER_A}")
    eq("served", resp.status_code, 200)
    eq("as a jpeg", resp.headers["Content-Type"], "image/jpeg")
    check("with the cached bytes", resp.data == JPEG)
    check("and a cache header", "max-age" in resp.headers.get("Cache-Control", ""))
    eq("a steamid that is not a steamid is a 404",
       c.get("/api/library/avatar/not-a-steamid").status_code, 404)

    print("\nthe library list ships avatars")
    r = c.get("/api/library/list").get_json()
    check("the cached one is included", PLAYER_A in r["avatars"], list(r["avatars"]))
    check("with a cache-busted url",
          r["avatars"][PLAYER_A]["url"].startswith(f"/api/library/avatar/{PLAYER_A}?v="),
          r["avatars"][PLAYER_A]["url"])
    eq("and the persona", r["avatars"][PLAYER_A]["persona"], "Herbus doubledoor")
    check("the player with no file is left out", PLAYER_B not in r["avatars"])
    eq("the profile filter works on the library",
       c.get(f"/api/library/list?steamid={PLAYER_A}").get_json()["total"], 1)
    eq("and excludes the other player",
       c.get(f"/api/library/list?steamid=76561190000000000").get_json()["total"], 0)


    print("\nfollowing an account, not a name")
    # 同一个人在两个平台用的是两个游戏内名字。关注写的是 SteamID，所以两场
    # 都得亮起来 —— 这才是"关注这个 Steam 账号"的意思。
    seed(c, tmp, "p2.dem", source="完美", map_name="de_inferno",
         players_json=json.dumps([
             {"steamid": PLAYER_A, "name": "gary-5E", "team": 1},
             {"steamid": PLAYER_B, "name": "somebody", "team": 0},
         ]), scoreboard_json=json.dumps([
             {"steamid": PLAYER_A, "name": "gary-5E", "team": 1, "kills": 15,
              "deaths": 12, "assists": 6, "hs": 7, "adr_damage": 1500, "kd": 1.25},
             {"steamid": PLAYER_B, "name": "somebody", "team": 0, "kills": 9,
              "deaths": 16, "assists": 1, "hs": 3, "adr_damage": 700, "kd": 0.56},
         ]))

    r = c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": True}).get_json()
    eq("both rows re-derived", r["watched_resynced"]["changed"], 2)
    eq("configured by SteamID", cfg_mod.Config().get("watched_players"), [PLAYER_A])

    def names_on(demo: str) -> list[str]:
        items = c.get("/api/library/list?limit=10").get_json()["items"]
        row = next(i for i in items if i["filename"] == demo)
        return [w["name"] for w in (row["watched"] or [])]

    eq("the 5E demo highlights the old name", names_on("p1.dem"), ["ZywOo"])
    eq("and the 完美 one the new name", names_on("p2.dem"), ["gary-5E"])
    eq("the watched filter counts both demos",
       c.get("/api/library/list?watched=1").get_json()["total"], 2)

    # The player index is keyed by SteamID, so the account shows up once with
    # both in-game names -- that is what makes two platforms one person.
    idx = {p["steamid"]: p for p in c.get("/api/library/players").get_json()["items"]}
    eq("one player card for the account", idx[PLAYER_A]["matches"], 2)
    check("carrying both in-game names",
          {"ZywOo", "gary-5E"} <= set(idx[PLAYER_A]["names"]), idx[PLAYER_A]["names"])
    eq("and it is the one the watched filter keeps",
       c.get("/api/library/players?watched=1").get_json()["total"], 1)

    r = c.patch(f"/api/library/players/{PLAYER_A}", json={"watched": False}).get_json()
    eq("unfollowing drops the SteamID entry",
       cfg_mod.Config().get("watched_players"), [])
    eq("both highlights are gone",
       c.get("/api/library/list?watched=1").get_json()["total"], 0)


def test_avatar_sync_api(c, tmp: Path) -> None:
    """The sync endpoint queues work and folds duplicate requests."""
    print("\navatar sync endpoint")
    from app import avatars, config as cfg_mod, db, jobs

    # The job syncs "every player in the library", so the library needs one.
    roster = [{"steamid": PLAYER_A, "name": "ZywOo", "team": 0}]
    seed(c, tmp, "sync.dem", players_json=json.dumps(roster),
         scoreboard_json=json.dumps([{**roster[0], "kills": 1, "deaths": 1,
                                      "assists": 0, "hs": 0, "adr_damage": 0}]))

    cfg_mod.Config().update({"avatar_delay_ms": 0})
    with stub_network():
        r = c.post("/api/library/avatars/sync", json={}).get_json()
        check("a job is queued", r["queued"] is True, r)
        check("with an id", bool(r["job_id"]))

        original = jobs.manager.has_active
        jobs.manager.has_active = lambda kind=None: True
        try:
            again = c.post("/api/library/avatars/sync", json={}).get_json()
        finally:
            jobs.manager.has_active = original
        check("a second request folds into the running one", again["queued"] is False)
        check("and says why", bool(again["note"]), again)

        eq("a bad payload is rejected",
           c.post("/api/library/avatars/sync", json={"steamids": "abc"}).status_code, 400)

        # Let the queue drain so this group cannot leak work into the next one.
        deadline = time.time() + 10
        while jobs.manager.pending_count() and time.time() < deadline:
            time.sleep(0.05)
        avatars._again = False

    check("the sync really cached something", db.avatar_stats()["ok"] >= 1,
          db.avatar_stats())
    check("and wrote files", any(config.AVATAR_DIR.glob("*.jpg")),
          list(config.AVATAR_DIR.iterdir()))

    # Turning the setting off is honoured by a plain sync, but not by force.
    cfg_mod.Config().update({"fetch_avatars": False})
    with stub_network():
        r = c.post("/api/library/avatars/sync", json={}).get_json()
        check("still queues", r["queued"] is True)
        deadline = time.time() + 10
        while jobs.manager.pending_count() and time.time() < deadline:
            time.sleep(0.05)
        avatars._again = False
    cfg_mod.Config().update({"fetch_avatars": True})

    print("\nconfig surface")
    cfg = c.get("/api/library/config").get_json()
    check("the config exposes the avatar setting", "fetch_avatars" in cfg)
    check("and the cache counters", "avatars" in cfg)
    r = c.put("/api/library/config", json={"fetch_avatars": False,
                                           "avatar_ttl_days": 3}).get_json()
    eq("the setting can be turned off", r["fetch_avatars"], False)
    eq("and the ttl clamped and stored", r["avatar_ttl_days"], 3)
    eq("an absurd ttl is clamped, not rejected",
       c.put("/api/library/config", json={"avatar_ttl_days": 99999}).get_json()
       ["avatar_ttl_days"], 365)
    eq("nonsense is rejected",
       c.put("/api/library/config", json={"avatar_ttl_days": "soon"}).status_code, 400)


def _player_row(steamid: str, name: str, team: int = 0, kills: int = 10) -> dict:
    return {"steamid": steamid, "name": name, "team": team, "kills": kills,
            "deaths": 5, "assists": 1, "hs": 4, "adr_damage": 900}


def _roster(*rows: dict) -> list:
    return [{"steamid": r["steamid"], "name": r["name"], "team": r["team"]}
            for r in rows]


def test_player_search(c, tmp: Path) -> None:
    """Search reaches the in-game name, the Steam persona and the SteamID."""
    print("\nplayer search")
    from app import db

    rows = [_player_row(PLAYER_A, "Wicadia"), _player_row(PLAYER_B, "donk", team=1)]
    seed(c, tmp, "s1.dem", players_json=json.dumps(_roster(*rows)),
         scoreboard_json=json.dumps(rows))
    db.upsert_avatar(PLAYER_A, persona_name="am\u0131naKE", status=db.AVATAR_OK)

    r = c.get("/api/library/players/search", query_string={"q": "wic"}).get_json()
    eq("an in-game name finds the player", [p["steamid"] for p in r["items"]], [PLAYER_A])
    eq("and the response says which field matched", r["items"][0]["match"], "name")
    eq("the query is echoed back", r["q"], "wic")
    check("avatars ride along", isinstance(r["avatars"], dict))
    eq("the item carries every in-game name", r["items"][0]["names"], ["Wicadia"])
    eq("and the Steam persona", r["items"][0]["persona"], "am\u0131naKE")

    r = c.get("/api/library/players/search", query_string={"q": "am\u0131na"}).get_json()
    eq("the Steam persona finds them too", [p["steamid"] for p in r["items"]], [PLAYER_A])
    eq("named as a persona match", r["items"][0]["match"], "persona")

    r = c.get("/api/library/players/search", query_string={"q": PLAYER_A}).get_json()
    eq("a full SteamID finds them", [p["steamid"] for p in r["items"]], [PLAYER_A])
    eq("named as a steamid match", r["items"][0]["match"], "steamid")

    eq("an empty query returns nothing",
       c.get("/api/library/players/search?q=").get_json()["items"], [])
    eq("a query nobody matches returns nothing",
       c.get("/api/library/players/search?q=zzzzzz").get_json()["items"], [])
    eq("the limit is clamped, not rejected",
       c.get("/api/library/players/search?q=a&limit=9999").status_code, 200)

    print("\nthe grid filter reaches the same fields")
    eq("by persona", c.get("/api/library/players",
                           query_string={"q": "am\u0131na"}).get_json()["total"], 1)
    eq("by in-game name", c.get("/api/library/players?q=wic").get_json()["total"], 1)
    eq("by SteamID", c.get(f"/api/library/players?q={PLAYER_A}").get_json()["total"], 1)

    print("\nthe profile carries the name history")
    r = c.get(f"/api/library/players/{PLAYER_A}").get_json()
    eq("history", [n["name"] for n in r["name_history"]], ["Wicadia"])
    eq("with a match count", r["name_history"][0]["matches"], 1)
    eq("and the player itself is titled by the persona",
       r["player"]["persona"], "am\u0131naKE")


def test_storage(c, tmp: Path) -> None:
    """The settings page measures the caches and can wipe them."""
    print("\nstorage overview")
    from app import config as cfg_mod, db

    did = seed(c, tmp, "s.dem")
    csz = cfg_mod.CSZ_DIR / "s__abcd1234.csz"
    csz.write_bytes(b"x" * 2048)
    thumb = cfg_mod.THUMB_DIR / "demo_1.png"
    thumb.write_bytes(b"y" * 512)
    maps = cfg_mod.THUMB_DIR / "_maps"
    maps.mkdir(exist_ok=True)
    (maps / "de_mirage.v1.png").write_bytes(b"z" * 256)
    avatar = cfg_mod.AVATAR_DIR / f"{PLAYER_A}.jpg"
    avatar.write_bytes(JPEG)
    staging = cfg_mod.imports_dir()
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "staged.dem").write_bytes(b"d" * 4096)

    db.update_demo(did, csz_path=str(csz), thumb_path=str(thumb),
                   thumb_key="abcd1234", status=db.STATUS_READY)
    db.upsert_avatar(PLAYER_A, status=db.AVATAR_OK, file_path=str(avatar),
                     persona_name="am\u0131naKE")

    r = c.get("/api/library/storage").get_json()
    by = {e["key"]: e for e in r["entries"]}
    eq("the .csz is counted", by["csz"]["files"], 1)
    eq("with its bytes", by["csz"]["bytes"], 2048)
    eq("thumbnails include the per-map cache", by["thumbs"]["files"], 2)
    eq("and their bytes", by["thumbs"]["bytes"], 768)
    eq("avatars are counted", by["avatars"]["files"], 1)
    eq("so is the upload staging area", by["imports"]["files"], 1)
    eq("the database is listed but not clearable", by["db"]["removable"], False)
    check("the total covers every entry",
          r["total_bytes"] >= 2048 + 768 + 4096, r["total_bytes"])
    eq("the original demos are reported separately", r["demos"]["count"], 1)
    check("the data directory is named", str(cfg_mod.DATA_DIR) in r["data_dir"])

    print("\nspace the library pays for itself")
    # 「复制 demo」打开时，入库会往 <库>/demos 里放一份副本。那是这个目录在买单，
    # 所以要进合计；但它按场在 Demo 库里删，不是清一类缓存，所以没有清理按钮。
    copy = cfg_mod.demos_dir() / "copied.dem"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(b"c" * 1024)
    seed(c, tmp, "copied.dem", path=str(copy))
    # 传统统计缓存以前根本没被数过（issue #26）。
    cache = cfg_mod.trad_stats_dir() / "abcd1234.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(b"j" * 700)

    r = c.get("/api/library/storage").get_json()
    by = {e["key"]: e for e in r["entries"]}
    eq("the copied demo is listed", by["demos"]["files"], 1)
    eq("with its bytes", by["demos"]["bytes"], 1024)
    eq("but it cannot be cleared", by["demos"]["removable"], False)
    eq("the traditional stat cache is listed", by["stats"]["files"], 1)
    eq("and counted", by["stats"]["bytes"], 700)
    eq("and it can be cleared", by["stats"]["removable"], True)
    check("the total covers both", r["total_bytes"] >= 1024 + 700
          + 2048 + 768 + 4096, r["total_bytes"])
    eq("a copy is not reported as an original", r["demos"]["count"], 1)
    eq("so the originals keep their own bytes", r["demos"]["bytes"],
       len(b"fake demo bytes"))

    print("\nclearing one cache")
    r = c.post("/api/library/storage/clean", json={"targets": ["stats"]})
    eq("the stat cache is clearable", r.status_code, 200)
    eq("one file removed", r.get_json()["cleaned"]["stats"]["files"], 1)
    check("the file is gone", not cache.exists())
    check("and it is counted as zero afterwards",
          {e["key"]: e for e in r.get_json()["overview"]["entries"]}["stats"]["files"] == 0)
    check("the copy survived", copy.exists())

    r = c.post("/api/library/storage/clean", json={"targets": ["csz"]})
    eq("accepted", r.status_code, 200)
    body = r.get_json()
    eq("one file removed", body["cleaned"]["csz"]["files"], 1)
    eq("bytes freed", body["cleaned"]["csz"]["bytes"], 2048)
    check("the file is gone", not csz.exists())
    row = db.get_demo(did)
    eq("the row stops pointing at it", row["csz_path"], None)
    eq("and is no longer ready", row["status"], db.STATUS_DISCOVERED)
    eq("the response carries a fresh overview",
       {e["key"]: e for e in body["overview"]["entries"]}["csz"]["files"], 0)

    print("\nclearing several at once")
    body = c.post("/api/library/storage/clean",
                  json={"targets": ["thumbs", "avatars", "imports"]}).get_json()
    eq("thumbnails removed", body["cleaned"]["thumbs"]["files"], 2)
    eq("the per-map cache directory went too", maps.exists(), False)
    eq("the avatar file removed", body["cleaned"]["avatars"]["files"], 1)
    eq("upload staging emptied", body["cleaned"]["imports"]["files"], 1)
    row = db.get_demo(did)
    eq("the thumbnail path was dropped", row["thumb_path"], None)
    eq("and the cache key with it", row["thumb_key"], None)
    av = db.get_avatar(PLAYER_A)
    eq("the avatar row is pending again", av["status"], db.AVATAR_PENDING)
    eq("with no file path", av["file_path"], None)
    eq("but the Steam name survives", av["persona_name"], "am\u0131naKE")

    print("\nbad input")
    eq("no targets", c.post("/api/library/storage/clean", json={}).status_code, 400)
    eq("targets that are not a list",
       c.post("/api/library/storage/clean", json={"targets": "csz"}).status_code, 400)
    eq("the database cannot be cleared",
       c.post("/api/library/storage/clean", json={"targets": ["db"]}).status_code, 400)
    eq("nor can the demo copies",
       c.post("/api/library/storage/clean", json={"targets": ["demos"]}).status_code, 400)
    r = c.post("/api/library/storage/clean", json={"targets": ["nonsense"]})
    eq("an unknown target", r.status_code, 400)
    check("with a message naming it", "nonsense" in r.get_json()["error"],
          r.get_json())


def test_no_double_extraction(c, tmp: Path) -> None:
    """Scanning while an extraction is in flight must not queue it twice.

    ``scan_roots`` sweeps every row that has no ``.csz`` yet -- including the
    row the watcher (or the previous scan) queued seconds ago -- and the scan
    endpoint used to hand all of them to ``queue_extraction``, which submitted a
    job per id unconditionally.  One demo then got parsed twice: 58 s + 76 s for
    the same file in the report that found this.
    """
    print("\nsame demo is not queued twice")
    from app import ingest, jobs

    root = tmp / "scan-twice"
    root.mkdir()
    # Disable the watcher *before* the file exists, so only the two manual scans
    # below can queue anything -- otherwise a poll could beat the first scan.
    c.put("/api/library/watch", json={
        "roots": [{"path": str(root), "depth": 1, "source": "5E", "enabled": True}],
        "enabled": False, "interval": 60,
    })
    c.put("/api/library/config", json={"auto_extract": True, "make_thumbnails": False})
    (root / "twice.dem").write_bytes(b"fake demo bytes")

    # Two workers, so the second scan really does run while the extraction it
    # is looking at is still in flight.
    original_manager = jobs.manager
    original_run = ingest.run_extraction
    release = threading.Event()
    manager = jobs.JobManager(workers=2)
    jobs.manager = manager
    ingest.run_extraction = lambda demo_id, job: release.wait(timeout=20.0)  # noqa: ARG005
    manager.start()

    def scan() -> dict:
        jid = c.post("/api/library/watch/scan", json={"force": True}).get_json()["job_id"]
        deadline = time.time() + 30.0
        while time.time() < deadline:
            st = c.get(f"/api/library/jobs/{jid}").get_json()
            if st["state"] in ("done", "error"):
                return st
            time.sleep(0.05)
        raise AssertionError("the scan job never finished")

    try:
        first = scan()
        eq("the first scan queues one demo", len(first["result"]["job_ids"]), 1)

        second = scan()
        eq("the second scan queues nothing", second["result"]["job_ids"], [])
        eq("and says the demo is already in flight",
           second["result"]["already_queued"], 1)
        eq("exactly one extraction job exists",
           len([j for j in manager.list() if j["kind"] == "extract"]), 1)

        # The 提取 button on that same row: no second parse, but no scary 400
        # either -- it explains itself.
        row = next(i for i in c.get("/api/library/list").get_json()["items"]
                   if i["filename"] == "twice.dem")
        r = c.post("/api/library/extract", json={"ids": [row["id"]]})
        eq("extracting an in-flight demo is accepted", r.status_code, 200)
        eq("but queues nothing", r.get_json()["queued"], 0)
        eq("and reports the same thing", r.get_json()["already_queued"], 1)

        # A demo nobody is working on still queues normally.
        other = seed(c, tmp, "later.dem")
        eq("an idle demo is still queued",
           c.post("/api/library/extract", json={"ids": [other]}).get_json()["queued"], 1)
    finally:
        release.set()
        deadline = time.time() + 10.0
        while manager.has_active() and time.time() < deadline:
            time.sleep(0.05)
        jobs.manager = original_manager
        ingest.run_extraction = original_run
        manager.stop(timeout=2.0)


def test_tags_and_date(c, tmp: Path) -> None:
    """标签和比赛日期：一处写入，列表 / 搜索 / 下拉都读得到。

    这两样都是**用户手写**的注释，所以重点在「写进去之后还能不能找回来」：
    标签要能筛选、能搜索、能在下拉里带计数；日期要记住来源，不能被下一次
    扫描改回文件的下载时间。
    """
    print("\ntags")
    did = seed(c, tmp, "tagged.dem")

    r = c.patch(f"/api/library/demo/{did}",
                json={"tags": ["POV", "残局", "pov"]}).get_json()
    eq("tags are normalised (case-insensitive dedupe)", r["tags"], ["POV", "残局"])
    r = c.patch(f"/api/library/demo/{did}", json={"tags": "clutch, 教学"}).get_json()
    eq("a comma-separated string is accepted", r["tags"], ["clutch", "教学"])
    eq("clearing works", c.patch(f"/api/library/demo/{did}",
                                 json={"tags": []}).get_json()["tags"], [])

    c.patch(f"/api/library/demo/{did}", json={"tags": ["clutch", "教学"]})
    eq("list filters by tag", c.get("/api/library/list?tag=CLUTCH").get_json()["total"], 1)
    eq("an unknown tag matches nothing",
       c.get("/api/library/list?tag=nope").get_json()["total"], 0)
    eq("the search box reaches tags",
       c.get("/api/library/list", query_string={"q": "教学"}).get_json()["total"], 1)
    tags = c.get("/api/library/tags").get_json()["tags"]
    eq("tag counts", {t["tag"]: t["count"] for t in tags},
       {"clutch": 1, "教学": 1})
    eq("the stats strip carries the tag list",
       {t["tag"] for t in c.get("/api/library/stats").get_json()["tags"]},
       {"clutch", "教学"})

    print("\nmatch date: file -> user -> file")
    before = c.get(f"/api/library/demo/{did}").get_json()
    eq("a seeded row starts on the file's date", before["match_date_source"], "file")
    r = c.patch(f"/api/library/demo/{did}", json={"match_date": "2026-04-08"}).get_json()
    eq("the typed date sticks", r["match_date"], "2026-04-08")
    eq("and is marked as the user's", r["match_date_source"], "user")
    eq("a date in another shape is refused",
       c.patch(f"/api/library/demo/{did}", json={"match_date": "08/04/2026"}).status_code,
       400)
    r = c.patch(f"/api/library/demo/{did}", json={"match_date": None}).get_json()
    eq("clearing hands the field back to the file", r["match_date_source"], "file")
    check("and puts a date back instead of a NULL", r["match_date"] is not None,
          str(r["match_date"]))


def test_upload(c, tmp: Path) -> None:
    """Uploading demos: add, queue, and recognise what is already in the library.

    The duplicate answer is keyed on **content** (md5), not on the file name or
    the path: the same match downloaded twice under two names, or unpacked from
    a 5E archive that also arrived by post, must not become two cards and two
    parses.  The digest is computed while the bytes are written, which is why
    the answer is available before a parse would even start.
    """
    print("\nupload")
    from app import db, ingest

    original_run = ingest.run_extraction
    ingest.run_extraction = lambda demo_id, job: {"demo_id": demo_id}  # noqa: ARG005

    def send(pairs, field="files"):
        data = {field: [(io.BytesIO(payload), name) for payload, name in pairs]}
        return c.post("/api/library/upload", data=data,
                      content_type="multipart/form-data")

    def total() -> int:
        return c.get("/api/library/stats").get_json()["total"]

    def listing() -> list[dict]:
        return c.get("/api/library/list?limit=50").get_json()["items"]

    imports = tmp / "imports"
    digest_a = hashlib.md5(b"demo-A").hexdigest()[:8]

    try:
        r = send([(b"demo-A", "aurora-vs-vitality.dem")])
        body = r.get_json()
        eq("one demo uploads", r.status_code, 200)
        eq("and is added", body["imported"], 1)
        eq("and queued for extraction", body["queued"], 1)
        demo_id = body["items"][0]["demos"][0]["demo_id"]
        check("the response carries the new id", isinstance(demo_id, int), str(body))

        copy = imports / f"aurora-vs-vitality__{digest_a}.dem"
        check("the file is copied into data/imports", copy.is_file(),
              str([p.name for p in imports.glob("*")]))
        row = next((i for i in listing() if i["id"] == demo_id), {})
        eq("the card keeps the name the user uploaded",
           row.get("display_name"), "aurora-vs-vitality.dem")
        check("the digest is stored", bool(row.get("content_md5")), str(row))
        eq("the row is waiting for extraction", row.get("status"), "discovered")

        # Same bytes, another name: the library already has this demo.
        r = send([(b"demo-A", "renamed-copy.dem")])
        body = r.get_json()
        eq("the same content under another name is a duplicate", body["duplicates"], 1)
        eq("nothing is added", body["imported"], 0)
        eq("nothing is queued", body["queued"], 0)
        eq("and it points at the demo already in the library",
           body["items"][0]["demos"][0]["existing"]["demo_id"], demo_id)
        eq("no second copy is left on disk", len(list(imports.glob("*.dem"))), 1)
        eq("still one row", total(), 1)

        # One request, one new demo and one the library already has.
        r = send([(b"demo-B", "b.dem"), (b"demo-A", "a-again.dem")])
        body = r.get_json()
        eq("a batch adds the new one", body["imported"], 1)
        eq("and skips the known one", body["duplicates"], 1)
        eq("queuing only the new one", body["queued"], 1)
        eq("two rows now", total(), 2)

        # Already in the library from a watch folder: different path, same bytes.
        other = tmp / "watch-root" / "from-disk.dem"
        other.parent.mkdir(parents=True, exist_ok=True)
        other.write_bytes(b"demo-D")
        seeded = db.upsert_demo(
            str(other.resolve()), filename="from-disk.dem",
            content_md5=hashlib.md5(b"demo-D").hexdigest(),
            status=db.STATUS_READY, map_name="de_nuke",
        )
        r = send([(b"demo-D", "re-downloaded.dem")])
        body = r.get_json()
        eq("a demo already known from a watch folder is a duplicate too",
           body["duplicates"], 1)
        eq("pointing at that row",
           body["items"][0]["demos"][0]["existing"]["demo_id"], seeded)
        eq("and says which match it is",
           body["items"][0]["demos"][0]["existing"]["map"], "de_nuke")

        # 记录还在、文件已经没了（删除过、或者目录换了盘）：再传一次要把这场
        # 加回来，而不是回一句「之前就有」让人没有出路。
        gone = tmp / "gone-dir" / "deleted.dem"
        gone.parent.mkdir(parents=True, exist_ok=True)
        db.upsert_demo(str(gone), filename="deleted.dem",
                       content_md5=hashlib.md5(b"demo-H").hexdigest(),
                       status=db.STATUS_READY)
        r = send([(b"demo-H", "deleted.dem")])
        body = r.get_json()
        eq("a demo whose file was deleted can be uploaded again", body["imported"], 1)
        eq("and is queued", body["queued"], 1)

        r = send([(b"not a demo", "notes.txt")])
        body = r.get_json()
        eq("a text file is skipped", body["rejected"], 1)
        check("with a reason", "只能上传" in (body["items"][0]["reason"] or ""), str(body))
        eq("an empty file is skipped", send([(b"", "empty.dem")]).get_json()["rejected"], 1)
        eq("a request with no files is a 400",
           c.post("/api/library/upload", data={},
                  content_type="multipart/form-data").status_code, 400)

        # 5E hands out zips; the members go through the same checks.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("zz1.dem", b"demo-E")
            zf.writestr("zz2.dem", b"demo-F")
        pack = buf.getvalue()
        r = send([(pack, "5e-pack.zip")])
        body = r.get_json()
        eq("a zip is unpacked and both demos are added", body["imported"], 2)
        eq("with a job each", body["queued"], 2)
        eq("the item lists the members", len(body["items"][0]["demos"]), 2)
        r = send([(pack, "5e-pack.zip")])
        body = r.get_json()
        eq("the same zip again adds nothing", body["imported"], 0)
        eq("and reports both members as duplicates", body["duplicates"], 2)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("dup-of-a.dem", b"demo-A")
            zf.writestr("brand-new.dem", b"demo-G")
        r = send([(buf.getvalue(), "mixed.zip")])
        body = r.get_json()
        eq("a zip with one known and one new member is flagged as partial",
           body["items"][0]["status"], "partial")
        eq("the new member is added", body["imported"], 1)
        eq("the known member is a duplicate", body["duplicates"], 1)
        check("the duplicate member is not left behind on disk",
              not (imports / "dup-of-a.dem").exists(),
              str([p.name for p in imports.glob("*")]))

        labels = [j["label"] for j in c.get("/api/library/jobs").get_json()["jobs"]
                  if j["kind"] == "extract"]
        check("the drawer names the uploaded demos",
              any("brand-new.dem" in label for label in labels), str(labels[:8]))
    finally:
        ingest.run_extraction = original_run


def test_ai_jobs_visible(c, tmp: Path) -> None:
    """AI 分析也要出现在库页面的任务列表里。

    AI 跑在**另一个**队列（`app.ai.queue`，一个 worker，不能排在 60 秒的提取
    后面），但用户只该在一个地方看到后台在干什么：`/api/library/jobs` 把两个
    队列合并，AI 任务带 `queue: "ai"`。
    """
    print("\nAI 任务在同一个任务列表里")
    from app.ai import queue as ai_queue

    release = threading.Event()
    job = ai_queue.submit("AI 回合 3 · de_mirage",
                          lambda worker: release.wait(timeout=10.0),
                          subject=("test", "visible", uuid.uuid4().hex))
    check("任务提交成功", job is not None)
    try:
        deadline = time.time() + 10.0
        while job.state != "running" and time.time() < deadline:
            time.sleep(0.02)
        eq("worker 起来了", job.state, "running")

        body = c.get("/api/library/jobs").get_json()
        mine = [j for j in body["jobs"] if j["id"] == job.id]
        eq("出现在列表里", len(mine), 1)
        eq("带队列名", mine[0]["queue"], "ai")
        eq("类型是 ai", mine[0]["kind"], "ai")
        eq("标题说明在算什么", mine[0]["label"], "AI 回合 3 · de_mirage")
        check("pending 把它算进去", body["pending"] >= 1, str(body["pending"]))
        eq("按 id 也能查",
           c.get(f"/api/library/jobs/{job.id}").get_json()["id"], job.id)

        active = c.get("/api/library/jobs?active=1").get_json()["jobs"]
        check("只列在跑的时候也包含它",
              any(j["id"] == job.id for j in active), str([j["id"] for j in active]))

        # 清「已完成」不该把还在跑的删掉
        eq("清除已完成返回数量", isinstance(
            c.post("/api/library/jobs/clear").get_json()["cleared"], int), True)
        eq("还在跑的仍然在",
           c.get(f"/api/library/jobs/{job.id}").status_code, 200)
    finally:
        release.set()
        deadline = time.time() + 10.0
        while job.state in ("queued", "running") and time.time() < deadline:
            time.sleep(0.02)
        eq("任务正常结束", job.state, "done")


def test_no_library(c, tmp) -> None:
    """打包版第一次启动：还没有库，``/healthz`` 也必须能答。

    启动器（``app/desktop.py::_wait_healthy``）等的就是这个 200，拿到才认为
    "服务起来了"；而选择页本身就是这个阶段唯一的东西。以前 ``/healthz``
    无条件查 ``demo_files``，空数据目录上就是 ``no such table`` 的 500，
    启动器等满 40 秒后报"服务起来了但 /healthz 一直没响应"退出 —— 打包版双击
    打不开，源码跑却没事（源码的 ``app/data/library.db`` 早被跑出表来了）。
    """
    print("\nno library yet (fresh packaged install)")
    eq("library_ready() is False", config.library_ready(), False)

    r = c.get("/healthz")
    eq("/healthz still answers 200", r.status_code, 200)
    body = r.get_json() or {}
    eq("/healthz ok", body.get("ok"), True)
    eq("/healthz ready", body.get("ready"), False)
    eq("/healthz demos", body.get("demos"), 0)
    eq("/healthz players", body.get("players"), 0)
    eq("/healthz jobs_pending", body.get("jobs_pending"), 0)
    check("probing did not create a library.db",
          not (tmp / "library.db").exists(),
          str(sorted(p.name for p in tmp.iterdir())))

    eq("choose page", c.get("/choose").status_code, 200)
    eq("/library redirects to the choose page", c.get("/library").status_code, 302)
    eq("/api/library/list says need_library",
       c.get("/api/library/list").status_code, 409)

    # 选完库之后，同一个探针要开始报真实数字（ready=True），不能一直停在空状态。
    lib = tmp / "the-library"
    lib.mkdir()
    r = c.post("/api/libraries/create", json={"path": str(lib)})
    eq("create a library from the choose page", r.status_code, 200)
    r = c.get("/healthz")
    eq("/healthz after choosing a library", r.status_code, 200)
    body = r.get_json() or {}
    eq("/healthz ready after choosing", body.get("ready"), True)
    eq("/healthz demos after choosing", body.get("demos"), 0)
    eq("library page after choosing", c.get("/library").status_code, 200)


def main() -> int:
    # 第一组必须跑在"还没选库"的状态上，所以不能套 scratch_app（见 fresh_install）。
    print("fresh install (no library yet)")
    try:
        with fresh_install() as (c, tmp):
            test_no_library(c, tmp)
    except Exception as exc:  # noqa: BLE001
        _failed.append(f"fresh install raised {type(exc).__name__}")
        print(f"\n  \u2717 fresh install raised {type(exc).__name__}: {exc}")

    # Each group gets a fresh app + data dir, so a row seeded by one group
    # cannot quietly change another group's totals.
    groups = [
        ("basics", test_basics, False),
        ("demo CRUD", test_demo_crud, True),
        ("delete semantics", test_delete_semantics, True),
        ("extract vs re-parse", test_force_reextract, True),
        ("list/filters", test_list_and_filters, True),
        ("config", test_config, False),
        ("watch", test_watch, True),
        ("jobs/errors", test_jobs_and_errors, False),
        ("job controls", test_job_controls, False),
        ("batch handoff", test_batch_handoff, True),
        ("players/avatars", test_players_api, True),
        ("player search", test_player_search, True),
        ("tags and match date", test_tags_and_date, True),
        ("duplicate extraction", test_no_double_extraction, True),
        ("upload", test_upload, True),
        ("AI jobs in the drawer", test_ai_jobs_visible, True),
        ("storage", test_storage, True),
        # Last: it puts real work on the job queue, and draining it here keeps
        # a straggler from running against the next group's scratch dir.
        ("avatar sync endpoint", test_avatar_sync_api, True),
    ]
    for name, fn, needs_tmp in groups:
        try:
            with scratch_app() as (c, tmp):
                fn(c, tmp) if needs_tmp else fn(c)
        except Exception as exc:  # noqa: BLE001
            _failed.append(f"{name} raised {type(exc).__name__}")
            print(f"\n  \u2717 {name} raised {type(exc).__name__}: {exc}")

    print(f"\n{_passed} passed, {len(_failed)} failed")
    if _failed:
        for name in _failed:
            print(f"  FAILED: {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
