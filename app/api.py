"""
HTTP API for the demo library.

Registered as a blueprint on the app built by :mod:`app.server`, which also
mounts the existing visualizer.  Everything lives under ``/api/library`` so it
cannot collide with the visualizer's own ``/api/*`` routes.

The one endpoint that reaches across the boundary is ``POST /api/library/open``:
it turns a library selection into a *batch* and returns the URL of the replay
page.  The replay page then loads each demo through the visualizer's existing
``POST /api/load``, so nothing about the replay data path changes.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from flask import Blueprint, jsonify, request, send_file

from . import (
    avatars, config, db, ingest, jobs, metadata, radar, storage, uploads, watched,
    watcher,
)

bp = Blueprint(
    "library",
    __name__,
    static_folder=str(Path(__file__).resolve().parent / "static"),
    static_url_path="/lib-static",
    template_folder=str(Path(__file__).resolve().parent / "templates"),
)


# ── batches: a library selection handed to the replay page ───────────────────

_batches: dict[str, dict[str, Any]] = {}
_batch_lock = threading.Lock()
_BATCH_TTL = 6 * 3600


def _prune_batches() -> None:
    cutoff = time.time() - _BATCH_TTL
    with _batch_lock:
        for key in [k for k, v in _batches.items() if v["created"] < cutoff]:
            _batches.pop(key, None)


def _batch_view(batch_id: str) -> Optional[dict[str, Any]]:
    with _batch_lock:
        batch = _batches.get(batch_id)
        if batch is None:
            return None
        items = []
        for item in batch["items"]:
            row = db.get_demo(item["demo_id"])
            if row is None:
                continue
            csz = row.get("csz_path")
            ready = bool(csz) and Path(csz).is_file()
            # 提取失败是**终态**：`ready` 永远是 false，前端若只看它就会一直转圈
            # 等一个不会再来的文件。#19 第二条说的就是这一种。
            # 还没就绪也还没失败（待入库 / 提取中，包括"刚被 /api/library/open
            # 排上队"的）一律是 pending —— 那种条目马上就要开始提取了。
            status = row["status"]
            if ready:
                state = "ready"
            elif status == db.STATUS_ERROR:
                state = "failed"
            else:
                state = "pending"
            items.append({
                "demo_id": row["id"],
                "name": row.get("display_name") or row["filename"],
                "filename": row["filename"],
                "map": row.get("map_name"),
                "status": status,
                "status_label": row["status_label"],
                "error_msg": row.get("error_msg"),
                "ready": ready,
                "state": state,
                "csz_path": csz if ready else None,
                "source": row.get("source"),
                "date": row.get("match_date"),
                "rounds": row.get("total_rounds"),
                "team_a_name": row.get("team_a_name"),
                "team_b_name": row.get("team_b_name"),
                "team_a_score": row.get("team_a_score"),
                "team_b_score": row.get("team_b_score"),
                "thumb": f"/api/library/thumb/{row['id']}" if row.get("thumb_path") else None,
            })
        return {"batch_id": batch_id, "created": batch["created"], "items": items}


# ── helpers ──────────────────────────────────────────────────────────────────


def _bad(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


def _int_arg(name: str, default: int) -> int:
    try:
        return int(request.args.get(name, default))
    except (TypeError, ValueError):
        return default


def _body() -> dict[str, Any]:
    return request.get_json(silent=True) or {}


# ── avatars / players ────────────────────────────────────────────────────────
#
# The list endpoint ships the avatars it can already serve, so a card never has
# to make ten extra round trips.  Only players with a cached picture are listed;
# everything else falls back to an initial, which is also what happens when the
# machine cannot reach Steam at all.


def _avatar_view(row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not row:
        return None
    path = row.get("file_path")
    has_file = bool(path) and Path(path).is_file()
    buster = ""
    if has_file:
        try:
            buster = f"?v={int(Path(path).stat().st_mtime)}"
        except OSError:
            buster = ""
    return {
        "steamid": row.get("steamid"),
        "persona": row.get("persona_name") or None,
        "status": row.get("status"),
        "error": row.get("error_msg"),
        "fetched_at": row.get("fetched_at"),
        "url": f"/api/library/avatar/{row['steamid']}{buster}" if has_file else None,
    }


def _avatars_for(steamids: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sid, row in db.avatars_for(steamids).items():
        view = _avatar_view(row)
        if view and view["url"]:
            out[sid] = view
    return out


def _roster_ids(items: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    for item in items:
        for player in (item.get("players") or []):
            sid = str(player.get("steamid") or "")
            if sid:
                ids.append(sid)
    return ids


def _mark_watched(players: list[dict[str, Any]]) -> None:
    """Flag the players the watched list matches (SteamID first, then name).

    Same rule as the library's ``watched_json`` highlight -- one implementation
    in :mod:`app.watched`, so the three pages cannot disagree about who is
    "watched".  A SteamID64 entry follows the *account*, which is what makes a
    player followed on 5E stay followed when the same account shows up on
    another platform under a different in-game name.
    """
    entries = config.Config().get("watched_players") or []
    for player in players:
        player["watched"] = watched.is_watched(
            entries,
            name=player.get("name"),
            steamid=player.get("steamid"),
        )


# ── library rows ─────────────────────────────────────────────────────────────


@bp.get("/api/library/list")
def api_list():
    statuses = [s for s in (request.args.get("status") or "").split(",") if s]
    sources = [s for s in (request.args.get("source") or "").split(",") if s]
    result = db.list_demos(
        q=(request.args.get("q") or "").strip() or None,
        statuses=statuses,
        sources=sources,
        map_name=(request.args.get("map") or "").strip() or None,
        tag=(request.args.get("tag") or "").strip() or None,
        player=(request.args.get("player") or "").strip() or None,
        steamid=(request.args.get("steamid") or "").strip() or None,
        watched_only=request.args.get("watched") == "1",
        sort=request.args.get("sort") or "library",
        limit=_int_arg("limit", 60),
        offset=_int_arg("offset", 0),
    )
    result["avatars"] = _avatars_for(_roster_ids(result["items"]))
    return jsonify(result)


@bp.get("/api/library/stats")
def api_stats():
    return jsonify(db.stats())


@bp.get("/api/library/tags")
def api_tags():
    """Every tag in the library with its match count, for the filter dropdown.

    Computed from the rows rather than kept in a table of its own: a tag only
    exists because some demo carries it, and a counter that can disagree with
    the rows is a counter that will.
    """
    return jsonify({"tags": db.distinct_tags()})


@bp.get("/api/library/demo/<int:demo_id>")
def api_demo(demo_id: int):
    row = db.get_demo(demo_id)
    if row is None:
        return _bad("demo 不存在", 404)
    row["thumb_url"] = f"/api/library/thumb/{demo_id}" if row.get("thumb_path") else None
    row["csz_exists"] = bool(row.get("csz_path")) and Path(row["csz_path"]).is_file()
    return jsonify(row)


#: Fields a user may edit by hand.  Anything else in a PATCH body is ignored.
_EDITABLE = {
    "display_name": 512,
    "remark": 4000,
    "source": 64,
    "team_a_name": 128,
    "team_b_name": 128,
    "match_date": 32,
}

#: The one shape a hand-typed match date may take.  The card edits it with a
#: date input, so anything else arrived from a script and is worth rejecting
#: rather than storing a string the sort by date cannot order.
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


@bp.patch("/api/library/demo/<int:demo_id>")
def api_update(demo_id: int):
    row = db.get_demo(demo_id)
    if row is None:
        return _bad("demo 不存在", 404)
    body = _body()
    updates: dict[str, Any] = {}
    for field, limit in _EDITABLE.items():
        if field not in body:
            continue
        value = body[field]
        if value is None:
            updates[field] = None
            continue
        text = str(value).strip()
        if len(text) > limit:
            return _bad(f"{field} 超长（最多 {limit} 字）")
        updates[field] = text or None

    # Tags are a *list* on the wire (the card edits chips), and a normalised list
    # in the row: dedupe, trim, cap.  A comma-separated string is accepted too,
    # because that is what a hand-written request and a pasted line look like.
    if "tags" in body:
        updates["tags"] = db.normalize_tags(body["tags"])

    # A manually typed date is the only thing that outranks the file's mtime.
    # Clearing it hands the field back to the file, which is what the field meant
    # before the user touched it -- leaving a NULL behind would relabel the row
    # "no date" instead of "download time".
    if "match_date" in updates:
        if updates["match_date"]:
            if not _DATE_RE.fullmatch(updates["match_date"]):
                return _bad("match_date 要写成 YYYY-MM-DD")
            updates["match_date_source"] = "user"
        else:
            updates["match_date_source"] = "file"
            path = row.get("path")
            if path and Path(path).is_file():
                updates["match_date"] = metadata.match_date_from_file(Path(path))

    # Swapping the two score columns is a common correction, so accept it here
    # rather than making the UI do two round trips.
    if body.get("swap_teams"):
        updates["team_a_name"] = row.get("team_b_name")
        updates["team_b_name"] = row.get("team_a_name")
        updates["team_a_score"] = row.get("team_b_score")
        updates["team_b_score"] = row.get("team_a_score")

    if not updates:
        return _bad("没有可更新的字段")
    db.update_demo(demo_id, **updates)
    return jsonify(db.get_demo(demo_id))


@bp.delete("/api/library/demo/<int:demo_id>")
def api_delete(demo_id: int):
    """Remove a library row and the files the library owns for it.

    Nothing outside the library is ever touched: the user's own ``.dem`` stays
    exactly where it is.  That is the whole point of "the library only keeps
    what it derives" -- deleting a row must never delete a match the user
    downloaded once and cannot get back.

    The row's ``.csz``, thumbnail, AI cache and (when "复制 demo" was on) the
    copy inside ``demos/`` go with it.  ``csz_removed`` / ``demo_removed`` are
    False when another row still points at the same file.
    """
    row = db.get_demo(demo_id)
    if row is None:
        return _bad("demo 不存在", 404)

    removed = db.delete_demo(demo_id)
    if removed is None:
        return _bad("删除失败", 500)
    csz_removed = ingest.delete_csz_if_unreferenced(removed.get("csz_path"))
    demo_removed = ingest.delete_demo_file_if_unreferenced(removed)

    thumb_removed = False
    thumb = removed.get("thumb_path")
    if thumb:
        thumb_file = Path(thumb)
        thumb_removed = thumb_file.is_file()
        try:
            thumb_file.unlink(missing_ok=True)
        except OSError:
            thumb_removed = False

    return jsonify({
        "deleted": demo_id,
        "csz_removed": csz_removed,
        "demo_removed": demo_removed,
        "thumb_removed": thumb_removed,
    })


@bp.get("/api/library/thumb/<int:demo_id>")
def api_thumb(demo_id: int):
    row = db.get_demo(demo_id)
    if row is None:
        return _bad("demo 不存在", 404)
    path = row.get("thumb_path")
    # 老库里的 PNG 缩略图（一场 ~170 KB）在第一次请求时换成 WebP（~35 KB）：
    # 同样的像素，只是重新编码。行里的 thumb_path 跟着改，所以只做一次；并发
    # 的另一个请求会直接看到 .webp，转换失败则原样发 PNG。
    upgraded = ingest.legacy_thumb_path(Path(path)) if path else None
    if upgraded is not None:
        if str(upgraded) != path:
            db.update_demo(demo_id, thumb_path=str(upgraded))
        path = str(upgraded)
    if request.args.get("rebuild") == "1" or not path or not Path(path).is_file():
        job = jobs.manager.submit(
            "thumb",
            f"重建缩略图 #{demo_id}",
            lambda j, i=demo_id: ingest.refresh_metadata(i, j),
        )
        return _bad(f"缩略图不存在，已提交重建任务 {job.id}", 404)
    mime = "image/webp" if Path(path).suffix.lower() == ".webp" else "image/png"
    resp = send_file(path, mimetype=mime, conditional=True)
    resp.headers["Cache-Control"] = "public, max-age=300"
    return resp


# ── players ──────────────────────────────────────────────────────────────────
#
# A player page is three reads: the totals, the per-map split, and the match
# list -- the last of which is just the library query with an exact roster
# filter, so a profile can reuse every filter the library already has.


@bp.get("/api/library/players")
def api_players():
    cfg = config.Config()
    result = db.list_players(
        q=(request.args.get("q") or "").strip() or None,
        watched_names=(cfg.get("watched_players") or [])
        if request.args.get("watched") == "1" else None,
        sort=request.args.get("sort") or "matches",
        limit=_int_arg("limit", 60),
        offset=_int_arg("offset", 0),
    )
    _mark_watched(result["items"])
    result["avatars"] = _avatars_for([p["steamid"] for p in result["items"]])
    result["watched_players"] = cfg.get("watched_players") or []
    result["avatar_stats"] = db.avatar_stats()
    return jsonify(result)


@bp.get("/api/library/players/search")
def api_players_search():
    """Ranked candidates for the player search box.

    Separate from ``/api/library/players?q=`` on purpose: that one filters the
    grid and has to stay consistent with its own total, this one only has to
    put the right few names at the top.
    """
    q = (request.args.get("q") or "").strip()
    limit = max(1, min(_int_arg("limit", 8), 30))
    items = db.search_players(q, limit=limit)
    _mark_watched(items)
    return jsonify({
        "q": q,
        "items": items,
        "avatars": _avatars_for([p["steamid"] for p in items]),
    })


@bp.get("/api/library/players/<steamid>")
def api_player(steamid: str):
    row = db.get_player(steamid)
    if row is None:
        return _bad("没有这个玩家的记录", 404)
    _mark_watched([row])
    return jsonify({
        "player": row,
        "maps": db.player_maps(steamid),
        "name_history": db.player_names(steamid),
        "avatar": _avatar_view(db.get_avatar(steamid)),
        "demos": db.list_demos(steamid=steamid, limit=1)["total"],
    })


@bp.patch("/api/library/players/<steamid>")
def api_player_update(steamid: str):
    """Follow or unfollow this player's **Steam account**.

    Following writes the SteamID64, not the in-game name.  That is the whole
    point of the change: the same account plays under different names on
    different platforms, and a name-only list followed the person on whichever
    platform happened to use that name.  The name form still works (it is what
    a user types by hand in Settings) and is matched as a substring, so old
    entries and half-typed ones keep their behaviour.

    Unfollowing drops the SteamID entry, and also an exact-name entry -- an
    install from before this change has only the name.  A *partial* entry the
    user typed by hand ("Zyw") is left alone and the response reports the
    player as still watched rather than pretending the follow is gone.
    """
    row = db.get_player(steamid)
    if row is None:
        return _bad("没有这个玩家的记录", 404)
    body = _body()
    if "watched" not in body:
        return _bad("没有可更新的字段")
    sid = str(row.get("steamid") or steamid).strip()
    name = str(row.get("name") or "").strip()
    if not sid and not name:
        return _bad("这个玩家没有可用的名字或 SteamID")

    cfg = config.Config()
    entries = [str(w).strip() for w in (cfg.get("watched_players") or []) if str(w).strip()]
    if body["watched"]:
        if sid and sid not in entries:
            entries.append(sid)
        # No SteamID at all (a hand-edited row): fall back to the name, which
        # is the old behaviour and still better than silently doing nothing.
        elif not sid and name.lower() not in {e.lower() for e in entries}:
            entries.append(name)
    else:
        entries = [
            e for e in entries
            if e != sid and not (not watched.is_steamid(e) and e.lower() == name.lower())
        ]
    cfg.update({"watched_players": entries})
    watcher.watcher.poke()
    # The library cards read a per-row copy of the match, so following from a
    # profile has to refresh it too -- otherwise unfollowing here leaves the
    # old matches highlighted on the library page with nothing to explain it.
    resynced = ingest.resync_watched()

    return jsonify({
        "watched": watched.is_watched(entries, name=name, steamid=sid),
        "watched_players": entries,
        "watched_resynced": resynced,
    })


@bp.post("/api/library/avatars/sync")
def api_avatars_sync():
    """Queue a Steam avatar lookup.

    No ``steamids`` means every player in the library.  When a sync is already
    queued or running this returns ``queued: false`` and folds the request into
    a follow-up run, so a caller never has to poll and retry.
    """
    body = _body()
    raw = body.get("steamids")
    if raw is not None and not isinstance(raw, list):
        return _bad("steamids 必须是数组")
    clean = None
    if isinstance(raw, list) and raw:
        clean = [str(s).strip() for s in raw if str(s or "").strip()][:200]
    job_id = avatars.queue_sync(clean, force=bool(body.get("force")))
    return jsonify({
        "job_id": job_id,
        "queued": job_id is not None,
        "note": None if job_id else "已有同步任务在跑，完成后会再跑一轮",
    })


@bp.get("/api/library/avatar/<steamid>")
def api_avatar(steamid: str):
    path = avatars.local_avatar(steamid)
    if path is None:
        return _bad("没有这个玩家的头像", 404)
    resp = send_file(path, conditional=True)
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


# ── extraction ───────────────────────────────────────────────────────────────


@bp.post("/api/library/extract")
def api_extract():
    """Queue extraction. ``{"force": true}`` re-parses instead of refreshing.

    Without ``force`` a row that already has a ``.csz`` only gets its metadata
    re-derived from that file -- cheap, but it ignores the sampling settings,
    so it cannot be used to re-extract after changing them.
    """
    body = _body()
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids:
        return _bad("ids 必须是非空数组")
    clean: list[int] = []
    for raw in ids[:200]:
        try:
            clean.append(int(raw))
        except (TypeError, ValueError):
            continue
    if not clean:
        return _bad("没有有效的 demo id")
    already: list[int] = []
    job_ids = ingest.queue_extraction(clean, force=bool(body.get("force")),
                                      skipped=already)
    if not job_ids:
        if already:
            # Not an error: the very same click twice, or a scan that already
            # picked this row up.  Saying "queued 0" with a reason is more
            # useful than a 400 that reads like the demo does not exist.
            return jsonify({
                "queued": 0, "job_ids": [], "already_queued": len(already),
                "note": "已经在队列里了，等它跑完",
            })
        # Every id was unknown.  Silently returning "queued: 0" makes a scripted
        # caller think it worked, and the UI would print "已排队 0 个".
        return _bad("没有可提取的 Demo", 400)
    return jsonify({"queued": len(job_ids), "job_ids": job_ids,
                    "already_queued": len(already)})


@bp.post("/api/library/demo/<int:demo_id>/refresh")
def api_refresh(demo_id: int):
    if db.get_demo(demo_id) is None:
        return _bad("demo 不存在", 404)
    job = jobs.manager.submit(
        "refresh", f"刷新 #{demo_id}", lambda j: ingest.refresh_metadata(demo_id, j)
    )
    return jsonify({"job_id": job.id})


# ── 一键分析：把库里还没算完的每一场补齐（传统 + AI）────────────────────────
#
# 回放页和两个统计页都是"点哪算哪"，第一次冷分析一个回合要十几秒、一整场要
# 几分钟。这两个接口把"库里还缺传统统计或 AI 统计的 Demo"一次排进后台，算完就
# 落盘，之后点开任何一场 / 任何人的档案都是现成的。
#
# 库页面和玩家索引页顶栏是**同一个按钮**，打的也是这两条接口 —— 两个入口只有
# 一份实现（app/analysis.py），不会一个补了传统、另一个没补。


@bp.get("/api/library/analysis")
def api_analysis_status():
    """还差几场、缺传统 / 缺 AI 各几场、批量任务在不在跑。

    只碰文件系统，不加载权重、不解码 `.csz`：两个页面一打开就会问，这里不能有
    秒级的 import。
    """
    from . import analysis

    resp = jsonify(analysis.status(stride=request.args.get("stride", type=int)))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.post("/api/library/analysis/prewarm")
def api_analysis_prewarm():
    """把库里还没分析完的每一场排进「一键分析」：先补传统统计，再补 AI 统计。

    连点两下返回同一个 `job_id`（`already: true`）；全都齐了就 `job_id: null`。
    没有权重 / 没装 torch 时**不报错**，只补传统统计并在结果里写明 AI 跳过
    （传统统计不依赖模型）。
    """
    from . import analysis

    return jsonify(analysis.queue_batch(stride=request.args.get("stride", type=int)))


# ── upload ───────────────────────────────────────────────────────────────────


@bp.post("/api/library/upload")
def api_upload():
    """Take ``.dem`` / ``.zip`` files from the browser and add them to the library.

    The files land in ``data/imports`` and are queued for extraction; the reply
    describes every file individually so the page can show what happened to
    each one.  A demo whose *content* is already in the library is reported as
    ``duplicate`` and is not copied or parsed a second time -- see
    :mod:`app.uploads` for why the digest is computed while the bytes stream in.
    """
    length = request.content_length or 0
    if length > uploads.MAX_REQUEST_BYTES:
        # Refuse before reading the body: a 10 GB selection should not have to
        # reach the disk to learn it is too big.
        return _bad(f"一次最多上传 {uploads.MAX_REQUEST_BYTES >> 30} GB", 413)

    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return _bad("没有收到文件", 400)
    return jsonify(uploads.import_uploads(files))


# ── open in the replay page ──────────────────────────────────────────────────


@bp.post("/api/library/open")
def api_open():
    """Turn a selection into a replay batch.

    Missing ``.csz`` files are queued for extraction, so the replay page can
    show the whole selection immediately and enable each entry as it lands.
    """
    body = _body()
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids:
        return _bad("ids 必须是非空数组")

    clean: list[int] = []
    for raw in ids[:100]:
        try:
            clean.append(int(raw))
        except (TypeError, ValueError):
            continue
    if not clean:
        return _bad("没有有效的 demo id")

    rows = [(i, db.get_demo(i)) for i in clean]
    rows = [(i, r) for i, r in rows if r is not None]
    if not rows:
        # Otherwise this builds an empty batch and sends the browser to a replay
        # page with nothing in it, which looks like the app is broken.
        return _bad("没有找到这些 Demo", 400)

    _prune_batches()
    batch_id = uuid.uuid4().hex[:12]
    with _batch_lock:
        _batches[batch_id] = {
            "created": time.time(),
            "items": [{"demo_id": i} for i, _ in rows],
        }

    missing = [
        i for i, row in rows
        if not row.get("csz_path") or not Path(row["csz_path"]).is_file()
    ]
    already: list[int] = []
    job_ids = ingest.queue_extraction(missing, skipped=already) if missing else []

    view = _batch_view(batch_id) or {"batch_id": batch_id, "items": []}
    return jsonify({
        **view,
        "queued": len(job_ids),
        "job_ids": job_ids,
        "already_queued": len(already),
        "replay_url": f"/replay?batch={batch_id}",
    })


@bp.get("/api/library/batch/<batch_id>")
def api_batch(batch_id: str):
    view = _batch_view(batch_id)
    if view is None:
        return _bad("批次不存在或已过期", 404)
    return jsonify(view)


# ── watch roots ──────────────────────────────────────────────────────────────


@bp.get("/api/library/watch")
def api_watch_status():
    return jsonify(watcher.watcher.status())


@bp.put("/api/library/watch")
def api_watch_update():
    body = _body()
    cfg = config.Config()
    patch: dict[str, Any] = {}

    if "roots" in body:
        roots = body["roots"]
        if not isinstance(roots, list):
            return _bad("roots 必须是数组")
        cleaned = []
        for raw in roots[:50]:
            if not isinstance(raw, dict) or not raw.get("path"):
                continue
            path = config.expand(str(raw["path"]))
            # Deliberately *not* required to exist.  A demo directory on an
            # external or network drive that is not mounted right now is a
            # normal thing to configure; the watcher simply skips it until it
            # reappears.  The UI probes the path first and tells the user how
            # many demos it found, so a typo is caught there.
            cleaned.append({
                "path": path,
                "depth": max(0, min(int(raw.get("depth", 2) or 0), 32)),
                "source": raw.get("source") or config.infer_source(path),
                "enabled": bool(raw.get("enabled", True)),
                "label": str(raw.get("label") or "")[:64],
            })
        patch["roots"] = None
        patch["watch_roots"] = cleaned

    for key, caster in (
        ("enabled", lambda v: bool(v)),
        ("interval", lambda v: max(1.0, min(float(v), 300.0))),
    ):
        if key in body:
            try:
                patch["watch_enabled" if key == "enabled" else "watch_interval_sec"] = caster(body[key])
            except (TypeError, ValueError):
                return _bad(f"{key} 取值无效")
    patch.pop("roots", None)

    if not patch:
        return _bad("没有可更新的字段")
    cfg.update(patch)
    watcher.watcher.restart()
    return jsonify(watcher.watcher.status())


@bp.post("/api/library/watch/inspect")
def api_watch_inspect():
    body = _body()
    path = body.get("path")
    if not path:
        return _bad("缺少 path")
    return jsonify(config.probe_path(str(path)))


@bp.get("/api/library/watch/suggest")
def api_watch_suggest():
    return jsonify({"suggestions": config.suggested_paths()})


@bp.post("/api/library/watch/scan")
def api_watch_scan():
    """Full manual scan. Skips the stability gate -- the user is asserting the
    files are complete -- and reports progress through the job queue.

    Whether the newly found demos are extracted follows the ``auto_extract``
    setting, so a manual scan and the background watcher behave identically.
    Pass ``extract`` explicitly to override it for one call.
    """
    body = _body()
    force = bool(body.get("force", True))
    cfg = config.Config()
    extract = body.get("extract")
    if extract is None:
        extract = bool(cfg.get("auto_extract", True))
    extract = bool(extract)

    def run(job: jobs.Job):
        def progress(msg: str, pct: Optional[float] = None) -> None:
            job.checkpoint()
            job.set_step(msg, pct)

        if force:
            # Register straight from a directory walk rather than through
            # poll(), so newly-dropped files are picked up on the first click.
            summary = ingest.scan_roots(
                progress=progress, checkpoint=job.checkpoint,
            )
        else:
            summary = watcher.watcher.poll(force=False)
        job.checkpoint()
        summary["extracted"] = extract
        new_ids = summary.get("new_ids") or []
        if new_ids and extract:
            # `new_ids` is not just "found this time": scan_roots also folds in
            # every row still without a .csz (work orphaned by a restart), which
            # includes the row the watcher queued a second ago.  queue_extraction
            # skips those, so report what actually got queued rather than
            # promising one job per id.
            already: list[int] = []
            job_ids = ingest.queue_extraction(new_ids, skipped=already)
            summary["job_ids"] = job_ids
            summary["already_queued"] = len(already)
            if job_ids:
                job.checkpoint()
                job.set_step(f"排队提取 {len(job_ids)} 个 demo…", 0.95)
            else:
                job.set_step("这些 Demo 已经在队列里了", 1.0)
        elif new_ids:
            job.set_step(f"已入库 {len(new_ids)} 个 demo（自动提取已关闭）", 1.0)
        return summary

    job = jobs.manager.submit("scan", "扫描监听目录", run)
    return jsonify({"job_id": job.id})


# ── storage ──────────────────────────────────────────────────────────────────


@bp.get("/api/library/storage")
def api_storage():
    return jsonify(storage.overview())


@bp.post("/api/library/storage/clean")
def api_storage_clean():
    """Wipe one or more caches.

    Refused while anything is running: an extraction writes its ``.csz`` at the
    end of a parse that can take half a minute, and deleting the directory
    underneath it would either fail the job or leave a file nobody points at.
    """
    body = _body()
    targets = body.get("targets")
    if not isinstance(targets, list) or not targets:
        return _bad("targets 必须是非空数组")
    # 两个队列都算：AI 分析正在读 .csz / 写缓存时清掉 csz 目录，这一回合就废了。
    if any(manager.has_active() for _, manager in _job_queues()):
        return _bad("有后台任务在跑，等它结束再清理", 409)
    try:
        result = storage.clean(targets)
    except ValueError as exc:
        return _bad(str(exc))
    return jsonify(result)


# ── config + jobs ────────────────────────────────────────────────────────────


@bp.get("/api/library/config")
def api_config_get():
    cfg = config.Config()
    data = cfg.all()
    data["sources"] = config.SOURCE_ORDER
    data["source_labels"] = config.SOURCE_LABELS
    data["sampling_label"] = cfg.sampling_label()
    data["maps_available"] = radar.available_maps()
    data["avatars"] = db.avatar_stats()
    data["library"] = _library_info()
    return jsonify(data)


def _library_info() -> dict[str, Any]:
    """当前打开的库：名字 + 文件夹。界面上标一下，免得两个窗口开着分不清。"""
    from . import library as _library

    try:
        marker = _library.read_marker(config.DATA_DIR) or {}
    except _library.LibraryError:
        marker = {}
    return {
        "name": str(marker.get("name") or config.DATA_DIR.name),
        "root": str(config.DATA_DIR),
    }


@bp.put("/api/library/config")
def api_config_put():
    body = _body()
    allowed = {
        "watched_players", "sampling", "auto_extract", "auto_ai", "auto_map_control", "copy_demo",
        "make_thumbnails", "watch_enabled", "watch_interval_sec",
        "fetch_avatars", "avatar_ttl_days", "extract_workers",
    }
    patch = {k: v for k, v in body.items() if k in allowed}
    if "watched_players" in patch:
        raw = patch["watched_players"]
        if not isinstance(raw, list):
            return _bad("watched_players 必须是数组")
        # 两种条目都收（SteamID64 或游戏内名字，见 app/watched.py），
        # 这里只做去空白、去重、去空行。
        cleaned: list[str] = []
        seen: set[str] = set()
        for entry in raw[:100]:
            text = str(entry).strip()
            key = watched.normalize(text)
            if not text or key in seen:
                continue
            seen.add(key)
            cleaned.append(text)
        patch["watched_players"] = cleaned
    if "sampling" in patch:
        s = patch["sampling"]
        if not isinstance(s, dict):
            return _bad("sampling 必须是对象")
        mode = s.get("mode", "tick")
        if mode not in ("tick", "interval", "stride"):
            return _bad("sampling.mode 只能是 tick / interval / stride")
    if "avatar_ttl_days" in patch:
        try:
            patch["avatar_ttl_days"] = max(1, min(int(patch["avatar_ttl_days"]), 365))
        except (TypeError, ValueError):
            return _bad("avatar_ttl_days 取值无效")
    if "extract_workers" in patch:
        raw = patch["extract_workers"]
        try:
            workers = int(raw)
        except (TypeError, ValueError):
            return _bad(
                f"extract_workers 必须是 {config.EXTRACT_WORKERS_MIN}–"
                f"{config.EXTRACT_WORKERS_MAX} 的整数"
            )
        if isinstance(raw, bool) or workers != raw or not (
            config.EXTRACT_WORKERS_MIN <= workers <= config.EXTRACT_WORKERS_MAX
        ):
            return _bad(
                f"extract_workers 必须是 {config.EXTRACT_WORKERS_MIN}–"
                f"{config.EXTRACT_WORKERS_MAX} 的整数"
            )
        patch["extract_workers"] = workers
    if not patch:
        return _bad("没有可更新的字段")
    cfg = config.Config()
    cfg.update(patch)
    if "extract_workers" in patch:
        # 不用重启：调大立即补起 worker，调小会让正在跑的自然结束，之后才按
        # 新上限派发。队列、暂停的 callable 和排序都留在原来的 manager 里。
        jobs.manager.set_workers(patch["extract_workers"])
    watcher.watcher.poke()
    data = cfg.all()
    if "watched_players" in patch:
        # Every existing row holds a copy of the old match, and the cards read
        # that copy.  Re-derive it here so the highlight follows the list
        # instead of waiting for a per-demo refresh.
        data["watched_resynced"] = ingest.resync_watched()
    return jsonify(data)


def _job_queues():
    """(名字, 管理器) —— 抽屉里要看到的**所有**后台队列。

    提取/扫描/头像/下载在 `app.jobs.manager`；AI 分析（单回合、整场统计、玩家
    数据）在 `app.ai.queue.manager`；两个页面的「一键分析」（传统 + AI）在
    `app.analysis.manager`（它只是在等 AI 队列，自己不算东西，只负责一场一场地
    把活交给它）。三个队列各有自己的 worker（AI 一算就是几分钟，不能排在 60 秒
    的提取后面），但用户只该在**一个**地方看到它们，所以列表和计数在这里合并。

    懒 import：`app.ai.queue` 只 import `app.jobs`，不会把 torch 拖进库页面的
    启动路径；`app.analysis` 同理（判断"有没有缓存"只碰文件系统）。
    """
    from . import analysis
    from .ai import queue as ai_queue

    return (
        ("extract", jobs.manager),
        ("ai", ai_queue.manager),
        ("analysis", analysis.manager),
    )


#: 抽屉里三个队列的固定展示顺序。优先级只在同一条队列内有意义：它们各有
#: 自己的 worker，会并行跑，把 AI 调到提取前面并不会让它更早开始。
_JOB_QUEUE_ORDER = {"extract": 0, "ai": 1, "analysis": 2}


def _job_sort_key(job: dict[str, Any]) -> tuple:
    """运行中置顶；然后暂停、排队（同队列按优先级＋提交顺序）、已结束。"""
    state = job.get("state")
    queue_order = _JOB_QUEUE_ORDER.get(job.get("queue"), 99)
    if state in ("running", "cancelling"):
        return (0, queue_order, -(job.get("started_at") or 0.0),
                -(job.get("created_at") or 0.0))
    if state == "paused":
        return (1, queue_order, -int(job.get("priority") or 0),
                int(job.get("seq") or 0))
    if state == "queued":
        return (2, queue_order, -int(job.get("priority") or 0),
                int(job.get("seq") or 0))
    return (3, -(job.get("finished_at") or 0.0), queue_order,
            int(job.get("seq") or 0))


def _job_rows(active_only: bool = False) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    pending = 0
    for name, manager in _job_queues():
        pending += manager.pending_count()
        for job in manager.list(active_only=active_only):
            rows.append({**job, "queue": name})
    rows.sort(key=_job_sort_key)
    return rows, pending


def _find_job(job_id: str):
    """``(queue_name, manager, job)`` for an id across all three queues."""
    for name, manager in _job_queues():
        job = manager.get(job_id)
        if job is not None:
            return name, manager, job
    return None


@bp.get("/api/library/jobs")
def api_jobs():
    active_only = request.args.get("active") == "1"
    rows, pending = _job_rows(active_only=active_only)
    return jsonify({"jobs": rows, "pending": pending})


@bp.get("/api/library/jobs/<job_id>")
def api_job(job_id: str):
    found = _find_job(job_id)
    if found is None:
        return _bad("任务不存在", 404)
    name, _manager, job = found
    return jsonify({**job.to_dict(), "queue": name})


@bp.post("/api/library/jobs/<job_id>/cancel")
def api_job_cancel(job_id: str):
    found = _find_job(job_id)
    if found is None:
        return _bad("任务不存在", 404)
    name, manager, _job = found
    try:
        job = manager.cancel(job_id)
    except jobs.JobStateError as exc:
        return _bad(str(exc), 409)
    return jsonify({**job.to_dict(), "queue": name})


@bp.post("/api/library/jobs/<job_id>/pause")
def api_job_pause(job_id: str):
    found = _find_job(job_id)
    if found is None:
        return _bad("任务不存在", 404)
    name, manager, _job = found
    try:
        job = manager.pause(job_id)
    except jobs.JobStateError as exc:
        return _bad(str(exc), 409)
    return jsonify({**job.to_dict(), "queue": name})


@bp.post("/api/library/jobs/<job_id>/resume")
def api_job_resume(job_id: str):
    found = _find_job(job_id)
    if found is None:
        return _bad("任务不存在", 404)
    name, manager, _job = found
    try:
        job = manager.resume(job_id)
    except jobs.JobStateError as exc:
        return _bad(str(exc), 409)
    return jsonify({**job.to_dict(), "queue": name})


@bp.post("/api/library/jobs/reorder")
def api_jobs_reorder():
    """手动改一条队列的待运行顺序；`ids` 必须包含这条队列的全部排队任务。"""
    body = _body()
    queue_name = body.get("queue")
    ids = body.get("ids")
    managers = dict(_job_queues())
    if queue_name not in managers:
        return _bad("queue 只能是 extract / ai / analysis")
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        return _bad("ids 必须是任务 id 字符串数组")
    try:
        managers[queue_name].reorder(ids)
    except jobs.JobStateError as exc:
        return jsonify({"error": str(exc), "jobs": _job_rows()[0]}), 409
    return jsonify({"ok": True, "queue": queue_name,
                    "jobs": _job_rows()[0]})


@bp.post("/api/library/jobs/clear")
def api_jobs_clear():
    return jsonify({"cleared": sum(
        manager.clear_finished() for _, manager in _job_queues()
    )})


# ── 地图几何：没解压就解压 ───────────────────────────────────────────────────
#
# `maps/optimized_obj_files/` 里进 git 的是 `.obj.zip`（8 个，约 207 MB），解压
# 出来是约 943 MB 的 `.obj`。也就是说干净检出之后这个目录里只有 zip：3D 回放
# 会退化成一块空地加网格，雷达缩略图也画不出来。
#
# 它和"AI 权重还没下载"是同一类事：仓库里缺的东西跑一次补上。所以两个接口
# 照抄 `/api/ai/models*` 的形状：先查本地（`inspect()` 只 stat，不联网也不解压），
# 缺了才让页面出按钮，点完把活儿交给 jobs 队列。
#
# 解压本身在 `scripts/extract_maps.py` 里 —— 命令行 `python scripts/extract_maps.py`
# 走的是同一个函数，网页不重复实现"怎么写 .part、怎么原子改名"。

#: 解压地图的任务类型（顶栏「任务」抽屉里看到的也是它）。
MAPS_JOB_KIND = "maps"


@bp.get("/api/library/maps")
def api_maps():
    """地图几何解压了没（只碰磁盘，不进 zip 解压）。

    横幅的显隐就靠这次查询，所以响应带 `no-store`：浏览器缓存住一个旧状态，
    用户会看到一个点了没反应的按钮。
    """
    from scripts.extract_maps import inspect

    state = inspect(config.MAPS_DIR)
    # 正在解压 / 刚解压完的那个任务一起给页面，横幅直接用它的 step + progress，
    # 不必再为"解压进度"造第二套接口。
    state["extract"] = next(
        (job for job in jobs.manager.list() if job.get("kind") == MAPS_JOB_KIND), None
    )
    resp = jsonify(state)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.post("/api/library/maps/extract")
def api_maps_extract():
    """把 `maps/*.obj.zip` 解压出来，跑在后台任务里。

    943 MB 的解压不能同步做：浏览器的 fetch 会先超时，中间也看不到进度。所以
    POST 立刻返回 `job_id`，页面去 `/api/library/jobs/<id>` 读 step / progress。

    都解压好了就不排队（除非 `?force=1`）；已经有一个在跑就把它还回去 ——
    连点两下按钮不该把同一批文件解两遍。
    """
    from scripts.extract_maps import extract, inspect

    force = request.args.get("force") in ("1", "true", "yes")
    root = config.MAPS_DIR
    if inspect(root)["ok"] and not force:
        return jsonify({"ok": True, "job_id": None, "already": True})

    for job in jobs.manager.list(active_only=True):
        if job.get("kind") == MAPS_JOB_KIND:
            return jsonify({"ok": True, "job_id": job["id"], "already": True})

    def run(job):
        # `job.set_step(一句话, 0..1)` 是 jobs 队列的进度 API；解压脚本通过
        # `progress` 回调把真实字节进度报上来。
        def progress(frac, msg):
            job.checkpoint()
            job.set_step(msg, frac)

        return extract(
            root=root,
            force=force,
            progress=progress,
        )

    job = jobs.manager.submit(MAPS_JOB_KIND, "解压地图几何", run)
    return jsonify({"ok": True, "job_id": job.id})
