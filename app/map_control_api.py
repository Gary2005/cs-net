"""图权 ``s(v)`` 的 HTTP 路由。

只有一条：``GET /api/map-control/round/<idx>``。它读当前回放会话（visualizer
的 ``session_snapshot()``），从 `<csz>.obs/r<id>.sv.npz` 读回一整个回合的
4Hz 位图。首次冷计算不在请求里做——导入时的后台预处理和「一键分析」负责补；
页面只负责按播放头取状态。
"""

from __future__ import annotations

import base64

import numpy as np
from flask import Blueprint, jsonify

bp = Blueprint("map_control", __name__)


def _b64(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(arr).tobytes()
    return base64.b64encode(data).decode("ascii")


@bp.get("/api/map-control/round/<int:idx>")
def api_map_control_round(idx: int):
    from visualizer.server import session_snapshot
    from . import map_control

    snap = session_snapshot()
    if not snap:
        return jsonify({"ok": False, "error": "还没有正在回放的比赛"}), 400
    data = snap.get("data") or {}
    rounds = data.get("rounds") or []
    if not (0 <= idx < len(rounds)):
        return jsonify({"ok": False, "error": f"回合越界: {idx}"}), 404
    csz = snap.get("csz_path")
    if not csz:
        return jsonify({"ok": False, "error": "当前比赛没有 csz 路径，无法读取图权缓存"}), 404

    rnd = rounds[idx]
    map_name = str((data.get("meta") or {}).get("map") or "")
    round_id = int(rnd.get("id", idx))
    n_frames = len(rnd.get("ticks") or ())
    loaded = map_control.load(csz, round_id, n_frames, map_name=map_name)
    if loaded is None:
        return jsonify({
            "ok": False,
            "code": "map_control_missing",
            "error": "这一回合还没有图权缓存，请到 Demo 库点「一键分析」补齐",
        }), 404

    sv = np.ascontiguousarray(loaded["sv"], dtype="<u2")
    payload = {
        "ok": True,
        "map": map_name,
        "round": idx,
        "round_id": round_id,
        "n_frames": n_frames,
        "n_tiles": int(sv.shape[1]),
        "n_states": int(sv.shape[0]),
        "rate_hz": float(loaded["rate_hz"]),
        "sample_frames": np.asarray(loaded["sample_frames"], dtype=np.int64).tolist(),
        "sample_ticks": np.asarray(loaded["sample_ticks"], dtype=np.int64).tolist(),
        "sample_seconds": np.asarray(loaded["sample_seconds"], dtype=np.float64).tolist(),
        "tiles": np.asarray(loaded["tiles"], dtype=np.int64).tolist(),
        "origin_hu": np.asarray(loaded["origin_hu"], dtype=np.float64).tolist(),
        "cell_size_hu": np.asarray(loaded["cell_size_hu"], dtype=np.float64).tolist(),
        "teams": list(rnd.get("teams") or []),
        "players": [
            {"name": str(p.get("name") or f"P{i + 1}"), "steamid": p.get("steamid")}
            for i, p in enumerate(data.get("players") or [])
        ],
        # 小端 uint16，每字节 2 位；顺序是 sv[state, tile] 的行优先。
        # numpy 的 dtype 明确写成 <u2，回放页用 Uint16Array 直接零拷贝解码。
        "sv_b64": _b64(sv),
    }
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = "no-store"
    return resp
