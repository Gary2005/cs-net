"""`RoundTensors` 的构建：和 `app/ai/features.py::build_round_tensors` 同一段逻辑，
只多一个**显式传入的遮挡数组**。

为什么不直接调 app 的那个：它内部走 `ensure_round()`，命中条件包含地图 OBJ 的
mtime（见 `experiment/aim_curve/obstruction.py` 的说明）。本脚本已经从 `.obs`
里拿到了遮挡（并且抽检过），再让它去 `ensure_round()` 只会因为 basis 不匹配
每回合白算 4 秒。

**这个文件是 `app/ai/features.py` 第 251~320 行的镜像。** 那边的契约变了（特征列、
`RoundTensors` 字段、`_Round` 的参数）这里必须跟着改；两处唯一的差别是
`obstruction` 从参数进来，不再现场读缓存。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.ai.features import AiFeaturesError, RoundTensors, _WeaponLut  # noqa: E402
from scripts.training_data.constants import MAP_TO_IDX, N_PLAYERS  # noqa: E402
from scripts.training_data.tasks.aim import _Round  # noqa: E402


def build_round_tensors(
    data: dict,
    round_idx: int,
    obstruction: np.ndarray,
    *,
    csz_path: Optional[str | Path] = None,
) -> RoundTensors:
    """一个回合的整份模型输入（特征 + 遮挡 + 道具 + 全局列）。

    `obstruction` 是 `(T, 10, 10) int8`，由 `ObstructionSource.get()` 提供。
    `csz_path` 只留给错误信息 / 未来的调试，不参与读盘。
    """
    rounds = data.get("rounds") or []
    if not 0 <= round_idx < len(rounds):
        raise AiFeaturesError(f"回合越界：{round_idx}（共 {len(rounds)} 个）")
    rnd = rounds[round_idx]

    meta = data.get("meta") or {}
    map_name = str(meta.get("map") or "")
    map_id = MAP_TO_IDX.get(map_name)
    if map_id is None:
        raise AiFeaturesError(
            f"地图 {map_name!r} 不在训练用的 8 张图里"
            f"（{', '.join(sorted(MAP_TO_IDX))}），坐标归一化会失真，不能喂模型"
        )

    ticks = np.asarray(rnd.get("ticks") or [], dtype=np.int64)
    if ticks.size < 2:
        raise AiFeaturesError("这个回合没有采样点")
    step = float(np.median(np.diff(ticks)))
    if abs(step - 1.0) > 1e-6:
        raise AiFeaturesError(
            f"这个 .csz 不是逐 tick 的（采样步长 {step:g} tick）："
            "AI 预测需要每 tick 都采的提取结果"
        )

    frames = int(ticks.size)
    arr = np.asarray(obstruction)
    if arr.shape != (frames, N_PLAYERS, N_PLAYERS):
        raise AiFeaturesError(
            f"遮挡形状不对：{arr.shape}，回合是 {frames} 帧 × "
            f"{N_PLAYERS} 人（{csz_path or '内存数据'}）"
        )
    if arr.dtype != np.int8:
        arr = arr.astype(np.int8)

    rr = _Round(
        _WeaponLut(data), 0, rnd, map_name,
        obstruction=np.ascontiguousarray(arr),
    )
    n = rr.n_frames

    projectiles, proj_id = rr.projectiles(slice(0, n))
    global_feat = rr.global_feat(slice(0, n))
    seconds = np.asarray(rnd["round_seconds"], dtype=np.float64)[:n]

    return RoundTensors(
        map_name=map_name,
        map_id=int(map_id),
        ticks=ticks[:n],
        seconds=seconds,
        feat=rr.feat[:, :n].transpose(1, 0, 2).copy(),   # (T,10,20)：窗口切片要连续内存
        alive=np.ascontiguousarray(rr.alive[:, :n].T),
        weapon=np.ascontiguousarray(rr.weapon[:, :n].T),
        inv=rr.inventory_at(np.arange(n)),
        team=np.asarray(rr.team, dtype=np.int8),
        obstruction=np.ascontiguousarray(arr[:n]),
        projectiles=projectiles,
        proj_id=proj_id,
        global_feat=global_feat,
    )
