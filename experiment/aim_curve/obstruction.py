"""逐回合遮挡数组：**优先复用 `<csz>.obs/r<回合>.npz`**，必要时现算。

为什么需要这一层
----------------
`app/ai/features.py::build_round_tensors()` 读缓存时走
`obstruction_cache.ensure()`，它的命中条件包含一个 `basis` 哈希 —— 里面揉了
**地图 OBJ 的 size + mtime**。库里那些 `.obs` 是另一份安装生成的（2026-12-07），
而本仓库的 `maps/optimized_obj_files/*.obj` 是后来重新落盘的（12-08）：内容一样、
mtime 不同，于是 **basis 对不上、每个回合都重算 4 秒**。82 份 demo 全量会从
~20 分钟变成 ~2 小时。

这里的做法：
1. 结构上先检查（`frames` / `stride=8` / `map_name` / shape 都对）；
2. 对每个 `(map, 缓存 basis)` **抽检 5 个锚点帧**（0, 1/4, 1/2, 3/4, 末帧），
   用当前的 `Occluder`（真实地图 + 当前代码）逐格对比缓存里的锚点值。
   `build_round()` 的锚点本来就是精确计算，所以一致就说明这份缓存和当前几何
   是同一套；只要有一格不同就整份不认、改为现算。
3. 不写回库（默认）：目标库是用户的，不在里面留下副作用。`--write-obs` 才写回。

抽检结果会打一行：`[obs] de_inferno cache=1dac...: 5/5 个锚点与当前几何一致 → 复用`。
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

from scripts.training_data import obstruction_cache as cache_mod  # noqa: E402
from scripts.training_data.constants import N_PLAYERS  # noqa: E402

#: 造缓存时的锚点间隔，和 `obstruction.PAIR_STRIDE` 一致。
DEFAULT_STRIDE = 8


class ObstructionSource:
    """一个进程里所有 demo 共用的遮挡来源（按 `(map, basis)` 记信任）。"""

    def __init__(
        self,
        *,
        verify: bool = True,
        verify_frames: int = 5,
        write_back: bool = False,
    ) -> None:
        self.verify = bool(verify)
        self.verify_frames = max(1, int(verify_frames))
        self.write_back = bool(write_back)
        self.hits = 0
        self.recomputed = 0
        self._trusted: dict[tuple[str, str], bool] = {}
        self._details: dict[tuple[str, str], str] = {}
        self._missing = 0

    # ── 读 ────────────────────────────────────────────────────────────────

    @staticmethod
    def _read(
        csz_path: Optional[str | Path], round_id: int, frames: int, map_name: str
    ) -> tuple[Optional[np.ndarray], str]:
        """结构合格的缓存 → `(arr, basis)`；否则 `(None, "")`。"""
        if not csz_path:
            return None, ""
        path = cache_mod.round_path(csz_path, round_id)
        try:
            with np.load(path) as z:
                arr = z["obstruction"]
                basis = str(z["basis"].item())
                stride = int(z["stride"])
                meta_frames = int(z["frames"])
                meta_map = str(z["map_name"].item() if z["map_name"].shape == () else z["map_name"])
        except (OSError, KeyError, ValueError):
            return None, ""
        if arr.shape != (int(frames), N_PLAYERS, N_PLAYERS):
            return None, ""
        if stride != DEFAULT_STRIDE or meta_frames != int(frames) or meta_map != map_name:
            return None, ""
        if arr.dtype != np.int8:
            arr = arr.astype(np.int8)
        return np.ascontiguousarray(arr), basis

    # ── 抽检 ──────────────────────────────────────────────────────────────

    def _verify(
        self, arr: np.ndarray, rnd: dict, map_name: str
    ) -> tuple[bool, str]:
        """锚点帧上逐格对比缓存和当前几何。返回 `(是否可信, 一句话)`。"""
        from scripts.training_data.obstruction import Occluder

        frames = int(arr.shape[0])
        if frames == 0:
            return False, "空回合"

        anchors = list(range(0, frames, DEFAULT_STRIDE))
        if anchors[-1] != frames - 1:
            anchors.append(frames - 1)

        players = rnd.get("players") or []
        if players:
            alive = np.stack([
                np.asarray(p.get("alive") or [], dtype=bool)[:frames]
                for p in players
            ])
            alive_count = alive.sum(axis=0) if alive.size else np.zeros(frames, int)
        else:
            alive_count = np.zeros(frames, dtype=int)

        usable = [i for i in anchors if int(alive_count[i]) >= 2] or anchors
        k = min(self.verify_frames, len(usable))
        pick = sorted({
            int(usable[round(j * (len(usable) - 1) / max(1, k - 1))])
            for j in range(k)
        }) if k > 1 else [int(usable[0])]

        occ = Occluder(rnd, map_name, N_PLAYERS)
        bad: list[int] = []
        for i in pick:
            if not np.array_equal(occ.matrix(int(i)), arr[i]):
                bad.append(int(i))
        if bad:
            return False, f"{len(pick) - len(bad)}/{len(pick)} 个锚点一致，不一致 {bad}"
        return True, f"{len(pick)}/{len(pick)} 个锚点与当前几何一致"

    # ── 取 ────────────────────────────────────────────────────────────────

    def get(
        self, csz_path: Optional[str | Path], rnd: dict, map_name: str
    ) -> np.ndarray:
        """这个回合的 `(T,10,10) int8` 遮挡。"""
        frames = len(rnd.get("ticks") or ())
        round_id = int(rnd.get("id", 0))
        cached, basis = self._read(csz_path, round_id, frames, map_name)

        if cached is not None:
            key = (map_name, basis)
            if key not in self._trusted:
                if self.verify:
                    ok, detail = self._verify(cached, rnd, map_name)
                else:
                    ok, detail = True, "未抽检（--no-obs-verify）"
                self._trusted[key] = ok
                self._details[key] = detail
                print(
                    f"[obs] {map_name} basis={basis}: {detail} → "
                    f"{'复用' if ok else '现算（不写回）'}",
                    flush=True,
                )
            if self._trusted[key]:
                self.hits += 1
                return cached

        if cached is None:
            self._missing += 1
        arr = self._recompute(rnd, map_name)
        self.recomputed += 1
        if self.write_back:
            cache_mod.save(
                csz_path, round_id, arr, map_name=map_name, stride=DEFAULT_STRIDE
            )
        return arr

    @staticmethod
    def _recompute(rnd: dict, map_name: str) -> np.ndarray:
        from scripts.training_data.obstruction import build_round

        return build_round(rnd, map_name, N_PLAYERS, stride=DEFAULT_STRIDE)

    # ── 汇总 ──────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, object]:
        return {
            "hits": self.hits,
            "recomputed": self.recomputed,
            "missing_cache": self._missing,
            "trusted_basis": {
                f"{m}::{b}": d for (m, b), d in self._details.items()
                if self._trusted.get((m, b))
            },
            "rejected_basis": {
                f"{m}::{b}": d for (m, b), d in self._details.items()
                if not self._trusted.get((m, b))
            },
        }
