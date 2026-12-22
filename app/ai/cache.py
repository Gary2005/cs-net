"""AI 预测的磁盘缓存：**放在哪、叫什么、什么版本**。

单独一个模块是为了 import 便宜。库页面的「一键运行 AI」按钮要回答"库里还有几场
没有缓存"，那个查询只碰文件系统；而 :mod:`app.ai.service` 会把 numpy、
`scripts.training_data` 一整套拖进来（实测 ~2 s），页面一打开就卡在那儿。缓存
的文件名规则又必须只有一份 —— 抄到别处迟早和推理那边对不上，于是路径 / 版本 /
键全在这里，`service` 和 `stats` 都从这里 import。

三份东西
--------
* **回合载荷** `app/data/ai/<demo>/<models>_s<stride>_r<回合>.json`
  （`:func:`cache_path``，一个 130 KB 量级）；
* **整场汇总** `app/data/ai/<demo>/<models>_s<stride>_match.json`
  （`:func:`match_cache_path``）；
* 它们共用的两个键：`.csz` 的 `size+mtime`（:func:`demo_key`）和权重的**内容**
  指纹（`app.ai.models.signature_key`，在 `Predictor.model_key` 里算）。

`CACHE_VERSION` / `MATCH_VERSION` 变了就等于"旧缓存不算数"，读取时版本对不上
一律返回 None，调用方重算并覆盖 —— 不需要迁移脚本。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

#: 网页上的时间分辨率：每 16 个采样点（逐 tick 的 demo 就是 4 Hz）算一次。
#: 4 Hz 对"看一眼谁要打起来"足够了，而代价是下面这些数的线性函数：
#: 6800 采样的回合 ≈ 427 个预测点，spatial 约 2.5 s（aim 与采样点无关，一枪一次）。
#:
#: 放在这里而不是 `service`：缓存文件名里带着它，而"库里哪些 Demo 已经有缓存"
#: 这个查询不该为了拿一个 16 去 import 两秒钟的推理栈。
DEFAULT_STRIDE = 16

#: 结果 JSON 的格式版本。改了 payload 结构就 +1，旧缓存自动作废。
#:   v2：spatial 多了 `can_kill`、对枪改成"死前 3 秒的真实击杀双方"、去掉 `conf`
#:   v3：回合结束那一枪（`t = ticks[-1] + 1`）也算一场对枪，见 `_round_kills`
#:   v4：多了 `stats`（AI 数据统计：击杀/回合影响力、站位风险、对枪评分），
#:       见 `app/ai/stats.py`
#:   v5：回合影响力改成「逐采样点胜率涨落按在场人数均分」，`stats` 里的
#:       `death_sum` / `death_n` 没了
#:   v6：回合影响力改记到「涨落之前」那一帧的存活名单上，某队全灭后沿用最后一个
#:       还有人活着的帧
#:   v7：aim 改成一枪一条窗口（锚在击杀帧、193 帧）、弧线画死前 2 秒、对枪评分取
#:       同一条窗口的第 65 列 —— 预测值全变了，旧缓存必须作废
#:   v8：烟雾遮挡缓存修好了（烟散了不再按有烟算），`obstruction` 这个模型输入变了，
#:       同一份 csz 的预测值跟着变 —— 旧缓存必须作废。顺带把 `app/ai/stats.py` 的
#:       比赛级缓存一起作废（那边用同一个 `round_version`）。
#: v9：键从「绝对路径」换成「库内相对路径」，库文件夹搬家后缓存仍然命中。
#: v10：回合影响力改成「只看击杀/死亡」：每次对枪的 Δ 给击杀者 +、死者 −，
#:       再按回合数平均（原来是逐采样点涨落按在场人数均分）；`stats` 多了
#:       `death_sum` / `death_n`
#: v11：载荷多了 `kills`：每条敌人击杀单独记「击杀前 2 秒」的模型判断
#:       （`p` = P(受害者赢)、`p_kill` = 1 − p）。回放页「本回合击杀」直接
#:       读它，不用再跑一次 aim
#: v12：平均回合影响力改成按死亡事件分摊：死者 −d，所有对他造成伤害的对手
#:       按原始 hp 占比分 +d（不截断 100）；`kills` 带上每次死亡的贡献明细，
#:       回放页显示「本回合击杀」的贡献归属
#: v13：回合影响力的 d 与 0 取 max（模型认为击杀降低胜率时按 0 计）；
#:       `win_swing` / `contributions` 和 `round_impact` 都换成截断后的值
CACHE_VERSION = 13

#: 比赛级缓存的格式版本。`CACHE_VERSION` 变了（回合载荷换口径）时这个汇总也会
#: 过期，所以文件里连那个版本号一起存，读的时候比一下。
#:   v3：回合影响力记到「涨落之前」那一帧的存活名单上，某队全灭后沿用最后一个
#:       还有人活着的帧
#:   v4：回合影响力改成「只看击杀/死亡」（见 `CACHE_VERSION` v10）
#:   v5：多了 `kills`（逐回合的击杀前 2 秒记录，见 `CACHE_VERSION` v11）
#:   v6：每个击杀多了 `win_swing` / `damage_total` / `contributions`
#:       （见 `CACHE_VERSION` v12）
#:   v7：d = max(0, Δ) 后的逐击杀贡献和回合影响力，见 `CACHE_VERSION` v13
MATCH_VERSION = 7


def _log(msg: str) -> None:
    print(f"[ai] {msg}", flush=True)


# ── 目录 ─────────────────────────────────────────────────────────────────────


def cache_root() -> Path:
    """`app/data/ai/`（跟着 `config.DATA_DIR` 走，测试可以把它指到临时目录）。"""
    from .. import config

    return Path(config.DATA_DIR) / "ai"


def _key_path(path: Path) -> str:
    """库内路径用相对形式，库外用绝对形式。

    缓存目录名跟着 ``.csz`` 走，而 ``.csz`` 就在库里；用相对路径算键，整个库
    文件夹搬到别的盘之后缓存仍然命中，不会留下一堆再也对不上的目录。
    """
    from .. import config

    try:
        return path.resolve().relative_to(Path(config.DATA_DIR).resolve()).as_posix()
    except (ValueError, OSError):
        return str(path.resolve())


def demo_key(csz_path: Optional[str | Path], data: dict) -> str:
    """".csz 的 size+mtime" 的短哈希；没有文件时退回"内容形状"。

    这一份**故意还带 mtime**（权重那一侧已经换成内容指纹了）：`.csz` 是本机
    产物，"重新解析"就是真的换了文件，让缓存作废是对的。换成内容指纹要再搬一遍
    `app/data/ai/<demo>/` 和 `app/data/stats/` 的目录名，收益只是"重提取出一份
    一模一样的 .csz 也能命中" —— 不值。

    形状回退只用于 `/api/load` 直接吃内存的情况（现在的流程都会落 .csz），
    所以不追求唯一 —— 但同一个形状的两场比赛会共用缓存，这一点必须写在
    docstring 里，别当成 bug。
    """
    path = Path(csz_path) if csz_path else None
    try:
        if path is not None and path.is_file():
            st = path.stat()
            raw = f"{_key_path(path)}|{st.st_size}|{st.st_mtime_ns}"
            return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    except OSError:
        pass
    rounds = data.get("rounds") or []
    raw = "|".join(
        [
            str((data.get("meta") or {}).get("map")),
            str(data.get("format")),
            str(len(rounds)),
            str(sum(len(r.get("ticks") or []) for r in rounds)),
        ]
    )
    return "shape-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def cache_path(
    demo: str, model_key: str, stride: int, round_idx: int, root: Optional[Path] = None
) -> Path:
    base = Path(root) if root is not None else cache_root()
    return base / demo / f"{model_key}_s{stride}_r{round_idx}.json"


def match_cache_path(demo: str, model_key: str, stride: int,
                     root: Optional[Path] = None) -> Path:
    """`app/data/ai/<demo>/<models>_s<stride>_match.json`。

    和回合缓存放在同一个目录：一场比赛的全部分析产物（回合载荷 + 汇总）在一起，
    删 `app/data/ai` 就一起没了。
    """
    base = Path(root) if root is not None else cache_root()
    return base / demo / f"{model_key}_s{stride}_match.json"


# ── 读 / 写 ──────────────────────────────────────────────────────────────────


def read_round_cache(path: Path, *,
                     version: int = CACHE_VERSION) -> Optional[dict[str, Any]]:
    """读一个回合的载荷；版本不对 / 文件坏了 / 上次没算成功 → None。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != version:
        return None
    if not payload.get("ok"):
        return None
    payload["cached"] = True
    return payload


def write_round_cache(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except OSError as exc:  # 缓存写不进去不该让预测失败
        _log(f"缓存写入失败（不影响本次结果）：{exc}")


def read_match_cache(path: Path, *, round_version: int) -> Optional[dict[str, Any]]:
    """读比赛级缓存；版本不对 / 文件坏了 / 回合缓存已经换代 → None。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != MATCH_VERSION:
        return None
    if int(payload.get("round_version") or 0) != int(round_version):
        return None
    if not payload.get("ok"):
        return None
    payload["cached"] = True
    return payload


def write_match_cache(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except OSError as exc:  # 缓存写不进去不该让统计失败
        _log(f"比赛级缓存写入失败（不影响本次结果）：{exc}")


def discard(csz_path: Optional[str | Path]) -> bool:
    """删掉一场 Demo 的整个缓存目录（删除这条库记录时用）。

    **必须在 ``.csz`` 被 unlink 之前调用**：目录名里的 :func:`demo_key` 带
    size+mtime，文件没了就只能退回"形状键"，删不到真正那个目录。
    调用方是 :func:`app.ingest.delete_csz_if_unreferenced`。

    返回是否删掉了一个目录。删不掉（文件被占用 / 只读）不算错误：settings 里的
    「AI 预测缓存」可以整类清掉，下次打开回放也会重新算。
    """
    import shutil

    if not csz_path:
        return False
    path = cache_root() / demo_key(csz_path, {})
    if not path.is_dir():
        return False
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        return False
    return True
