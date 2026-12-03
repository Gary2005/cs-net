"""`kill_position` 的入口：扫数据 → 训小 MLP → 每张图导出 256² 栅格 + 图。

    # 全流程（服务器上，数据在 /data/spatial_prediction）
    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml

    # 本地冒烟（只造了一张 de_inferno）
    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml \\
        --set data.root=.build/kill_position/prepared/spatial_prediction \\
        --set data.maps=[de_inferno] --set train.epochs=6

    # 分段跑
    python -m experiment.kill_position.run scan   -c ...
    python -m experiment.kill_position.run train  -c ...
    python -m experiment.kill_position.run export -c ...

    # 换标签：产物按标签分目录，别让两个标签互相覆盖
    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml \\
        --set data.label=next_kill --set data.out=experiment/kill_position/out/next_kill

    # 跨标签对比（只读 out/<label>/ 里已有的产物，不训练）
    python -m experiment.kill_position.run compare -c experiment/kill_position/config.yaml

    # 几何/标签的纯函数自检（不需要数据）
    python -m experiment.kill_position.run selftest

## 三段各自碰什么

    scan    读 `data.root/<split>/*.npz`（每图几千个文件），落一份缓存到 `data.cache`。
            **只做一次**：全量 24.5 万个文件 / 7.4 GB 时这是唯一的慢步骤（≈8 min / 16 线程）。
            train 和 eval（valid+test）各扫一遍、各存一份缓存：train 侧决定 `mask` /
            经验均值 / 训练行，eval 侧只用来算泛化指标（见 `data.py` 的模块 docstring）。
    train   只读缓存，训 `KillPositionMLP`，存 `out/model.pt` + `out/metrics.json`。
    export  只读缓存 + checkpoint，算 256² 栅格、写 `out/<map>/` 下的 npy / npz / png。
    compare 只读 `out/<label>/<map>/grid.npz`，把几个标签画到一张图上（每张图一行一个
            标签）。缓存也是按标签存的，所以换标签要重新 scan 一遍。

`--set a.b=c` 和 `training/spatial_prediction/train.py` 一个写法（值按 YAML 解析）。
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from experiment.kill_position import export as export_mod
from experiment.kill_position import render
from experiment.kill_position.data import (
    GRID,
    LABELS,
    MAP_NAMES,
    MAP_TO_IDX,
    N_TEAMS,
    TEAM_NAMES,
    MapScan,
    cell_of,
    load_scan,
    map_frame,
    save_scan,
    scan_split,
)
from experiment.kill_position.train import (
    apply_override,
    fit,
    load_checkpoint,
    load_config,
    pearson,
    pick_device,
    save_checkpoint,
    write_json,
)
from experiment.kill_position.tracking import WandbRun

STAGES = ("scan", "train", "export", "compare", "all")

#: `config.yaml` 里缺项时的兜底。**只有这些**，别在代码里另写一份超参。
DEFAULTS = {
    "data": {
        #: 兜底值；正常都从 `config.yaml` 读。硬编码的是本机这份数据的路径。
        "root": "F:/BaiduNetdiskDownload/spatial_prediction",
        # 训练用的目录。`splits` 优先，给 None 时退回单个 `split`。
        "splits": ["train"],
        #: **泛化评估用**的目录：valid + test（原始数据按整份 demo 切分，这两个 split 在
        #: 训练时一行都没见过）。给空列表 = 不用外部 eval，退回从 train 里切 holdout。
        "eval_splits": ["valid", "test"],
        "split": "train",
        "out": "experiment/kill_position/out",
        "cache": ".build/kill_position/cache",
        "grid": GRID,
        "label": "can_kill",
        "maps": None,
        "exclude": ["de_nuke", "de_overpass"],
        "max_rows_per_map": 0,
        "threads": 8,
        "limit_files": None,
    },
    "model": {},
    "train": {"epochs": 12, "batch_size": 8192, "lr": 3e-3,
              "holdout_frac": 0.02, "holdout_by": "demo"},
    #: 日志。`enabled: false` 就不建 wandb run，只留命令行 + 进度条。
    "wandb": {"enabled": True, "mode": "offline", "project": "cs-net-kill-position",
              "run_name": None, "tags": [], "dir": ".build/kill_position"},
}


def resolve(cfg: dict) -> dict:
    """把 `DEFAULTS` 铺进去（两层，够用；不要递归合并，嵌套 dict 会悄悄掩盖配置错误）。"""
    out = dict(cfg)
    for section, defaults in DEFAULTS.items():
        merged = dict(defaults)
        merged.update(cfg.get(section) or {})
        out[section] = merged
    return out


def wanted_maps(data_cfg: dict) -> list[str]:
    """`data.maps`（显式列表）或 `全部 8 张 - data.exclude`。"""
    maps = data_cfg.get("maps")
    if maps:
        maps = [str(m) for m in maps]
    else:
        drop = set(data_cfg.get("exclude") or ())
        maps = [n for n in MAP_NAMES if n not in drop]
    unknown = [m for m in maps if m not in MAP_TO_IDX]
    if unknown:
        raise SystemExit(f"data.maps 里有不认识的地图 {unknown}；已知：{', '.join(MAP_NAMES)}")
    return maps


# ═══════════════════════════════════════════════════════════════════════════
# 三段
# ═══════════════════════════════════════════════════════════════════════════


def split_dirs(data_cfg: dict) -> list[Path]:
    """训练用的目录：`data.splits`（列表）或 `data.split`（单个）。"""
    splits = data_cfg.get("splits")
    if not splits:
        splits = [data_cfg.get("split", "train")]
    return [Path(data_cfg["root"]) / str(s) for s in splits]


def eval_dirs(data_cfg: dict) -> list[Path]:
    """泛化评估用的目录（`data.eval_splits`，默认 valid + test）。

    这两个 split 在原始数据里是**按整份 demo** 切出去的（实测 14,994 份 demo 没有一份
    跨两个 split），所以对训练来说是干净的、没见过的东西 —— 拿它们当 holdout 比从
    train 里切 2% 更好：train 可以 100% 用上，eval 还大 5 倍。
    """
    return [Path(data_cfg["root"]) / str(s) for s in (data_cfg.get("eval_splits") or [])]


def stage_scan(cfg: dict, tracker: WandbRun | None = None) -> dict[str, MapScan]:
    d = cfg["data"]
    maps = wanted_maps(d)
    dirs = split_dirs(d)
    print(f"[scan] 训练：{len(dirs)} 个目录 ← 地图 {', '.join(maps)}", flush=True)
    existing = [p for p in dirs if p.is_dir()]
    missing = [p for p in dirs if not p.is_dir()]
    if missing:
        raise SystemExit(
            f"这些目录不存在：{', '.join(str(p) for p in missing)}。"
            f" 检查 config.yaml 的 data.root。"
        )
    t0 = time.time()
    scans = scan_split(
        existing,
        grid=int(d["grid"]),
        label=str(d["label"]),
        maps=maps,
        max_rows_per_map=int(d["max_rows_per_map"] or 0),
        threads=int(d["threads"] or 1),
        limit_files=d.get("limit_files"),
        desc="scan train",
        verbose=True,
    )
    for scan in scans.values():
        path = save_scan(d["cache"], str(d["label"]), scan, "train")
        print(f"   缓存 → {path}", flush=True)

    # ── eval（valid + test）：只用来算泛化指标，不进 mask、不参与训练 ──
    ev = eval_dirs(d)
    if ev:
        have = [p for p in ev if p.is_dir() and any(p.glob("*.npz"))]
        gone = [p for p in ev if p not in have]
        if gone:
            print(f"    ⚠ 这些 eval 目录没有 npz，跳过：{', '.join(str(p) for p in gone)}",
                  flush=True)
        if have:
            print(f"[scan] eval：{len(have)} 个目录（不参与训练，只算泛化指标）", flush=True)
            ev_scans = scan_split(
                have, grid=int(d["grid"]), label=str(d["label"]), maps=maps,
                max_rows_per_map=0,          # eval 不抽样：要的就是全部 1,600 万行
                threads=int(d["threads"] or 1), limit_files=d.get("limit_files"),
                summary_tag="eval", desc="scan eval", verbose=True,
            )
            for scan in ev_scans.values():
                path = save_scan(d["cache"], str(d["label"]), scan, "eval")
                print(f"   缓存 → {path}", flush=True)
    if tracker is not None:
        tracker.log({"data/seconds": time.time() - t0,
                     **{f"data/{n}/rows": s.n_rows for n, s in scans.items()},
                     **{f"data/{n}/walkable": int(s.mask.sum()) for n, s in scans.items()}})
    return scans


def _load_cached(cfg: dict, kind: str = "train", *, required: bool = True) -> dict[str, MapScan]:
    d = cfg["data"]
    out: dict[str, MapScan] = {}
    for name in wanted_maps(d):
        try:
            out[name] = load_scan(d["cache"], str(d["label"]), name, kind)
        except FileNotFoundError:
            if required:
                print(f"   [skip] {name}: 没有 {kind} 缓存", flush=True)
    if not out and required:
        raise SystemExit(
            f"一张图的 {kind} 缓存都没有。先跑 scan：\n"
            f"  python -m experiment.kill_position.run scan -c <config.yaml>"
        )
    return out


def stage_train(cfg: dict, tracker: WandbRun | None = None) -> tuple[Path, dict]:
    d = cfg["data"]
    scans = _load_cached(cfg, "train")
    ev_scans = _load_cached(cfg, "eval", required=False) if eval_dirs(d) else {}
    print(f"[train] 训练 {len(scans)} 张图 / {sum(s.n_rows for s in scans.values()):,} 行", flush=True)
    if not ev_scans:
        print("  ⚠ 没有 eval 缓存 → 退回从 train 里切 holdout（train.holdout_by）", flush=True)
    if tracker is not None:
        tracker.log_config({"train": cfg.get("train") or {}, "model": cfg.get("model") or {},
                            "data": {"label": d["label"], "grid": d["grid"],
                                     "splits": [p.name for p in split_dirs(d)],
                                     "eval_splits": [p.name for p in eval_dirs(d)],
                                     "max_rows_per_map": d.get("max_rows_per_map")}})
    model, metrics = fit(scans, cfg, eval_scans=ev_scans or None,
                         eval_name="+".join(p.name for p in eval_dirs(d)),
                         tracker=tracker, verbose=True)
    ckpt = Path(d["out"]) / "model.pt"
    save_checkpoint(model, metrics, ckpt)
    metrics["checkpoint"] = str(ckpt)
    write_json(Path(d["out"]) / "metrics.json", metrics)
    h = metrics.get("holdout") or {}
    if h:
        bt = h.get("by_team") or {}
        per = "  ".join(f"{TEAM_NAMES[int(t)]} auc {v['auc']:.3f}" for t, v in bt.items())
        print(f"  holdout（{metrics.get('holdout_source')}）: logloss {h['logloss']:.4f}  "
              f"auc {h['auc']:.4f}  brier {h['brier']:.4f}  (n={h['n']:,})  {per}", flush=True)
    print(f"  → {ckpt}", flush=True)
    return ckpt, metrics


def stage_export(cfg: dict, *, draw: bool = True,
                 tracker: WandbRun | None = None) -> dict:
    d = cfg["data"]
    out_dir = Path(d["out"])
    ckpt = out_dir / "model.pt"
    device = pick_device(str((cfg.get("train") or {}).get("device", "auto")))
    if not ckpt.is_file():
        raise SystemExit(f"没有 {ckpt}；先跑 train")
    model, metrics = load_checkpoint(ckpt, device)
    if int(model.config().get("n_teams", N_TEAMS)) != N_TEAMS:
        raise SystemExit(
            f"{ckpt} 是按 {model.config().get('n_teams')} 个队伍训的，数据里有 {N_TEAMS} 个 ——"
            f" 旧 checkpoint 不能直接用，重跑 train"
        )
    scans = _load_cached(cfg)
    grid = int(d["grid"])
    t_exp = time.time()

    # 先全部推理一遍：统一色标要知道所有图、所有队伍的取值范围。
    print(f"[export] {len(scans)} 张图 × {N_TEAMS} 队伍 × {grid}² 格", flush=True)
    probs_full: dict[str, dict[int, np.ndarray]] = {}
    for name, scan in scans.items():
        frame = map_frame(name)
        probs_full[name] = {t: export_mod.predict_map(model, frame, t, grid)
                            for t in range(N_TEAMS)}
        print(f"    {name:<12} 推理完成", flush=True)

    masked = {
        n: {t: np.where(scans[n].mask, probs_full[n][t], np.nan) for t in range(N_TEAMS)}
        for n in scans
    }
    vmin, vmax = export_mod.prob_scale(masked)

    metas: dict[str, dict] = {}
    for name, scan in scans.items():
        metas[name] = export_mod.export_map(
            model, scan, cfg, out_dir, vmin=vmin, vmax=vmax, grid=grid,
            draw=draw, probs=probs_full[name], model_metrics=metrics,
            n_maps_trained=len(scans),
        )
        c = metas[name]["cells"]
        rng = "  ".join(
            f"{TEAM_NAMES[t]} {c[f'prob_{TEAM_NAMES[t]}_min']:.3f}~"
            f"{c[f'prob_{TEAM_NAMES[t]}_max']:.3f}" for t in range(N_TEAMS)
        )
        te = metas[name]["metrics"]["team_effect"]
        print(f"    {name:<12} 可走 {c['walkable']:>5} 格  {rng}", flush=True)
        if te.get("max_abs_diff") is not None:
            dc = te["diff_vs_empirical"]
            print(f"    {'':<12} CT vs T：最大差 {te['max_abs_diff']:.4f}  "
                  f"r={te['pearson']:.4f}  两队都站过的格子 {te['cells_with_both_teams']}"
                  f"（其中各≥10 行的 {te['cells_with_both_teams_10rows']}）", flush=True)
            print(f"    {'':<12} 模型差 vs 数据差：r={dc['pearson']:.4f}  "
                  f"mae {dc['mae']:.4f}  ({dc['cells']} 格)", flush=True)
            if te["max_abs_diff"] < 0.01:
                both = int(te["cells_with_both_teams_10rows"])
                why = ("一个格子都没有" if both == 0 else f"只有 {both} 个格子有")
                print(f"    {'':<12} ⚠ 两张图几乎重合 —— {why}两队各 ≥10 行的数据，"
                      f"模型没有信息把队伍分开（不是 bug）。见 meta.json 的 team_effect",
                      flush=True)

    # wandb：每张图的 summary.png + 关键判据（`cells_with_both_teams_10rows` 是
    # "CT/T 到底分不分得开"的唯一硬指标，值得画成曲线）。
    if tracker is not None:
        imgs: dict[str, Path] = {}
        if draw:
            for name in metas:
                imgs[f"map/{name}/summary"] = out_dir / name / "summary.png"
            tracker.log_images(imgs)
        tracker.log({
            "export/seconds": time.time() - t_exp,
            **{f"team_effect/{n}/max_abs_diff": metas[n]["metrics"]["team_effect"].get(
                "max_abs_diff") for n in metas},
            **{f"team_effect/{n}/cells_both_10rows": metas[n]["metrics"]["team_effect"].get(
                "cells_with_both_teams_10rows") for n in metas},
            #: "队伍这一维差得对不对"的硬指标（见 `export.team_effect`）
            **{f"team_effect/{n}/diff_r": metas[n]["metrics"]["team_effect"][
                "diff_vs_empirical"].get("pearson") for n in metas},
        })

    manifest = {
        "what": "kill_position: P(label | player position, team) on a 256x256 grid per map",
        "label": str(cfg["data"]["label"]),
        "grid": grid,
        "teams": list(TEAM_NAMES),
        "maps": sorted(metas),
        #: 想要但**这次没有数据**的图（本地只有一张 de_inferno 时这里会有 5 个）。
        "maps_without_data": [m for m in wanted_maps(cfg["data"]) if m not in scans],
        "excluded": list((cfg["data"].get("exclude") or [])),
        #: 训练用的是哪些 split；eval 用的是哪些（按整份 demo 切分，所以互不泄漏）。
        "splits": [p.name for p in split_dirs(cfg["data"])],
        "eval_splits": [p.name for p in eval_dirs(cfg["data"])],
        "holdout_source": (metrics or {}).get("holdout_source"),
        "checkpoint": str(ckpt),
        "scale": {"vmin": vmin, "vmax": vmax,
                  "how": "p1~p99 over all walkable cells of all maps and both teams"},
        "holdout": (metrics or {}).get("holdout"),
        "per_map": {
            n: {
                "map_id": metas[n]["map_id"],
                "walkable_cells": metas[n]["cells"]["walkable"],
                "rows_all": metas[n]["data"]["rows_all"],
                "rows_by_team": metas[n]["data"]["rows_by_team"],
                **{f"prob_range_{TEAM_NAMES[t]}": [
                    metas[n]["cells"][f"prob_{TEAM_NAMES[t]}_min"],
                    metas[n]["cells"][f"prob_{TEAM_NAMES[t]}_max"]]
                   for t in range(N_TEAMS)},
                "train_fit_auc": metas[n]["metrics"]["rows_train_fit"]["auc"],
                "train_fit_auc_by_team": {
                    k: v["auc"] for k, v in
                    (metas[n]["metrics"]["rows_train_fit"].get("by_team") or {}).items()
                },
                "cells_vs_empirical": metas[n]["metrics"]["cells_vs_empirical"],
                "team_effect": metas[n]["metrics"]["team_effect"],
            }
            for n in sorted(metas)
        },
        "files": {
            "mask.npy": "(256,256) bool, index [j,i] (j=y, i=x), True = 训练数据出现过；"
                        "两队合并，只有一张",
            "prob_ct.npy": "(256,256) float32, CT 的可获得击杀概率, NaN where mask is False",
            "prob_t.npy": "(256,256) float32, T 的",
            "grid.npz": "xc/yc/mask/prob_ct/prob_t/counts_ct/counts_t/empirical_ct/empirical_t",
            "meta.json": "坐标链 + 指标 + 数组方向",
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(out_dir / "manifest.json", manifest)
    print(f"[export] → {out_dir}", flush=True)
    return manifest


# ═══════════════════════════════════════════════════════════════════════════
# 跨标签对比
# ═══════════════════════════════════════════════════════════════════════════


def stage_compare(cfg: dict) -> int:
    """把 `out/<label>/` 下几个标签的产物放一起看：每张图一行一个标签。

    目录约定：`data.out` 是**根**，每个标签一个子目录（`data.out/<label>/`，里面各有
    自己的 `manifest.json` / `model.pt` / `<图>/grid.npz`）。所以跑新标签是

        --set data.label=next_kill --set data.out=<根>/next_kill

    比的是三件不同的事：

        CT/T 结构     前两列，看两个标签的热区在不在同一个地方
        两队差       第三列（发散色标、0 居中）—— "区分够不够大"就看它
        标签间相关    命令行打印的 CT 图两两 Pearson —— 换标签到底换来多少新东西
    """
    root = Path(cfg["data"]["out"])
    labels = [l for l in LABELS if (root / l / "manifest.json").is_file()]
    if len(labels) < 2:
        raise SystemExit(
            f"{root} 下少于两个标签的产物（找到：{', '.join(labels) or '无'}），没法比。\n"
            f"  先把要比的标签各跑一遍，比如：\n"
            f"  --set data.label=next_kill --set data.out={root}/next_kill"
        )
    man = {l: json.loads((root / l / "manifest.json").read_text(encoding="utf-8"))
           for l in labels}
    maps = [m for m in man[labels[0]]["maps"] if all(m in man[l]["maps"] for l in labels)]
    for l in labels:
        gone = [m for m in man[l]["maps"] if m not in maps]
        if gone:
            print(f"  ⚠ {l} 没有 {', '.join(gone)}，只比 {len(maps)} 张都有的", flush=True)

    #: 每行（标签）自己的色标：概率范围差一个量级，共用就只剩一片同色。
    #: 概率用 `manifest.scale`（同一标签内跨图统一，和单张 PNG 一致）；差值用全图 p99|Δ|。
    probs = {l: {m: {t: np.load(root / l / m / "grid.npz")[f"prob_{TEAM_NAMES[t].lower()}"]
                    for t in range(N_TEAMS)} for m in maps} for l in labels}
    scales = {l: (float(man[l]["scale"]["vmin"]), float(man[l]["scale"]["vmax"]))
              for l in labels}
    vlim = {l: float(np.nanpercentile(
        np.concatenate([np.abs(probs[l][m][0] - probs[l][m][1]).ravel() for m in maps]), 99))
        for l in labels}
    hold = {l: float((man[l].get("holdout") or {}).get("auc", float("nan"))) for l in labels}

    out = root / "compare"
    print(f"[compare] {len(labels)} 个标签 × {len(maps)} 张图 → {out}", flush=True)
    print("          " + "   ".join(f"{l}  holdout AUC {hold[l]:.3f}" for l in labels),
          flush=True)

    for m in maps:
        render.figure_labels(
            map_frame(m), {l: probs[l][m] for l in labels}, out / f"{m}.png",
            labels=labels, scales=scales, vlim=vlim,
            row_notes={l: f"holdout AUC {hold[l]:.3f}" for l in labels},
            note=("each row has its own colour scale (printed on the bar)  ·  "
                  "third column is CT−T, red = CT higher, white = same"),
        )
        print(f"  {m}", flush=True)
        for l in labels:
            te = man[l]["per_map"][m]["team_effect"]
            print(f"    {l:<10} mean|Δ| {te['mean_abs_diff']:.4f}  max|Δ| "
                  f"{te['max_abs_diff']:.4f}  模型差 r {te['diff_vs_empirical']['pearson']:+.3f}"
                  f"  图内 r {te['pearson']:+.3f}", flush=True)
        r = []
        for a, b in combinations(labels, 2):
            sel = np.isfinite(probs[a][m][0]) & np.isfinite(probs[b][m][0])
            r.append(f"{a}↔{b} {pearson(probs[a][m][0][sel], probs[b][m][0][sel]):+.3f}")
        print(f"    {'CT 图相关':<10} {'   '.join(r)}", flush=True)
    print(f"[compare] → {out}", flush=True)
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# 自检：只碰纯函数和几何，不需要数据
# ═══════════════════════════════════════════════════════════════════════════


def selftest() -> int:
    """`python -m experiment.kill_position.run selftest`。

    钉住三件容易错、错了又不会报错的事：
      ① `cell_of` 的边界（x01 = 1.0 必须落在最后一格，不能越界）；
      ② 三条坐标链的往返（`[0,1] ⇄ 世界 ⇄ 雷达像素`）；
      ③ `radar_cells` 的反查和 `cell_to_radar` 的正查是同一个变换。
    再加两个数值上的：AUC 的定义、`head.bias` 的初始化 = 先验。
    """
    import torch

    from experiment.kill_position.data import label_matrix
    from experiment.kill_position.model import KillPositionMLP
    from experiment.kill_position.train import auc

    # ① 栅格边界
    x01 = np.array([0.0, 1e-9, 0.5, 0.9999999, 1.0], dtype=np.float64)
    i, j = cell_of(x01, x01, 256)
    assert i.tolist() == [0, 0, 128, 255, 255], i.tolist()
    assert j.tolist() == [0, 0, 128, 255, 255], j.tolist()

    # ② 坐标往返（每个有雷达的图都验一遍）
    for name in MAP_NAMES:
        try:
            f = map_frame(name)
        except KeyError:
            print(f"  [skip] {name}: 没有雷达底图")
            continue
        xs = np.array([0.0, 0.137, 0.5, 0.9, 1.0])
        ys = np.array([1.0, 0.31, 0.5, 0.72, 0.0])
        wx, wy = f.cell_to_world(xs, ys)
        bx, by = f.world_to_cell(wx, wy)
        assert np.allclose(bx, xs, atol=1e-9) and np.allclose(by, ys, atol=1e-9), name
        px, py = f.world_to_radar(wx, wy)
        rx, ry = f.radar_to_world(px, py)
        assert np.allclose(rx, wx, atol=1e-6) and np.allclose(ry, wy, atol=1e-6), name
        # 顺手钉一下"镜像有没有搞反"：`[0,1]` 的 y 变大时，雷达的行必须变小
        _, py0 = f.world_to_radar(*f.cell_to_world(0.5, 0.0))
        _, py1 = f.world_to_radar(*f.cell_to_world(0.5, 1.0))
        assert float(py1) < float(py0), f"{name}: y 轴在雷达上是反的"

    # ③ 反查表和正查一致：一个雷达像素 → 格子 → 格子中心 → 像素，必须还在同一格
    f = map_frame("de_inferno" if "de_inferno" in MAP_NAMES else MAP_NAMES[0])
    i, j, ok = f.radar_cells(256)
    assert i.shape == ok.shape == (f.size, f.size) and ok.any(), i.shape
    gx, gy = (i[ok] + 0.5) / 256, (j[ok] + 0.5) / 256
    px, py = f.cell_to_radar(gx, gy)
    inside = (px >= 0) & (px < f.size) & (py >= 0) & (py < f.size)
    cx = np.floor(px[inside]).astype(np.int64)
    cy = np.floor(py[inside]).astype(np.int64)
    assert (i[cy, cx] == i[ok][inside]).all(), "反查和正查对不上（i）"
    assert (j[cy, cx] == j[ok][inside]).all(), "反查和正查对不上（j）"

    # ④ label_matrix：11 类里 10 = "没有下一次"，不能变成一个人
    k = 4
    z = {
        "can_kill": np.zeros((k, 10), bool),
        "next_kill": np.array([3, 10, 0, 10], dtype=np.int8),
        "next_death": np.array([10, 10, 1, 10], dtype=np.int8),
    }
    z["can_kill"][0, 2] = True
    assert label_matrix(z, "can_kill")[0, 2] and not label_matrix(z, "can_kill")[1, 2]
    nk = label_matrix(z, "next_kill")
    assert nk[0, 3] and not nk[1].any(), "next_kill 的 10 被当成了玩家"
    assert nk[2, 0] and label_matrix(z, "next_death")[2, 1]

    # ⑤ AUC：完全分开 = 1，反着排 = 0，全体并列 = 0.5
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert abs(auc(y, np.array([0.3, 0.3, 0.3, 0.3])) - 0.5) < 1e-12
    # 交叉排布：4 个正负配对里 3 个对 → 0.75
    assert abs(auc(np.array([0, 1, 0, 1]), np.array([0.2, 0.4, 0.6, 0.8])) - 0.75) < 1e-12

    # ⑥ 模型：形状 + `head.bias` 初始化 = 先验（第一步就是常量基线）
    m = KillPositionMLP(prior=0.3)
    with torch.no_grad():
        out = m(torch.rand(5, 2), torch.zeros(5, dtype=torch.long),
                torch.zeros(5, dtype=torch.long))
        assert out.shape == (5,), out.shape
        first = float(torch.sigmoid(out[0]))
    assert abs(first - 0.3) < 1e-4, first
    assert m.config()["n_freq"] == 8 and m.config()["n_teams"] == N_TEAMS
    # 队伍必须真的能改变输出（否则两张图会一模一样，而且不会报错）。
    # ⚠ `head.weight` 初始**全 0**（上面那条"第 0 步 = 常量基线"就是靠它），全零时任何
    # 输入都得到同一个 logit，所以这里先把它打散再比。
    with torch.no_grad():
        m.head.weight.normal_(0.0, 0.5)
        xy0 = torch.full((1, 2), 0.5)
        l_ct = m(xy0, torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
        l_t = m(xy0, torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.long))
    assert float(l_ct) != float(l_t), "换队伍后 logit 没变，team embedding 没接上"

    print("selftest OK：栅格边界 / 三条坐标链 / 反查 / 标签 11 类 / AUC / 模型初始化")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m experiment.kill_position.run",
        description="(x, y, map) → 可获得击杀概率，256² 栅格 + 雷达叠加图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("stage", choices=STAGES + ("selftest",), help="跑哪一段")
    ap.add_argument("-c", "--config", default="experiment/kill_position/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="覆盖配置里的一项，可重复")
    ap.add_argument("--data-root", default=None, help="等于 --set data.root=...（省事）")
    ap.add_argument("--out", default=None, help="等于 --set data.out=...")
    ap.add_argument("--no-draw", action="store_true", help="export 只写 npy/npz，不画图")
    args = ap.parse_args(argv)

    if args.stage == "selftest":
        return selftest()

    cfg = resolve(load_config(args.config))
    for spec in args.overrides:
        apply_override(cfg, spec)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.out:
        cfg["data"]["out"] = args.out
    # 再 resolve 一次：`--set` 可能只给了半截（比如 train.lr），DEFAULTS 要补齐
    cfg = resolve(cfg)

    #: compare 只读已经导出的产物，不建目录、不写 config.used.json、不开 wandb。
    if args.stage == "compare":
        return stage_compare(cfg)

    out_dir = Path(cfg["data"]["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # 同一个目录里不许混两个标签：产物是按标签分的，混着写等于悄悄覆盖上一轮的模型。
    used = out_dir / "config.used.json"
    if used.is_file():
        old = (json.loads(used.read_text(encoding="utf-8")).get("data") or {}).get("label")
        if old and old != str(cfg["data"]["label"]):
            raise SystemExit(
                f"{out_dir} 里是 {old} 的产物，这次要写 {cfg['data']['label']}。\n"
                f"  换标签请换目录：--set data.out={out_dir.parent / str(cfg['data']['label'])}"
            )
    write_json(out_dir / "config.used.json", cfg)

    # 整个 `all` 共用一个 wandb run：scan 的数据量、训练曲线、导出的热力图落在同一个
    # 面板里。`wandb.enabled: false` 就不建 run，所有 stage 收到 `tracker=None`。
    tracker = WandbRun(cfg, out_dir=out_dir) if cfg["wandb"]["enabled"] else None
    if args.stage in ("scan", "all"):
        stage_scan(cfg, tracker)
    if args.stage in ("train", "all"):
        stage_train(cfg, tracker)
    if args.stage in ("export", "all"):
        stage_export(cfg, draw=not args.no_draw, tracker=tracker)
    if tracker is not None:
        tracker.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
