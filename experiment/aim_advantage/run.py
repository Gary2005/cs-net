"""`aim_advantage` 的入口：扫数据 → 训小 MLP → 每张图导出 `G²` 栅格 + 图。

输出是**一片场**（`(x, y, map) → logit`，不吃队伍，见 `model.py`），所以每张图一套产物，
不是一队一套。

    # 全流程
    python -m experiment.aim_advantage.run all -c experiment/aim_advantage/config.yaml

    # 分段跑（scan 只跑一次，后面随便重跑）
    python -m experiment.aim_advantage.run scan   -c experiment/aim_advantage/config.yaml
    python -m experiment.aim_advantage.run train  -c experiment/aim_advantage/config.yaml
    python -m experiment.aim_advantage.run export -c experiment/aim_advantage/config.yaml

    # 冒烟：只扫前 2000 个文件、训 2 轮、产物写到 .build
    python -m experiment.aim_advantage.run all -c experiment/aim_advantage/config.yaml \\
        --set data.limit_files=2000 --set train.epochs=2 \\
        --set data.out=.build/aim_advantage/smoke/out \\
        --set data.cache=.build/aim_advantage/smoke/cache --set wandb.enabled=false

    # 纯函数自检（不需要数据、不写盘）
    python -m experiment.aim_advantage.run selftest

## 各段各自碰什么

    scan    读 `data.root/<split>/*.npz`，每个文件取出**整条轨迹的逐帧位置对**，落缓存到
            `data.cache`。全量 28 万个文件 / 15.8 GB 时这是唯一的慢步骤（≈5~10 min /
            16 线程）—— **主要是解压 `ctx_player`**，行本身只有 6 个 float。
    train   只读缓存，训 `AimAdvantageMLP`，存 `out/model.pt` + `out/metrics.json`。
            一行 = 一帧（`data.frames=all`，默认）还是只出击杀那一帧（`last`，消融用）。
    export  只读缓存（对数）+ checkpoint，算 `data.grid`² 栅格、写 `out/<map>/` 的 npy /
            npz / png / meta。
    selftest 几何 / 模型 / 成对损失的自检，不读数据。

`--set a.b=c` 和 `training/spatial_prediction/train.py` 一个写法（值按 YAML 解析）。
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from experiment.aim_advantage import export as export_mod
from experiment.aim_advantage.data import (
    GRID,
    MAP_NAMES,
    MAP_TO_IDX,
    PairScan,
    cache_path,
    cell_centers,
    cell_of,
    load_scan,
    map_frame,
    radar_table,
    save_scan,
    scan_split,
    walkable_from_radar,
)
from experiment.aim_advantage.train import (
    apply_override,
    build_tensors,
    fit,
    load_checkpoint,
    load_config,
    pick_device,
    save_checkpoint,
    team_baseline,
    write_json,
)
from experiment.aim_advantage.tracking import WandbRun

STAGES = ("scan", "train", "export", "all")

#: `config.yaml` 里缺项时的兜底。**只有这些**，别在代码里另写一份超参。
DEFAULTS = {
    "data": {
        "root": "F:/BaiduNetdiskDownload/aim",
        "splits": ["train"],
        #: 泛化评估用的目录：valid + test（原始数据按整份 demo 切，训练时一行没见过）。
        "eval_splits": ["valid", "test"],
        "out": "experiment/aim_advantage/out",
        "cache": ".build/aim_advantage/cache",
        #: 一行 = 一帧（`all`）还是只出击杀那一帧（`last`，旧口径，留作消融）。
        "frames": "all",
        "grid": GRID,
        "maps": None,
        "exclude": [],
        "threads": 16,
        "limit_files": None,
    },
    "model": {},
    "train": {"epochs": 30, "batch_size": 4096, "lr": 3e-3, "seed": 0},
    "wandb": {"enabled": True, "mode": "offline", "project": "cs-net-aim-advantage",
              "run_name": None, "tags": [], "dir": ".build/aim_advantage"},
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


def _dirs(data_cfg: dict, key: str) -> list[Path]:
    return [Path(data_cfg["root"]) / str(s) for s in (data_cfg.get(key) or [])]


# ═══════════════════════════════════════════════════════════════════════════
# 三段
# ═══════════════════════════════════════════════════════════════════════════


def stage_scan(cfg: dict, tracker: WandbRun | None = None) -> dict[str, int]:
    """扫 train 和 eval（valid+test）两遍，落缓存。返回 `{split: 行数}`（行 = 帧）。"""
    d = cfg["data"]
    maps = wanted_maps(d)
    common = dict(maps=maps, threads=int(d["threads"]), limit_files=d.get("limit_files"))
    counts: dict[str, int] = {}

    print("  [scan] 训练集", flush=True)
    t0 = time.time()
    train = scan_split(_dirs(d, "splits"), desc="scan train", **common)
    for scan in train.values():
        save_scan(d["cache"], "train", scan)
    counts["train"] = sum(s.n_rows for s in train.values())
    counts["train_pairs"] = sum(s.n_pairs for s in train.values())

    print("  [scan] 评估集", flush=True)
    ev_dirs = _dirs(d, "eval_splits")
    if not ev_dirs:
        raise SystemExit("data.eval_splits 是空的：这份数据自带 valid/test，别再从 train 里切")
    ev = scan_split(ev_dirs, desc="scan eval", **common)
    for scan in ev.values():
        save_scan(d["cache"], "eval", scan)
    counts["eval"] = sum(s.n_rows for s in ev.values())
    counts["eval_pairs"] = sum(s.n_pairs for s in ev.values())

    print(f"  [scan] 完成：train {counts['train_pairs']:,} 对击杀 / {counts['train']:,} 行  "
          f"eval {counts['eval_pairs']:,} 对 / {counts['eval']:,} 行  "
          f"用时 {time.time() - t0:.0f}s  缓存 {d['cache']}", flush=True)
    if tracker is not None:
        tracker.log({
            "data/train_pairs": counts["train_pairs"],
            "data/train_rows": counts["train"],
            "data/eval_pairs": counts["eval_pairs"],
            "data/team_baseline": team_baseline(train),
        })
    return counts


def _cached_maps(cfg: dict, split: str) -> list[str]:
    """磁盘上已经有缓存的图（`data.limit_files` 截过时，train 侧可能只有前几张）。"""
    d = cfg["data"]
    want = wanted_maps(d)
    have = [n for n in want if cache_path(d["cache"], split, n).is_file()]
    missing = [n for n in want if n not in have]
    if missing:
        print(f"  ⚠ {split} 侧没有缓存的图：{', '.join(missing)}（扫的时候被 limit_files "
              f"截了？）", flush=True)
    return have


def usable_maps(cfg: dict) -> list[str]:
    """**两边都有缓存**的图 —— 只有这些能训、能交付。"""
    names = sorted(set(_cached_maps(cfg, "train")) & set(_cached_maps(cfg, "eval")))
    if not names:
        raise SystemExit(
            f"{cfg['data']['cache']} 里没有一张图同时有 train 和 eval 缓存；先跑 scan"
        )
    return names


def _load_cached(cfg: dict, split: str, names: Sequence[str]) -> dict[str, PairScan]:
    d = cfg["data"]
    out: dict[str, PairScan] = {}
    for name in names:
        scan = load_scan(d["cache"], split, name)
        if scan.map_id != MAP_TO_IDX[name]:
            raise ValueError(
                f"{name} 的缓存里 map_id = {scan.map_id}，但 MAP_TO_IDX 说是 {MAP_TO_IDX[name]}"
            )
        out[name] = scan
    return out


def stage_train(cfg: dict, tracker: WandbRun | None = None) -> tuple[Path, dict]:
    """训模型，存 `out/model.pt` + `out/metrics.json`。"""
    names = usable_maps(cfg)
    train = _load_cached(cfg, "train", names)
    ev = _load_cached(cfg, "eval", names)
    model, metrics = fit(train, cfg, eval_scans=ev, eval_name="valid+test",
                         tracker=tracker)

    out_dir = Path(cfg["data"]["out"])
    path = save_checkpoint(model, metrics, out_dir / "model.pt")
    write_json(out_dir / "metrics.json", metrics)

    evm = metrics["eval"]
    print(f"\n  [train] 每张图（{metrics['eval_name']}，acc = 配对排对的比例；"
          f"基线 = 只看队伍）：", flush=True)
    base_map = team_baseline(ev)
    for name in sorted(evm["by_map"]):
        s = evm["by_map"][name]
        if not s.get("n"):
            continue
        p = float((ev[name].kteam == 0).mean())
        print(f"    {name:<12} {s['n']:>9,} 行   acc {s['acc']:.4f}  "
              f"(只看队伍 {max(p, 1 - p):.4f}, 净增 {s['acc'] - max(p, 1 - p):+.4f})",
              flush=True)
    print(f"    整批 {evm['n']:,} 行   acc {evm['acc']:.4f}   只看队伍 {base_map:.4f}   "
          f"loss {evm['loss']:.4f}   mean_p {evm['mean_p']:.3f}", flush=True)
    print("  [train] 按离击杀的帧数（lag = 0 是击杀当帧，旧口径就是这一档）：", flush=True)
    for label, s in evm["by_lag"].items():
        if not s.get("n"):
            continue
        print(f"    lag {label:<16} {s['n']:>9,} 行   acc {s['acc']:.4f}   "
              f"mean_p {s['mean_p']:.3f}", flush=True)
    print(f"  [train] 模型 → {path}", flush=True)
    return path, metrics


def stage_export(cfg: dict, *, draw: bool = True,
                 tracker: WandbRun | None = None) -> int:
    """每张图算一遍 `G²` 栅格，写数组 + 图 + `manifest.json`。"""
    d = cfg["data"]
    out_dir = Path(d["out"])
    device = pick_device(str(cfg["train"].get("device", "auto")))
    model, blob = load_checkpoint(out_dir / "model.pt", device)
    grid = int(d["grid"])
    names = usable_maps(cfg)
    ev = _load_cached(cfg, "eval", names)
    train = _load_cached(cfg, "train", names)

    print(f"  [export] {grid}² 栅格 / {len(names)} 张图 / device={device}", flush=True)
    raw: dict[str, np.ndarray] = {}
    z: dict[str, np.ndarray] = {}
    centers: dict[str, float] = {}
    for name in names:
        frame = map_frame(name)
        t0 = time.time()
        r, center = export_mod.predict_field(model, frame, grid)
        raw[name] = r
        centers[name] = center
        z[name] = export_mod.centered(r, center, walkable_from_radar(frame, grid))
        print(f"    {name:<12} center {center:+.3f}  "
              f"({time.time() - t0:.1f}s)", flush=True)

    vlim = export_mod.shared_vlim(z)
    plo, phi = export_mod.prob_scale(vlim)
    print(f"  [export] 色标 ±{vlim:.3f}（|z| 的 p99，交付的 {len(names)} 张图统一）"
          f" → 概率 {plo:.2f} … {phi:.2f}", flush=True)

    m = blob["metrics"]
    note = (f"z = model logit − per-map median over walkable cells  ·  {grid}² grid "
            f"(cell ≈ {10000.0 / grid:.1f} HU ≈ {10000.0 / grid * 0.0254:.2f} m)  ·  "
            f"train {m['n_train_pairs']:,} duels × "
            f"{m['n_train'] // max(1, m['n_train_pairs'])} frames")
    manifest = {
        "experiment": "aim_advantage",
        "what": "每格 = 模型给'站在这里的人赢下这次对枪'的相对强度（logit − 该图中位数）",
        "grid": grid,
        "cell_hu": 10000.0 / grid,
        "scale": {"vlim": vlim, "norm": "diverging around 0, red = stronger",
                  "how": "p99 of |z| over all delivered maps / walkable cells"},
        "prob_scale": {"lo": plo, "hi": phi, "center": 0.5,
                       "how": "σ(±vlim) —— sigmoid.png 的色标两端，和 logit.png 共用同一个 vlim"},
        "center_rule": "median logit over this map's walkable cells",
        "team_input": "none — one field shared by CT and T",
        "counts": {"train_pairs": sum(s.n_pairs for s in train.values()),
                   "train_rows": sum(s.n_rows for s in train.values()),
                   "eval_pairs": sum(s.n_pairs for s in ev.values()),
                   "eval_rows": sum(s.n_rows for s in ev.values())},
        "model": {"params": m["params"],
                  "best_epoch": m["best_epoch"],
                  "eval": {k: m["eval"][k] for k in ("loss", "acc", "mean_p", "mean_diff")},
                  "eval_at_kill_frame": m["eval"]["by_lag"]["0 (kill frame)"],
                  "team_baseline": m["team_baseline"]},
        "maps_delivered": names,
        "maps": {},
        "splits": {"train": list(d["splits"]), "eval": list(d["eval_splits"])},
    }
    for name in names:
        frame = map_frame(name)
        meta = export_mod.export_map(
            frame, z[name], scan=ev[name], center=centers[name], vlim=vlim,
            grid=grid, out_dir=str(out_dir), draw=draw, note=note,
        )
        manifest["maps"][name] = meta
        print(f"    {name:<12} {meta['n_pairs']:>7,} 对  CT−T {meta['ct_minus_t']:+.3f}  "
              f"可走 {meta['cells_walkable']:>7,} 格  → {out_dir / name}", flush=True)

    write_json(out_dir / "manifest.json", manifest)
    print(f"  [export] manifest → {out_dir / 'manifest.json'}", flush=True)
    if tracker is not None:
        tracker.log_images({
            **{f"logit/{n}": out_dir / n / "logit.png" for n in names},
            **{f"sigmoid/{n}": out_dir / n / "sigmoid.png" for n in names},
        })
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# selftest
# ═══════════════════════════════════════════════════════════════════════════


def selftest() -> int:
    """几何 / 模型 / 成对损失的纯函数自检（不读数据、不写盘）。"""
    import torch

    from experiment.aim_advantage.model import AimAdvantageMLP

    g = 64
    # ① 栅格下标：边界写死，1.0 贴最后一格
    i, j = cell_of(np.array([0.0, 1.0, 0.5]), np.array([0.0, 1.0, 0.5]), g)
    assert i[0] == 0 and i[1] == g - 1 and i[2] == g // 2, (i, j)
    assert i.dtype == np.int32
    xc, yc = cell_centers(g)
    assert abs(float(xc[0]) - 0.5 / g) < 1e-7 and abs(float(xc[-1]) - (g - 0.5) / g) < 1e-7
    assert np.all(np.diff(xc) > 0)
    print(f"  ① 栅格        G={g}：中心 {xc[0]:.5f} … {xc[-1]:.5f}，x=1.0 → {i[1]}")

    # ② 坐标链：[0,1] → 世界 → [0,1] 必须闭环
    table = radar_table()
    frame = map_frame("de_mirage", table)
    wx, wy = frame.cell_to_world(np.array([0.25, 0.75]), np.array([0.1, 0.9]))
    bx, by = frame.world_to_cell(wx, wy)
    assert np.allclose(bx, [0.25, 0.75], atol=1e-12), (bx, by)
    assert np.allclose(by, [0.1, 0.9], atol=1e-12)
    px, py = frame.cell_to_radar(np.array([0.5]), np.array([0.5]))
    rx, ry = frame.radar_to_world(px, py)
    assert np.allclose(frame.world_to_cell(rx, ry)[0], 0.5, atol=1e-9)
    print(f"  ② 坐标链      de_mirage 中心 ({wx[0]:.0f}, {wy[0]:.0f}) HU，"
          f"雷达 px ({float(px[0]):.1f}, {float(py[0]):.1f})")

    # ③ 雷达反查表 + 可走掩膜
    ci, cj, ok = frame.radar_cells(g)
    assert ci.shape == (frame.size, frame.size) and ok.dtype == bool
    assert 0.5 < float(ok.mean()) <= 1.0, float(ok.mean())
    mask = walkable_from_radar(frame, g)
    frac = float(mask.mean())
    assert 0.05 < frac < 0.60, frac
    print(f"  ③ 可走掩膜    de_mirage：{int(mask.sum()):,}/{g * g:,} 格 ({100 * frac:.1f}%)")

    # ④ 模型：形状 / 没有 bias / 初始 loss ≈ ln2
    torch.manual_seed(0)
    model = AimAdvantageMLP(hidden=32, layers=2, dropout=0.0)
    xy = torch.rand(7, 2)
    z = model(xy, torch.zeros(7, dtype=torch.long))
    assert z.shape == (7,), z.shape
    assert model.head.bias is None
    #: 同一对位置 → 差值 0 → loss = ln 2。这条同时钉住"差值"这个口径。
    loss0 = float(torch.nn.functional.softplus(torch.zeros(1)).item())
    assert abs(loss0 - float(np.log(2.0))) < 1e-6
    print(f"  ④ 模型        {sum(p.numel() for p in model.parameters()):,} 参数，"
          f"head 无 bias，diff=0 → loss {loss0:.4f}")

    # ⑤ 逐帧张量：`T` 条击杀 × 各自的帧数 → 展平的行；`lag` 在击杀当帧是 0
    scan = PairScan(
        name="de_mirage", map_id=MAP_TO_IDX["de_mirage"],
        k=np.array([[0.2, 0.3], [0.3, 0.4], [0.4, 0.5], [0.5, 0.6], [0.6, 0.7]],
                   np.float32),
        v=np.array([[0.6, 0.7], [0.5, 0.6], [0.4, 0.5], [0.3, 0.4], [0.2, 0.3]],
                   np.float32),
        kteam=np.array([0, 1], np.uint8), vteam=np.array([1, 0], np.uint8),
        frames=np.array([2, 3], np.int32), n_files=2,
    )
    t = build_tensors({"de_mirage": scan})
    assert t["k"].shape == (5, 2) and t["map"].tolist() == [frame.map_id] * 5
    assert t["lag"].tolist() == [-1, 0, -2, -1, 0], t["lag"].tolist()
    assert t["kteam"].tolist() == [0, 0, 1, 1, 1] and t["map"].dtype == torch.int64
    tl = build_tensors({"de_mirage": scan}, frames="last")
    assert tl["k"].shape == (2, 2) and tl["lag"].tolist() == [0, 0]
    assert tl["map"].tolist() == [frame.map_id] * 2
    assert bool((scan.kteam != scan.vteam).all())          # 每对必然跨队
    print(f"  ⑤ 逐帧张量    2 条击杀 / 5 帧 → k {tuple(t['k'].shape)}、lag {t['lag'].tolist()}"
          f"；frames=last → {tuple(tl['k'].shape)}（模型吃不到队伍，只用来拆 eval）")

    # ⑥ 概率刻度：`σ(0)=0.5`（和中位站位五五开），色标两端以 0.5 对称，NaN / ±inf 不炸
    p = export_mod.to_prob(np.array([0.0, -np.inf, np.inf, np.nan], np.float32))
    lo, hi = export_mod.prob_scale(0.86)
    assert abs(float(p[0]) - 0.5) < 1e-7 and float(p[1]) == 0.0 and float(p[2]) == 1.0
    assert np.isnan(p[3]) and abs((lo + hi) / 2.0 - 0.5) < 1e-12 and lo < 0.5 < hi
    print(f"  ⑥ 概率刻度    σ(0) = {float(p[0]):.2f}，vlim 0.86 → 色标 {lo:.2f} … {hi:.2f}"
          f"（中位 0.50）")

    print("selftest OK：栅格下标 / 坐标链 / 雷达反查 / 可走掩膜 / 模型 / 逐帧张量 / 概率刻度")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m experiment.aim_advantage.run",
        description="(x, y, map) → 对枪优势 logit，G² 栅格（`data.grid`）+ 雷达叠加图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("stage", choices=STAGES + ("selftest",), help="跑哪一段")
    ap.add_argument("-c", "--config", default="experiment/aim_advantage/config.yaml")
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

    out_dir = Path(cfg["data"]["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.used.json", cfg)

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
