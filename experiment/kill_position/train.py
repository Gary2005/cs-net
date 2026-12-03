"""训练：把 `data.scan` 扫出来的行拼成一个二分类问题，训 `KillPositionMLP`。

    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml

## 一个"样本"

    x     (N,2) float32   [0,1] 的归一化坐标（= `ctx_player` 前两列，见 `data.py`）
    y     (N,)  float32   0/1，默认 = `can_kill`（这一帧之后他还会不会拿到击杀）
    m     (N,)  int64     map_id（`constants.MAP_TO_IDX`）
    team  (N,)  int64     0 = CT / 1 = T（`ctx_player_team`，`-1` 的行在 scan 时就丢了）

损失 = `BCEWithLogitsLoss`。评估用 holdout（默认随机 2% 的行），**不是** valid/test
split：`prepare` 的 split 是**按 demo（= 一张图）**切的，某张图整个不在 train 里时
"用 valid 兜底"就变成跨图评估了，而这个实验本来就是所有图一起训、一起可视化 ——
所以这里只用行级 holdout，报告的是"模型有没有把这个位置分布里的结构学出来"。

指标**按队伍分开报**：CT / T 的站位分布不同、击杀率也不同，混在一起看会互相掩盖
（`holdout.auc` 是全体，`holdout.by_team` 是分队伍）。

⚠ holdout 的行**也参与了栅格统计**（`counts` / `sums` 是全量的），因为第 1 份交付物问的
是"训练数据有没有出现过"，不是"训练时有没有读到"。两者差 2% 的行，不影响结论。

## 为什么指标里一定要有 AUC

`acc` 在这个任务上会被正例率骗：`can_kill` 的正例率 ≈ 0.52（活人里），瞎猜全 1 就有
0.52。AUC 的基线恒 0.5，而且它和阈值无关 —— 我们要看的是"**排序**对不对"，因为交付的
热力图是给人看的相对高低。
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from experiment.kill_position.data import GRID, MAP_NAMES, N_TEAMS, TEAM_NAMES, MapScan
from experiment.kill_position.model import KillPositionMLP
from experiment.kill_position.tracking import WandbRun, progress

# ═══════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════


def load_config(path: str | Path) -> dict:
    """读 `config.yaml`（空文件当空 dict，缺的段用 `.get` 兜底）。"""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"找不到配置文件 {p}")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_override(cfg: dict, spec: str) -> None:
    """`"train.lr=1e-4"` → 改 `cfg` 里对应的项（值按 YAML 解析，不是全当字符串）。"""
    key, sep, raw = spec.partition("=")
    if not sep:
        raise SystemExit(f"--set 需要 KEY=VALUE，收到 {spec!r}")
    *parents, leaf = key.strip().split(".")
    node = cfg
    for p in parents:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[leaf] = yaml.safe_load(raw)


def pick_device(spec: str = "auto") -> torch.device:
    if spec and spec != "auto":
        return torch.device(spec)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════
# 指标（不装 sklearn：AUC 只有十几行，而且这里只需要它）
# ═══════════════════════════════════════════════════════════════════════════


def _average_ranks(a: np.ndarray) -> np.ndarray:
    """秩（1..N），并列取平均秩 —— 不这样做，AUC 会被大量并列的概率值带偏。"""
    n = a.shape[0]
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    starts = np.flatnonzero(np.r_[True, sa[1:] != sa[:-1]])
    ends = np.r_[starts[1:], n]
    avg = (starts + ends + 1).astype(np.float64) / 2.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC。全 0 / 全 1 的 y 没有定义，返回 nan。"""
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(np.asarray(p, dtype=np.float64))
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_report(y: np.ndarray, p: np.ndarray) -> dict:
    """logloss / brier / acc / auc + 正例率（`p` 是**概率**不是 logit）。"""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return {
        "n": int(y.size),
        "pos_rate": float(y.mean()) if y.size else float("nan"),
        "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "acc": float(((p >= 0.5) == (y >= 0.5)).mean()),
        "auc": auc(y, p),
    }


def report_by_team(y: np.ndarray, p: np.ndarray, team: np.ndarray) -> dict:
    """全体 + 分队伍。（`team` 只有 0/1 两档，未知的行在 scan 时就丢了。）"""
    y = np.asarray(y)
    out = binary_report(y, p)
    out["by_team"] = {}
    for t in np.unique(team):
        sel = team == t
        if int(sel.sum()) < 2:
            continue
        out["by_team"][str(int(t))] = binary_report(y[sel], np.asarray(p)[sel])
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


# ═══════════════════════════════════════════════════════════════════════════
# 拼张量 / 训练
# ═══════════════════════════════════════════════════════════════════════════


def build_tensors(
    scans: dict[str, MapScan],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """`{图名: MapScan}` → `(xy (N,2), map_id (N,), team (N,), y (N,), grp (N,))`。

    前四个是 torch 张量（训练用），`grp`（demo 序号）留成 numpy —— 它只在切 holdout
    时扫一遍，转成 int64 张量只会多占一倍内存。
    """
    xs, ys, ms, ts, gs = [], [], [], [], []
    for name in sorted(scans):
        s = scans[name]
        xs.append(s.x)
        ys.append(s.y)
        ms.append(np.full(s.n_rows, s.map_id, dtype=np.int64))
        ts.append(s.team.astype(np.int64))
        gs.append(s.grp)
    return (
        torch.from_numpy(np.concatenate(xs, axis=0).astype(np.float32)),
        torch.from_numpy(np.concatenate(ms)),
        torch.from_numpy(np.concatenate(ts)),
        torch.from_numpy(np.concatenate(ys).astype(np.float32)),
        np.concatenate(gs).astype(np.int32),
    )


def _as_long(a: np.ndarray) -> np.ndarray:
    """已经是 int64 就原样返回（157M 行的索引不能因为一次多余 copy 多吃 1.2 GB）。"""
    return a if a.dtype == np.int64 else a.astype(np.int64)


def _lr_at(step: int, total: int, base: float, warmup_frac: float, min_frac: float) -> float:
    """线性 warmup + 余弦退火到 `base * min_frac`。"""
    warm = max(1, int(total * float(warmup_frac)))
    if step < warm:
        return base * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return base * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _epoch_log(rec: dict, epoch: int) -> dict:
    """一个 epoch 的记录摊成 wandb 的扁平 key（`holdout/auc_CT` 这种在面板里好分组）。"""
    out: dict = {
        "epoch": epoch + 1,
        "lr": rec.get("lr"),
        "seconds": rec.get("seconds"),
        "train/logloss": rec.get("train_logloss"),
    }
    h = rec.get("holdout") or {}
    for k in ("logloss", "auc", "brier", "acc", "pos_rate", "n"):
        if k in h:
            out[f"holdout/{k}"] = h[k]
    for t, v in (h.get("by_team") or {}).items():
        out[f"holdout/auc_{TEAM_NAMES[int(t)]}"] = v["auc"]
    return {k: v for k, v in out.items() if v is not None}


def fit(scans: dict[str, MapScan], cfg: dict, *, eval_scans: dict[str, MapScan] | None = None,
        eval_name: str = "split", tracker: WandbRun | None = None,
        verbose: bool = True) -> tuple[nn.Module, dict]:
    """训练并返回 `(best 模型, 指标 dict)`。

    Args:
        scans: 训练行，按图分。
        eval_scans: **泛化评估用的行**（valid+test）。给了就用它当 holdout：训练用满
            100% 的 train，一行都不切；没给才退回"从 train 里切一刀"
            （`train.holdout_by` / `holdout_frac`）。
        eval_name: 指标里记的 eval 来源名（比如 `"valid+test"`），只是给人看的。
        tracker: `WandbRun`；`None` 或没启用时只打命令行。
        verbose: 打进度条和每轮一行汇总。
    """
    tcfg = cfg.get("train") or {}
    mcfg = cfg.get("model") or {}
    device = pick_device(str(tcfg.get("device", "auto")))
    seed = int(tcfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    xy, mid, team, y, grp = build_tensors(scans)
    n = int(xy.shape[0])
    if n == 0:
        raise SystemExit("一个训练行都没有：检查 data.root / data.split / data.maps")
    prior = float(y.mean().clamp(1e-3, 1 - 1e-3))
    bad = sorted({int(t) for t in torch.unique(team).tolist()} - set(range(N_TEAMS)))
    if bad:
        raise SystemExit(f"team 列出现了 {bad}，只认 0..{N_TEAMS - 1}（CT/T）")
    mcfg = {k: v for k, v in mcfg.items() if k != "device"}
    if int(mcfg.get("n_teams", N_TEAMS)) != N_TEAMS:
        raise SystemExit(f"model.n_teams={mcfg['n_teams']} 和数据里的 {N_TEAMS} 队不一致")
    if verbose:
        t_cnt = [int((team == t).sum()) for t in range(N_TEAMS)]
        print(f"  训练行 {n:,}  地图 {len(scans)} 张  正例率 {prior:.4f}  "
              + "  ".join(f"{TEAM_NAMES[t]} {t_cnt[t]:,}" for t in range(N_TEAMS)), flush=True)

    # ── 泛化评估怎么来 ──────────────────────────────────────────────────────
    #
    # 首选：用 valid+test 这两个 split（`eval_scans`）。它们本来就是**按整份 demo**
    # 切出去的、训练时一行都没见过，而且比从 train 里切 2% 大 5 倍（1,204 份 demo /
    # 1,610 万行 / 占 10.2%）。这样 train 可以 100% 用上，谁也不浪费。
    #
    # 退路：没有 eval split 时从 train 里切一刀（`holdout_by`）。**默认按 demo 整份切**，
    # 因为按行随机切是错的 —— 一个回合采样 1 s 一帧、标签是 `can_kill` 这种区间内持续为真
    # 的量，同回合相邻帧几乎重合，按行切等于把同一份信息摊在两边，模型只要认出"这是哪个
    # 回合"就能蒙对，AUC 会虚高。
    rng = np.random.default_rng(seed)
    train_idx: np.ndarray | None = None
    ev_tensors: tuple[torch.Tensor, ...]
    ev_idx: torch.Tensor | None = None
    if eval_scans:
        exy, emid, eteam, ey, egrp = build_tensors(eval_scans)
        if int(exy.shape[0]) == 0:
            raise SystemExit("eval 的行数是 0：检查 data.eval_splits 指到哪儿了")
        ev_tensors = (exy, emid, eteam, ey)
        ev_demos = int(np.unique(egrp).size)
        holdout_source = f"split:{eval_name}"
        del egrp, grp
        if verbose:
            print(f"  eval（不参与训练）：{ev_tensors[0].shape[0]:,} 行  "
                  f"{ev_demos} 份 demo  {holdout_source}", flush=True)
    else:
        frac = float(tcfg.get("holdout_frac", 0.02))
        by = str(tcfg.get("holdout_by", "demo"))
        ev_demos = 0
        holdout_source = "none"
        if frac <= 0:
            train_idx = None
        elif by == "row":
            perm = rng.permutation(n)
            n_hold = int(round(n * frac))
            hold, train_idx = perm[:n_hold], perm[n_hold:]
            holdout_source = f"row:{frac:.2%}"
        elif by == "demo":
            uniq = np.unique(grp)
            hold_demos = max(1, int(round(uniq.size * frac)))
            # 用查表代替 `np.isin`：157M 行的 `isin` 要排序一遍（十几秒 + 1 GB 临时内存），
            # 而 demo 号是 0..15711 的小整数，一张布尔表就是 O(N) 一次 gather。
            lut = np.zeros(int(uniq.max()) + 1, dtype=bool)
            lut[uniq[rng.permutation(uniq.size)[:hold_demos]]] = True
            is_hold = lut[grp]
            hold = np.nonzero(is_hold)[0]
            train_idx = np.nonzero(~is_hold)[0]
            ev_demos = hold_demos
            holdout_source = f"demo:{frac:.2%}"
            del is_hold
            if hold.size == 0 or train_idx.size == 0:
                raise SystemExit(
                    f"按 demo 切 holdout 切出了 {hold.size} 行验证 / {train_idx.size} 行训练。"
                    f" demo 太少（{uniq.size} 个）？把 holdout_frac 调大，或改 data.eval_splits"
                )
            if verbose:
                print(f"  holdout：{hold_demos}/{uniq.size} 份 demo 整份留出 → {hold.size:,} 行",
                      flush=True)
        else:
            raise SystemExit(f"train.holdout_by 只能是 'demo' 或 'row'，不是 {by!r}")
        ev_tensors = (xy, mid, team, y)
        ev_idx = torch.from_numpy(_as_long(hold)) if holdout_source != "none" else None
        del grp
    tr = None if train_idx is None else torch.from_numpy(_as_long(train_idx))
    del train_idx

    model = KillPositionMLP(prior=prior, **mcfg)
    model.to(device)

    epochs = int(tcfg.get("epochs", 12))
    bs = int(tcfg.get("batch_size", 8192))
    n_train = n if tr is None else int(tr.numel())
    steps_per_epoch = max(1, math.ceil(n_train / bs))
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg.get("lr", 3e-3)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
        betas=tuple(tcfg.get("betas", (0.9, 0.95))),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    clip = float(tcfg.get("grad_clip", 1.0) or 0.0)
    warmup = float(tcfg.get("warmup_frac", 0.02))
    min_frac = float(tcfg.get("min_lr_frac", 0.1))

    def evaluate(tensors: tuple[torch.Tensor, ...], idx: torch.Tensor | None = None) -> dict:
        """`tensors` = (xy, mid, team, y)。`idx=None` 表示整份（不额外占索引内存）。

        `ps` / `ys` / `ts` 都攒成 numpy 再拼：141M 行的评估如果攒 torch 张量，
        `team` 那一份是 int64（1.1 GB），没必要。
        """
        txy, tmid, tteam, ty = tensors
        m = int(txy.shape[0]) if idx is None else int(idx.numel())
        ps, ys, ts = [], [], []
        model.eval()
        with torch.no_grad():
            for a in range(0, m, 1 << 18):
                sel = slice(a, a + (1 << 18)) if idx is None else idx[a:a + (1 << 18)]
                logits = model(txy[sel].to(device), tmid[sel].to(device), tteam[sel].to(device))
                ps.append(torch.sigmoid(logits).float().cpu().numpy())
                ys.append(ty[sel].numpy())
                ts.append(tteam[sel].numpy().astype(np.int8))
        return report_by_team(np.concatenate(ys), np.concatenate(ps), np.concatenate(ts))

    has_eval = ev_idx is not None or eval_scans is not None
    best = {"auc": -1.0, "state": None, "epoch": -1}
    history: list[dict] = []
    step = 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.from_numpy(_as_long(rng.permutation(n if tr is None else tr.numpy())))
        run_loss, run_n = 0.0, 0
        t_ep = time.time()
        bar = progress(steps_per_epoch, f"epoch {epoch + 1}/{epochs}", unit="step")
        lr_now = float(tcfg.get("lr", 3e-3))
        for a in range(0, order.numel(), bs):
            b = order[a:a + bs]
            lr_now = _lr_at(step, total, float(tcfg.get("lr", 3e-3)), warmup, min_frac)
            for g in opt.param_groups:                       # 先设 lr，再 backward
                g["lr"] = lr_now
            logits = model(xy[b].to(device), mid[b].to(device), team[b].to(device))
            loss = loss_fn(logits, y[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            run_loss += float(loss.detach()) * b.numel()
            run_n += int(b.numel())
            step += 1
            bar.update(1)
            if step % 50 == 0:                               # 每步都刷太费
                bar.set_postfix_str(
                    f"loss {run_loss / max(run_n, 1):.4f}  lr {lr_now:.1e}")
        bar.close()
        rec = {"epoch": epoch, "train_logloss": run_loss / max(run_n, 1),
               "lr": lr_now, "seconds": time.time() - t_ep}
        if has_eval:
            rec["holdout"] = evaluate(ev_tensors, ev_idx)
            if verbose:
                h = rec["holdout"]
                bt = h.get("by_team") or {}
                extra = "  ".join(
                    f"{TEAM_NAMES[int(t)]} auc {v['auc']:.3f}" for t, v in bt.items()
                )
                print(f"  epoch {epoch + 1:>2}/{epochs}  train {rec['train_logloss']:.4f}  "
                      f"holdout logloss {h['logloss']:.4f}  auc {h['auc']:.4f}  "
                      f"{extra}  {time.time() - t0:.0f}s", flush=True)
            if rec["holdout"]["auc"] > best["auc"]:
                best = {"auc": rec["holdout"]["auc"], "epoch": epoch,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        else:
            if verbose:
                print(f"  epoch {epoch + 1:>2}/{epochs}  train {rec['train_logloss']:.4f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        history.append(rec)
        if tracker is not None:
            # 不传 `step=`：wandb 自己按 log 调用次数递增。显式给 step 又和别的 log 混用
            # 会撞上 "step 必须单调递增" 的检查，然后静静丢掉数据。
            tracker.log(_epoch_log(rec, epoch))

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    metrics = {
        "rows": n,
        "train_rows": n_train,
        "holdout_rows": (int(ev_tensors[0].shape[0]) if ev_idx is None else int(ev_idx.numel()))
        if has_eval else 0,
        "holdout_source": holdout_source,
        "holdout_demos": int(ev_demos),
        "pos_rate": prior,
        "epochs": epochs,
        "device": str(device),
        "best_epoch": int(best["epoch"]),
        "holdout": evaluate(ev_tensors, ev_idx) if has_eval else None,
        "train": evaluate((xy, mid, team, y), tr) if has_eval else None,
        "history": history,
        "maps": [scans[name].name for name in sorted(scans)],
        "map_ids": {name: int(scans[name].map_id) for name in sorted(scans)},
        "teams": list(TEAM_NAMES),
        "grid": GRID,
        "seconds": time.time() - t0,
    }
    if tracker is not None:
        h = metrics.get("holdout") or {}
        tracker.log({
            "final/best_epoch": metrics["best_epoch"] + 1,
            "final/holdout_auc": h.get("auc"),
            "final/holdout_logloss": h.get("logloss"),
            "final/seconds": metrics["seconds"],
        })
    return model, metrics


# ═══════════════════════════════════════════════════════════════════════════
# 存盘 / 读盘
# ═══════════════════════════════════════════════════════════════════════════


def save_checkpoint(model: nn.Module, metrics: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": model.config(),
            "metrics": metrics,
        },
        path,
    )
    return path


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[KillPositionMLP, dict]:
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    model = KillPositionMLP(**blob["config"])
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    return model, blob.get("metrics") or {}


def write_json(path: str | Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


__all__ = [
    "MAP_NAMES",
    "apply_override",
    "auc",
    "binary_report",
    "build_tensors",
    "fit",
    "load_checkpoint",
    "load_config",
    "pearson",
    "pick_device",
    "save_checkpoint",
    "write_json",
]
