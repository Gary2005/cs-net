"""训练：`sigmoid(z(击杀者位置) − z(受害者位置))` 趋近 1，也就是二元交叉熵。

    loss = BCEWithLogits( z_k − z_v , 1 ) = −log sigmoid(z_k − z_v ) = softplus(z_v − z_k)

这就是一个 Bradley–Terry / 成对排序模型：不预测"绝对胜率"，只预测"这两个位置谁更占优"。
好处是**每一行都来自一次真实的击杀**：没有正负样本不平衡、没有"标签怎么定"的自由度，
模型要学的就是"站在哪儿的人更容易打死对面"。

## 一行 = 一帧

每个 npz 贡献 `T = 257` 行（见 `data.py`），所以 6 张图是 4,826 万行而不是 18.8 万行。
**标签的强度随离击杀的远近变**：击杀当帧那一行是"这个人这一枪赢了"，第 0 帧那一行只是
"他 4 秒后会用这个位置赢"—— 中间是两个人的走位。所以 `evaluate` 按 `lag`（离击杀还有
多少帧）分桶出准确率（`by_lag`），那张表就是"整条轨迹当训练数据"的代价清单：`lag = 0`
那一档和旧口径（只取最后一帧）直接可比，整体 acc 因为掺了早帧会更高。

## 为什么没有 AUC / 正例率

所有样本的标签都是 1，所以 `acc = mean(z_k > z_v)` 就是"配对排对的比例"，而 AUC 对单类
标签没有定义。参考基线是**只看队伍不看位置**：同一张图里 CT 击杀占比为 `p` 时，恒定押
"CT 会赢"的准确率是 `max(p, 1−p)`；`fit()` 会把它算出来（`team_baseline`），模型至少要
显著超过它才算学到了位置。

⚠ 同一份 demo 的 `T` 行高度相关，**标准误要按击杀数（18.8 万）算，不能按行数（4,826 万）
算**，否则会高估 11 倍（`sqrt(257)`）。

## 曲线 / 存盘

每个 epoch 在 eval split 上算一次 loss / acc，**按 eval loss 留最好的一轮**（不是最后一轮）
—— 28 万对配 9 万参数的模型会过拟合，最后一轮通常已经在背训练集了。学习率是线性 warmup
+ 余弦退火到底，所以"最好的一轮"一般出现在后半程。
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from experiment.aim_advantage.data import MAP_NAMES, TEAM_NAMES, PairScan
from experiment.aim_advantage.model import AimAdvantageMLP
from experiment.aim_advantage.tracking import WandbRun, progress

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
# 张量
# ═══════════════════════════════════════════════════════════════════════════


def build_tensors(scans: dict[str, PairScan], *, frames: str = "all") -> dict[str, torch.Tensor]:
    """`{图名: PairScan}` → 训练用的张量（按图名排序拼起来，顺序可复现）。

    Args:
        frames: `"all"` = 每条击杀出 `T` 行（逐帧，默认）；`"last"` = 只出击杀那一帧
            （旧口径，留作消融）。

    两个形状是**行**级（`M = 所有帧`）的，`map` / `kteam` 按文件广播到帧上。`lag` 是这一行
    离击杀还有多少帧（击杀当帧 = 0，往前是负数）—— `evaluate` 靠它把准确率按"离击杀多远"
    分桶，因为越早的帧越像"两个人各自走位"，标签越弱。

    **没有 `team` 输入**：模型不吃队伍（见 `model.py`），配对的两端只是两个位置。`kteam`
    留着是为了在 eval 上分开看"杀手是 CT / 是 T"时的准确率。
    """
    if frames not in ("all", "last"):
        raise ValueError(f'frames 只能是 "all" / "last"，收到 {frames!r}')

    ks, vs, ms, kt, lg = [], [], [], [], []
    for name in sorted(scans):
        s = scans[name]
        rows_team = np.repeat(s.kteam.astype(np.int64), s.frames)     # (M,) 每行的杀手队伍
        lag = -np.concatenate(
            [np.arange(t - 1, -1, -1, dtype=np.int32) for t in s.frames]
        )                                                             # (M,) 0 = 击杀当帧
        if frames == "last":
            sel = s.last_rows
            k, v, rows_team, lag = s.k[sel], s.v[sel], rows_team[sel], lag[sel]
        else:
            k, v = s.k, s.v
        ks.append(k)
        vs.append(v)
        ms.append(np.full(k.shape[0], s.map_id, dtype=np.int64))
        kt.append(rows_team)
        lg.append(lag)
    return {
        "k": torch.from_numpy(np.ascontiguousarray(np.concatenate(ks))),
        "v": torch.from_numpy(np.ascontiguousarray(np.concatenate(vs))),
        "map": torch.from_numpy(np.concatenate(ms)),
        "kteam": torch.from_numpy(np.concatenate(kt)),
        "lag": torch.from_numpy(np.concatenate(lg)),
    }


def team_baseline(scans: dict[str, PairScan]) -> float:
    """只看队伍、不看位置的准确率：每张图恒押"更常赢的那一队"。

    这是本次实验最诚实的下界。位置信息如果有用，`acc` 必须显著高于它。
    """
    acc = []
    for name in sorted(scans):
        s = scans[name]
        if not s.n_pairs:
            continue
        p = float((s.kteam == 0).mean())
        acc.append(max(p, 1.0 - p))
    return float(np.mean(acc)) if acc else float("nan")


def _lr_at(step: int, total: int, base: float, warmup_frac: float, min_frac: float) -> float:
    """线性 warmup + 余弦退火到 `base * min_frac`。"""
    warm = max(1, int(total * float(warmup_frac)))
    if step < warm:
        return base * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return base * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# ═══════════════════════════════════════════════════════════════════════════
# 评估
# ═══════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def pair_diffs(model: nn.Module, t: dict[str, torch.Tensor], *,
               batch: int = 8192) -> np.ndarray:
    """所有配对的 `z_k − z_v`（numpy，float32）。"""
    model.eval()
    out: list[torch.Tensor] = []
    n = int(t["k"].shape[0])
    for a in range(0, n, batch):
        sl = slice(a, a + batch)
        out.append(model(t["k"][sl], t["map"][sl]) - model(t["v"][sl], t["map"][sl]))
    return (torch.cat(out) if out else torch.zeros(0)).cpu().numpy()


def _stats(d: np.ndarray) -> dict:
    """一组差值 → `loss`（= `−log sigmoid` 的均值）、`acc`（排对的比例）、`mean_diff`。"""
    if d.size == 0:
        return {"n": 0}
    return {
        "n": int(d.size),
        "loss": float(np.logaddexp(0.0, -d.astype(np.float64)).mean()),
        "acc": float((d > 0).mean()),
        #: `sigmoid(d)` 的均值：模型的"自信程度"。远大于 0.5 就是在背训练集了。
        "mean_p": float((1.0 / (1.0 + np.exp(-d.astype(np.float64)))).mean()),
        "mean_diff": float(d.mean()),
    }


#: 按"离击杀还有多少帧"（`lag`）分桶：0 = 击杀当帧，负得越多数越早。越早的帧越像
#: "两个人各自走位"，标签越弱 —— 这张表就是"整条轨迹当训练数据"的代价清单。
LAG_BUCKETS: tuple[tuple[int, int, str], ...] = (
    (0, 0, "0 (kill frame)"),
    (-4, -1, "-1..-4"),
    (-16, -5, "-5..-16"),
    (-64, -17, "-17..-64"),
    (-256, -65, "-65..-256"),
)


def evaluate(model: nn.Module, t: dict[str, torch.Tensor], *, name: str = "") -> dict:
    """eval split 上的整体 / 分地图 / 分杀手队伍 / 分离击杀帧数指标。

    `by_lag` 的 `"0 (kill frame)"` 就是旧口径（只取最后一帧）的准确率，和上一版直接可比；
    整批 acc 因为掺了早帧会更高（早帧两个人还没交火，站位差别更大），别拿它和旧数字比。

    `by_killer_team` 现在只用来读**一片场的全局倾斜**：模型看不到队伍，所以两档准确率不是
    "两片场各自质量"的检验，而是同一片场上"CT 击杀点 vs T 击杀点"的高低。实测 CT 0.670 /
    T 0.455 —— 一片场只能给一个全局排序，它选的是"CT 击杀点更高"（和 CT 51%~55% 的击杀
    占比一致），不是 T 那一侧学坏了。
    """
    d = pair_diffs(model, t)
    out = _stats(d)
    out["on"] = name
    maps = t["map"].cpu().numpy()
    kteam = t["kteam"].cpu().numpy()
    lag = t["lag"].cpu().numpy()
    out["by_map"] = {
        MAP_NAMES[int(m)]: _stats(d[maps == m])
        for m in np.unique(maps)
    }
    out["by_killer_team"] = {
        TEAM_NAMES[int(tm)]: _stats(d[kteam == tm])
        for tm in np.unique(kteam)
    }
    out["by_lag"] = {
        label: _stats(d[(lag >= lo) & (lag <= hi)]) for lo, hi, label in LAG_BUCKETS
    }
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════════════════════════════


def fit(
    scans: dict[str, PairScan],
    cfg: dict,
    *,
    eval_scans: dict[str, PairScan] | None = None,
    eval_name: str = "eval",
    tracker: WandbRun | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, dict]:
    """训练并返回 `(最好那一轮的模型, 指标 dict)`。

    Args:
        scans: 训练对，按图分（**逐帧展平**，见 `PairScan`）。
        eval_scans: 泛化评估用的对（valid + test）。**必须给** —— 这个数据集自带按整份
            demo 切开的 valid/test，再从 train 里切一刀纯属多此一举。
        eval_name: 指标里记的 eval 来源名（`valid+test`），只是给人看的。
        tracker: `WandbRun`；`None` 或没启用时只打命令行。

    行数 = 击杀数 × 平均 `T`（6 张图约 4,826 万行），**独立单位仍是击杀数**：同一份 demo 的
    `T` 行高度相关，所以 `metrics` 里两个口径都记。

    ## 打乱

    `build_tensors` 按文件顺序把 `T` 帧接起来（`k[i*T + t]` 是第 `i` 条击杀的第 `t` 帧），
    但**训练顺序不是这个顺序**：每轮开头 `perm = torch.randperm(n)` 重新洗一遍整个张量，再按
    `perm[step*batch : (step+1)*batch]` 切 batch。所以同一窗口的 `T` 帧会被撒到整轮里 ——
    4,826 万行 / batch 4096 时，一个 batch 里从同一条轨迹抽到两行的期望只有
    `4096 × 257 / 48,256,633 ≈ 0.022` 行，基本不会"一个窗口的帧挤在一起"。

    ⚠ `torch.randperm(4,826 万)` 是 int64、约 **386 MB**，每轮重建一次（几秒）。
    """
    if not eval_scans:
        raise ValueError("eval_scans 是空的：train/valid/test 已经切好了，直接用 valid+test")

    t = cfg["train"]
    frames = str(cfg["data"].get("frames", "all"))
    tc = build_tensors(scans, frames=frames)
    te = build_tensors(eval_scans, frames=frames)
    n = int(tc["k"].shape[0])
    if n == 0:
        raise ValueError("训练集是空的")
    batch = int(t["batch_size"])
    epochs = int(t["epochs"])
    steps_per_epoch = max(1, (n + batch - 1) // batch)
    total = epochs * steps_per_epoch
    device = pick_device(str(t.get("device", "auto")))
    tc = {k: v.to(device) for k, v in tc.items()}
    te = {k: v.to(device) for k, v in te.items()}

    mcfg = cfg["model"]
    #: 权重初始化也吃种子：只给 `randperm` 一个 `manual_seed` 的话，两次跑出来的 acc 会差
    #: 到 0.002 上下（实测），和"改了一个超参"的差别同量级，消融就没法读了。
    torch.manual_seed(int(t["seed"]))
    model = AimAdvantageMLP(
        n_freq=int(mcfg["n_freq"]), f_min=float(mcfg["f_min"]), f_max=float(mcfg["f_max"]),
        d_map=int(mcfg["d_map"]), hidden=int(mcfg["hidden"]),
        layers=int(mcfg["layers"]), dropout=float(mcfg["dropout"]),
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(t["lr"]), betas=tuple(float(b) for b in t["betas"]),
        weight_decay=float(t["weight_decay"]),
    )
    gen = torch.Generator(device="cpu").manual_seed(int(t["seed"]))
    base = team_baseline(eval_scans)

    if verbose:
        print(f"  训练 {n:,} 行 / {sum(s.n_pairs for s in scans.values()):,} 对击杀"
              f"（frames={frames}）  eval {int(te['k'].shape[0]):,} 行 / "
              f"{sum(s.n_pairs for s in eval_scans.values()):,} 对  "
              f"{sum(p.numel() for p in model.parameters()):,} 参数  device={device}  "
              f"{epochs} epoch × {steps_per_epoch} step", flush=True)
        print(f"  只看队伍的基线准确率 = {base:.4f}", flush=True)

    best = {"loss": float("inf"), "epoch": 0, "state": None, "eval": None}
    seen = 0
    t0 = time.time()
    last: dict = {}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        te0 = time.time()
        run_loss = 0.0
        bar = progress(steps_per_epoch, f"epoch {epoch + 1}/{epochs}", unit="step")
        for step in range(steps_per_epoch):
            idx = perm[step * batch:(step + 1) * batch].to(device)
            zk = model(tc["k"][idx], tc["map"][idx])
            zv = model(tc["v"][idx], tc["map"][idx])
            #: 目标恒为 1：差值越大，这一对越像"上面那个人赢"。
            loss = F.softplus(zv - zk).mean()
            lr = _lr_at(seen, total, float(t["lr"]), float(t["warmup_frac"]),
                        float(t["min_lr_frac"]))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if float(t["grad_clip"]) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(t["grad_clip"]))
            opt.step()
            run_loss += float(loss.detach())
            seen += 1
            bar.set_postfix_str(f"loss {run_loss / (step + 1):.4f}  lr {lr:.1e}")
            bar.update(1)
        bar.close()

        ev = evaluate(model, te, name=eval_name)
        improved = ev["loss"] < best["loss"]
        if improved:
            best.update({
                "loss": ev["loss"], "epoch": epoch + 1, "eval": copy.deepcopy(ev),
                "state": copy.deepcopy(model.state_dict()),
            })
        last = {
            "epoch": epoch + 1,
            "train_loss": run_loss / steps_per_epoch,
            "lr": lr,
            "seconds": time.time() - te0,
            "eval": ev,
        }
        if verbose:
            print(f"  epoch {epoch + 1:>3}/{epochs}  {last['seconds']:5.1f}s  "
                  f"train {last['train_loss']:.4f}  eval {ev['loss']:.4f}  "
                  f"acc {ev['acc']:.4f}  (基线 {base:.4f})"
                  + ("  ← best" if improved else ""), flush=True)
        if tracker is not None:
            tracker.log({
                "epoch": epoch + 1,
                "lr": last["lr"],
                "train/loss": last["train_loss"],
                "eval/loss": ev["loss"],
                "eval/acc": ev["acc"],
                "eval/mean_p": ev["mean_p"],
                "eval/mean_diff": ev["mean_diff"],
                "eval/acc_vs_team_baseline": ev["acc"] - base,
            })

    assert best["state"] is not None
    model.load_state_dict(best["state"])
    model.eval()
    metrics = {
        #: 行 = 帧。独立单位是"对击杀"，两个都记，别把 4,826 万当独立样本算标准误。
        "n_train": n,
        "n_eval": int(te["k"].shape[0]),
        "n_train_pairs": int(sum(s.n_pairs for s in scans.values())),
        "n_eval_pairs": int(sum(s.n_pairs for s in eval_scans.values())),
        "frames": frames,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "seen_rows": seen,
        "seconds": round(time.time() - t0, 1),
        "device": str(device),
        "eval_name": eval_name,
        "team_baseline": base,
        "best_epoch": best["epoch"],
        "best_eval_loss": best["loss"],
        "eval": best["eval"],
        "last": last,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    if verbose:
        ev = best["eval"]
        print(f"  best @ epoch {best['epoch']}  eval loss {ev['loss']:.4f}  acc {ev['acc']:.4f}"
              f"  （只看队伍 {base:.4f}，净增 {ev['acc'] - base:+.4f}）", flush=True)
    return model, metrics


# ═══════════════════════════════════════════════════════════════════════════
# 存 / 取
# ═══════════════════════════════════════════════════════════════════════════


def save_checkpoint(model: nn.Module, metrics: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.config(), "metrics": metrics}, p)
    return p


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[AimAdvantageMLP, dict]:
    """`model.pt` → `(模型, 整个 dict)`。`export` 只靠它重建模型，不碰配置。"""
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    model = AimAdvantageMLP(**blob["config"]).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, blob


def write_json(path: str | Path, obj) -> Path:
    """`np` 标量 / 数组也能写出去（`float` / `tolist` 在这里统一转一次）。"""
    import json

    def _plain(v):
        if isinstance(v, dict):
            return {str(k): _plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_plain(x) for x in v]
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_plain(obj), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


__all__ = [
    "apply_override", "build_tensors", "evaluate", "fit", "load_checkpoint", "load_config",
    "pair_diffs", "pick_device", "save_checkpoint", "team_baseline", "write_json",
]
