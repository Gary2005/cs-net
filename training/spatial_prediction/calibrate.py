"""在 valid 上拟合 temperature scaling（每个 head 一组 T + bias），在 test 上报告
校准前后的 Accuracy / loss / ECE，最后导出一份**带校准参数**的权重。

    # 默认：读 <run>.yaml（老布局 <run>/config.yaml），valid 拟合 → test 评估
    python -m training.spatial_prediction.calibrate models/spatial_prediction/20261203-193249.pt

    # 产物落到别处 / 换个名字
    python -m training.spatial_prediction.calibrate runs/spatial/<name>/best.pt \
        --out models/spatial_prediction --name <run>-cal

产物（`<out>/<name>/`，三个文件，`app/ai/models.py::pinned_run` 认这个扁平布局）：

    <name>.pt          `scripts/export_weights.py` 导出的权重，**带 `calibration` 块**
    <name>.yaml        模型结构（`model:` 段，和训练时一模一样）
    calibration.json   测试报告：5 个 head 各自的校准前后指标 + T / bias + 数据规模

## 5 个 head 各自一组参数

    head            输出             kind        T      bias
    win             (B,)            binary      标量    1 个数
    alive           (B,10)          binary      标量    1 个数（10 个玩家共用）
    can_kill        (B,10)          binary      标量    1 个数（10 个玩家共用）
    next_death      (B,11)          multiclass  标量    11 个数（每类一个）
    next_kill       (B,11)          multiclass  标量    11 个数（每类一个）

`alive` / `can_kill` 的 bias 是**共享的标量**而不是 10 个：这两列的概率只取决于
"这个玩家"，10 个槽位没有任何语义差异（`model.py` 明确没用槽位编号），给它们
各一个 bias 只会拟合出 10 个噪声。11 类的 `next_*` 不一样：类别的先验本来就偏
（实测 `NO_EVENT` 占 9%），bias 必须逐类。

## 权重口径：按回合计权

和训练时的 `valid/*` 一致（`SpatialDataset.sample_weights()`：每行 `1/K`，每个
回合总权重相等）。`alive` / `can_kill` 再乘活人掩码 —— 死人那两列恒 False，不掩
掉的话拟合会朝"免费的 0"偏。指标里的 `n` 是**有效权重非零**的元素个数。

## 拟合用的 logit 缓存

先跑一遍前向，把**未校准**的 logit（死人列填 `MASKED_LOGIT = -1e4`，不能是
`-inf`：除以 T 对 T 求导会出 nan）全部缓到 CPU，再在缓存上拟合 / 算 before-after。
LBFGS 每次线搜索都要重算 loss，重跑前向既慢、又会因为数据管线里的随机性（虽然
这里没有）变成"每次都不一样的目标函数"。
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.calibration import (
    MASKED_LOGIT,
    SPATIAL_TASK,
    Calibration,
    binary_logits,
    binary_metrics,
    build_model,
    default_config_path,
    export_calibrated,
    fit_binary,
    fit_multiclass,
    load_inference,
    multiclass_logits,
    multiclass_metrics,
    report_header,
    round_floats,
)
from training.spatial_prediction.dataset import SpatialDataset, make_loader
from training.spatial_prediction.model import loss_weights_of

_TASK = SPATIAL_TASK.task
_MULTICLASS_HEADS = tuple(h.name for h in SPATIAL_TASK.heads if h.kind == "multiclass")
_HEADS = SPATIAL_TASK.names()


# ═══════════════════════════════════════════════════════════════════════════
# 数据
# ═══════════════════════════════════════════════════════════════════════════


def _dataset(root: str, split: str) -> SpatialDataset:
    try:
        return SpatialDataset(root, split=split)
    except FileNotFoundError as exc:
        raise SystemExit(f"[spatial] {exc}") from exc


@contextlib.contextmanager
def _autocast(dtype: torch.dtype | None, device: torch.device) -> Iterator[None]:
    if dtype is None:
        yield
    else:
        with torch.autocast(device_type=device.type, dtype=dtype):
            yield


@torch.no_grad()
def _collect(
    model: torch.nn.Module,
    loader: DataLoader,
    sample_weights: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    max_batches: int,
    desc: str,
) -> dict[str, torch.Tensor]:
    """跑一遍 loader，把 5 个 head 的**未校准** logit / 标签 / 权重缓存到 CPU。"""
    cache: dict[str, list[torch.Tensor]] = {
        "win_logits": [], "win_target": [],
        "alive_logits": [], "alive_target": [], "alive_mask": [],
        "can_kill_logits": [], "can_kill_target": [], "can_kill_mask": [],
        "next_death_logits": [], "next_death_target": [],
        "next_kill_logits": [], "next_kill_target": [],
        "row_w": [],
    }
    pos = 0
    for i, batch in enumerate(tqdm(loader, desc=desc, unit="batch", leave=False,
                                   disable=None)):
        n = int(batch["ct_win"].shape[0])
        w = torch.from_numpy(np.ascontiguousarray(sample_weights[pos:pos + n]))
        pos += n
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with _autocast(amp_dtype, device):
            raw = model(batch)
        alive = batch["ctx_player_mask"].bool()
        valid = torch.cat([alive, alive.new_ones(n, 1)], dim=1)
        cache["win_logits"].append(raw["logit_win"].float().cpu())
        cache["win_target"].append(batch["ct_win"].to(torch.float32).cpu())
        for head, label_key in (("alive", "alive_end"), ("can_kill", "can_kill")):
            cache[f"{head}_logits"].append(raw[f"logit_{head}"].float().cpu())
            cache[f"{head}_target"].append(batch[label_key].to(torch.float32).cpu())
            cache[f"{head}_mask"].append(alive.cpu())
        for head in _MULTICLASS_HEADS:
            # 死人的列在 forward 里是 `finfo.min`：除以 T 会溢出成 `-inf`，而
            # `-inf` 对 T 求导是 nan。统一换成有限的 `MASKED_LOGIT`（softmax 里
            # 照样精确下溢成 0）。
            z = raw[f"logit_{head}"].float().masked_fill(~valid, MASKED_LOGIT)
            cache[f"{head}_logits"].append(z.cpu())
            cache[f"{head}_target"].append(batch[head].long().cpu())
        cache["row_w"].append(w.cpu())
        if max_batches and i + 1 >= max_batches:
            break
    out: dict[str, torch.Tensor] = {}
    for key, chunks in cache.items():
        if not chunks:
            raise SystemExit(f"[spatial] {desc}: 一个 batch 都没跑到")
        out[key] = torch.cat(chunks)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 拟合 / 指标
# ═══════════════════════════════════════════════════════════════════════════


def _head_tensors(
    cache: Mapping[str, torch.Tensor], head: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """`(logits, targets, weights, kind)`；`alive` / `can_kill` 的权重是逐人的。"""
    kind = SPATIAL_TASK.head(head).kind
    z, y = cache[f"{head}_logits"], cache[f"{head}_target"]
    if head in ("alive", "can_kill"):
        w = cache["row_w"][:, None] * cache[f"{head}_mask"].to(torch.float32)
    else:
        w = cache["row_w"]
    return z, y, w, kind


def _fit_head(cache: Mapping[str, torch.Tensor], head: str) -> Any:
    z, y, w, kind = _head_tensors(cache, head)
    if kind == "binary":
        return fit_binary(z.reshape(-1), y.reshape(-1), w.reshape(-1))
    return fit_multiclass(z, y.long(), w)


def _head_report(
    cache: Mapping[str, torch.Tensor],
    head: str,
    calibration: Calibration | None,
    *,
    bins: int,
) -> dict[str, float]:
    """一个 head 在缓存上的 before（`calibration=None`）/ after 指标。"""
    z, y, w, kind = _head_tensors(cache, head)
    if calibration is not None:
        z = (
            binary_logits(calibration, head, z)
            if kind == "binary"
            else multiclass_logits(calibration, head, z)
        )
    if kind == "binary":
        return binary_metrics(z.reshape(-1), y.reshape(-1), w.reshape(-1), bins=bins)
    return multiclass_metrics(z, y.long(), w, bins=bins)


def _split_report(
    cache: Mapping[str, torch.Tensor],
    calibration: Calibration | None,
    loss_weights: Mapping[str, float],
    *,
    bins: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        head: _head_report(cache, head, calibration, bins=bins) for head in _HEADS
    }
    out["loss_total"] = float(
        sum(loss_weights.get(head, 1.0) * out[head]["loss"] for head in _HEADS)
    )
    return out


def _print_split(name: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    print(f"[spatial] {name}（按回合计权）")
    print(f"  {'head':<11} {'n':>9}  {'acc':>7} {'loss':>7} {'ece':>7}"
          f"   →  {'acc':>7} {'loss':>7} {'ece':>7}")
    for head in _HEADS:
        b, a = before[head], after[head]
        print(
            f"  {head:<11} {b['n']:>9,}  {b['acc']:.4f} {b['loss']:.4f} "
            f"{b['ece']:.4f}   →  {a['acc']:.4f} {a['loss']:.4f} {a['ece']:.4f}"
        )
    print(
        f"  {'total':<11} {'':>9}  {'':>7} {before['loss_total']:.4f} {'':>7}"
        f"   →  {'':>7} {after['loss_total']:.4f}"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════


def _run_name(weights: Path) -> str:
    return weights.parent.name if weights.stem in ("last", "best") else weights.stem


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="spatial_prediction 概率校准（valid 拟合 5 个 head 的 T+bias，"
                    "test 报告校准前后指标）"
    )
    ap.add_argument("pth", type=Path, help="训练产物：<run>.pt / <run>/last.pt / <run>/best.pt")
    ap.add_argument("-c", "--config", type=Path, default=None,
                    help="config.yaml（默认取权重旁边那份）")
    ap.add_argument("-o", "--out", type=Path, default=Path("models/spatial_prediction"),
                    help="产物父目录（默认 models/spatial_prediction）")
    ap.add_argument("--name", default=None, help="产物目录名（默认 <run>-calibrated）")
    ap.add_argument("--valid-split", default="valid", help="拟合用的 split（默认 valid）")
    ap.add_argument("--test-split", default="test", help="评估用的 split（默认 test）")
    ap.add_argument("--bins", type=int, default=15, help="ECE 分桶数（默认 15）")
    ap.add_argument("--batch-size", type=int, default=None, help="默认取 config 的 data.batch_size")
    ap.add_argument("--num-workers", type=int, default=None,
                    help="默认取 config 的 data.num_workers")
    ap.add_argument("--max-valid-batches", type=int, default=0, help="只跑前 N 个 batch（0 = 全部）")
    ap.add_argument("--max-test-batches", type=int, default=0, help="只跑前 N 个 batch（0 = 全部）")
    ap.add_argument("--amp", choices=("bf16", "fp16", "off"), default=None,
                    help="前向精度（默认取 config 的 train.amp）")
    ap.add_argument("--device", default=None, help="cuda / cpu（默认有卡就用卡）")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的产物目录")
    args = ap.parse_args(argv)

    weights = args.pth.expanduser()
    if not weights.is_file():
        raise SystemExit(f"[spatial] 没有这个文件：{weights}")
    try:
        config = (args.config.expanduser() if args.config else default_config_path(weights))
    except FileNotFoundError as exc:
        raise SystemExit(f"[spatial] {exc}") from exc
    cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    dc = cfg.get("data") or {}
    tc = cfg.get("train") or {}
    root = dc.get("root")
    if not root:
        raise SystemExit(f"[spatial] {config} 里没有 data.root，不知道去哪读样本")

    name = args.name or f"{_run_name(weights)}-calibrated"
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.set_float32_matmul_precision("high")
    amp = str(args.amp or tc.get("amp") or "bf16").lower()
    if amp not in ("bf16", "fp16", "off"):
        raise SystemExit(f"[spatial] 不认识的 amp：{amp!r}")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[amp]
    loss_weights = loss_weights_of(tc.get("loss_weights"))

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model" not in checkpoint:
        raise SystemExit(f"[spatial] {weights} 不是训练存档（里面没有 'model'）")

    model = build_model(_TASK, cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    print(
        f"[spatial] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M 参数 · "
        f"{weights.name} · {config.name} · {device} · {amp}"
    )
    print(f"[spatial] 数据根目录 {root} · loss 权重 {loss_weights}")

    batch_size = int(args.batch_size or dc.get("batch_size") or 512)
    workers = int(args.num_workers if args.num_workers is not None
                  else dc.get("num_workers", 8))
    pin_memory = bool(dc.get("pin_memory", True))
    loader_kw = dict(batch_size=batch_size, num_workers=workers, shuffle=False,
                     drop_last=False, pin_memory=pin_memory, buffer_rows=None)

    valid_ds = _dataset(str(root), args.valid_split)
    valid_cache = _collect(
        model, make_loader(valid_ds, **loader_kw), valid_ds.sample_weights(),
        device, amp_dtype, max_batches=args.max_valid_batches, desc="valid",
    )
    print(f"[spatial] valid: {len(valid_ds.files)} 回合 / {len(valid_ds):,} 行")

    print("[spatial] 在 valid 上拟合 5 个 head 的 T + bias（加权 NLL，LBFGS）…")
    heads = {}
    for head in _HEADS:
        heads[head] = _fit_head(valid_cache, head)
        hc = heads[head]
        bias = hc.bias[0] if len(hc.bias) == 1 else f"{len(hc.bias)} 维"
        print(f"  {head:<11} T = {hc.temperature:.6f}  bias = {bias}")
    calibration = Calibration(task=_TASK, heads=heads)

    test_ds = _dataset(str(root), args.test_split)
    test_cache = _collect(
        model, make_loader(test_ds, **loader_kw), test_ds.sample_weights(),
        device, amp_dtype, max_batches=args.max_test_batches, desc="test",
    )
    print(f"[spatial] test: {len(test_ds.files)} 回合 / {len(test_ds):,} 行")

    valid_before = _split_report(valid_cache, None, loss_weights, bins=args.bins)
    valid_after = _split_report(valid_cache, calibration, loss_weights, bins=args.bins)
    test_before = _split_report(test_cache, None, loss_weights, bins=args.bins)
    test_after = _split_report(test_cache, calibration, loss_weights, bins=args.bins)
    _print_split("valid", valid_before, valid_after)
    _print_split("test", test_before, test_after)
    print(
        f"[spatial] ECE（test，{args.bins} 桶）："
        + "  ".join(
            f"{head} {test_before[head]['ece']:.4f} → {test_after[head]['ece']:.4f}"
            for head in _HEADS
        )
    )

    report = report_header(_TASK, weights=weights, config=config, checkpoint=checkpoint)
    report.update(
        {
            "data": {
                "root": str(root),
                "valid": {
                    "split": args.valid_split,
                    "files": len(valid_ds.files),
                    "rows": len(valid_ds),
                },
                "test": {
                    "split": args.test_split,
                    "files": len(test_ds.files),
                    "rows": len(test_ds),
                },
            },
            "calibration": calibration.to_dict(),
            "metrics": {
                "valid": {"before": round_floats(valid_before),
                          "after": round_floats(valid_after)},
                "test": {"before": round_floats(test_before),
                         "after": round_floats(test_after)},
            },
            "settings": {
                "bins": int(args.bins),
                "batch_size": batch_size,
                "amp": amp,
                "device": str(device),
                "loss_weights": loss_weights,
                "weighting": "每条回合总权重相等（sample_weights）；alive/can_kill 再乘活人掩码",
            },
        }
    )

    paths = export_calibrated(
        checkpoint,
        calibration,
        config=config,
        out_dir=args.out,
        name=name,
        report=report,
        force=args.force,
    )
    # 自检：产物必须能被**同一个**推理入口读回来（否则网页上就是 503）。
    inference = load_inference(_TASK, paths["weights"], paths["config"], device="cpu")
    print(
        f"[ok] {paths['weights']}（{paths['weights'].stat().st_size / 2**20:.1f} MB）"
        f" · {len(inference.calibration.heads)} 个 head"
    )
    print(f"[ok] {paths['config']}")
    print(f"[ok] {paths['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
