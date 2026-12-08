"""在 valid 上拟合 temperature scaling（T + bias），在 test 上报告校准前后的
Accuracy / loss / ECE，最后导出一份**带校准参数**的权重。

    # 默认：读 <run>.yaml（老布局 <run>/config.yaml），valid 拟合 → test 评估
    python -m training.aim.calibrate models/aim/20261207-141313.pt

    # 产物落到别处 / 换个名字
    python -m training.aim.calibrate <run>/last.pt --out models/aim --name <run>-cal

产物（`<out>/<name>/`，三个文件，`app/ai/models.py::pinned_run` 认这个扁平布局）：

    <name>.pt          `scripts/export_weights.py` 导出的权重，**带 `calibration` 块**
    <name>.yaml        模型结构（`model:` 段，和训练时一模一样）
    calibration.json   测试报告：校准前后的 acc / loss / ECE + T / bias + 数据规模

## 为什么 valid 上要 A/B 两条方向都喂

磁盘上的 aim 样本**恒为正样本**（`ctx_player_mask` 里 1 = 击杀者、2 = 受害者，
`label = True`）。只拿正样本拟合 temperature scaling 会得到"把 p 推到 1"的退化
解 —— 而网页要的是"任意一对 (A, B)，A 击杀 B 的概率"，两种方向都会出现。

所以默认 `--swap both`：同一条样本正向 + 反向各算一次（反向 = `swap_ab`，标签
`False`），标签天然 50/50。`model.antisym: true` 时两个方向的 logit 精确互为
相反数，这只是同一件事换个说法；`antisym: false` 的老模型也一样对（两个方向本来
就是两条独立的样本）。metric 因此是**平衡准确率 / 平衡 ECE**。

`--swap random` 用 `AimDataset` 的随机对调（同一份数据只算一遍、每轮重摇），
`--swap none` 只拟正样本 —— 后者只适合"我只关心正类置信度"的场合，一般别用。

## 输入分布：和训练完全一致

valid / test 走的就是训练那条 `__getitem__`（`AimDataset` 的默认 `augment=True`，
和 `train.py::try_split` 一字不差）：每条样本每轮从 `[6, T]` 里摇一个 `T'`、只留
最后 `T'` 帧、`seconds` 对零。**不做整窗、不做固定长度** —— 固定 4 秒整窗只是
训练分布里 `T' = T` 的那一个点（252 个里的 1 个），拿它拟合等于换个分布。

代价：同一个 ckpt 跑两次 T 会差一点（和训练 `valid/*` 的抽样噪声同源）。

## 指标口径

* `loss` = 逐预测点 BCE（和 `aim_loss` 同口径）。
* `acc` = 逐预测点准确率；`acc_last` = 每条窗口最后一列（"看完整个窗口"）的准确率。
* `ece` = 15 桶（`--bins`）等宽 ECE，比较 `mean(p)` 与 `mean(y)`。
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

from training.aim.dataset import AimDataset, collate_aim, swap_ab
from training.calibration import (
    AIM_TASK,
    Calibration,
    binary_logits,
    binary_metrics,
    build_model,
    default_config_path,
    export_calibrated,
    fit_binary,
    load_inference,
    report_header,
    round_floats,
)

_TASK = AIM_TASK.task


# ═══════════════════════════════════════════════════════════════════════════
# 数据
# ═══════════════════════════════════════════════════════════════════════════


class _SwappedView(Dataset):
    """`AimDataset` 外面套一层：只做 A/B 对调（反向 + 标签取反）。

    窗口长度**不在这里管**：`AimDataset(augment=True)` 自己会随机截断，和
    `train.py::try_split` 走的是同一条 `__getitem__`。
    """

    def __init__(self, base: Dataset, *, swap: bool) -> None:
        self.base = base
        self.swap = bool(swap)

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.base[i]
        if self.swap:
            swap_ab(item)
        return item


def _to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@contextlib.contextmanager
def _autocast(dtype: torch.dtype | None, device: torch.device) -> Iterator[None]:
    if dtype is None:
        yield
    else:
        with torch.autocast(device_type=device.type, dtype=dtype):
            yield


def _make_dataset(
    root: str, split: str, *, swap: str
) -> ConcatDataset | _SwappedView:
    """按 `--swap` 组数据集；split 不存在时抛一条带路径的 SystemExit。

    不传 `augment=False`：和 `train.py::try_split` 一样走随机截断（`T' ~ U{6, T}`，
    每轮重摇），valid / test 就是训练分布本身。
    """

    def make(*, swap_flag: bool) -> AimDataset:
        try:
            return AimDataset(root, split=split, augment=True, swap=swap_flag)
        except FileNotFoundError as exc:
            raise SystemExit(f"[aim] {exc}") from exc

    if swap == "both":
        # 同一个 base 实例给两个视图用：`load_arrays` 每次都重新解压，`swap_ab` 改的
        # 是自己那份，互不影响。
        base = make(swap_flag=False)
        return ConcatDataset(
            [_SwappedView(base, swap=False), _SwappedView(base, swap=True)]
        )
    if swap == "random":
        return _SwappedView(make(swap_flag=True), swap=False)
    return _SwappedView(make(swap_flag=False), swap=False)


def _loader(ds: Dataset, *, batch_size: int, workers: int, pin_memory: bool) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_aim,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


@torch.no_grad()
def _collect(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    max_batches: int,
    desc: str,
) -> dict[str, torch.Tensor]:
    """跑一遍 loader，把**未校准**的逐点 logit / 标签缓存到 CPU。

    拟合要反复算同一个 loss（LBFGS 每次线搜索都要），重跑前向既慢又会被随机截断
    变成"每次都不一样的目标函数"。所以先跑一遍、把 logits 拷到 CPU（float32），
    后面拟合和 before/after 指标都在这份缓存上做。
    """
    logits: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    last_idx: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    offset = 0
    for i, batch in enumerate(tqdm(loader, desc=desc, unit="batch", leave=False,
                                   disable=None)):
        batch = _to_device(batch, device)
        with _autocast(amp_dtype, device):
            z = model(batch)["logits"]
        z = z.float()
        mask = batch["frame_mask"]
        label = batch["label"].to(torch.float32)
        n = mask.sum(1)                                  # 每条窗口的真帧数
        starts = torch.cumsum(n, 0) - n                  # 每条窗口在扁平点里的起点
        logits.append(z[mask].cpu())
        targets.append(label[:, None].expand_as(z)[mask].cpu())
        last_idx.append((offset + starts + n - 1).cpu())
        labels.append(label.cpu())
        offset += int(n.sum())
        if max_batches and i + 1 >= max_batches:
            break
    return {
        "logits": torch.cat(logits) if logits else torch.zeros(0),
        "targets": torch.cat(targets) if targets else torch.zeros(0),
        "last_idx": torch.cat(last_idx) if last_idx else torch.zeros(0, dtype=torch.int64),
        "labels": torch.cat(labels) if labels else torch.zeros(0),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 指标
# ═══════════════════════════════════════════════════════════════════════════


def _acc_last(logits: torch.Tensor, last_idx: torch.Tensor, labels: torch.Tensor) -> float:
    """每条窗口最后一列的准确率（`acc_last` 的训练口径）。"""
    if last_idx.numel() == 0:
        return 0.0
    p = logits.sigmoid()[last_idx]
    return float(((p > 0.5) == (labels > 0.5)).float().mean())


def _split_report(
    cache: Mapping[str, torch.Tensor],
    calibration: Calibration | None,
    *,
    bins: int,
) -> dict[str, Any]:
    """一个 split 的 before（`calibration=None`）/ after 指标。"""
    logits = cache["logits"]
    cal_logits = logits if calibration is None else binary_logits(
        calibration, "aim", logits
    )
    metrics = binary_metrics(cal_logits, cache["targets"], bins=bins)
    metrics["acc_last"] = _acc_last(cal_logits, cache["last_idx"], cache["labels"])
    metrics["windows"] = int(cache["last_idx"].numel())
    return metrics


def _print_pair(name: str, before: Mapping[str, float], after: Mapping[str, float]) -> None:
    print(
        f"[aim] {name:<5}  n={before['n']:>9,}  "
        f"before  acc {before['acc']:.4f}  loss {before['loss']:.4f}  "
        f"ece {before['ece']:.4f}  (last {before['acc_last']:.4f})"
    )
    print(
        f"                 {'':>9}  "
        f"after   acc {after['acc']:.4f}  loss {after['loss']:.4f}  "
        f"ece {after['ece']:.4f}  (last {after['acc_last']:.4f})"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════


def _run_name(weights: Path) -> str:
    return weights.parent.name if weights.stem in ("last", "best") else weights.stem


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="aim 概率校准（valid 拟合 T+bias，test 报告校准前后指标）"
    )
    ap.add_argument("pth", type=Path, help="训练产物：<run>.pt / <run>/last.pt / <run>/best.pt")
    ap.add_argument("-c", "--config", type=Path, default=None,
                    help="config.yaml（默认取权重旁边那份）")
    ap.add_argument("-o", "--out", type=Path, default=Path("models/aim"),
                    help="产物父目录（默认 models/aim）")
    ap.add_argument("--name", default=None, help="产物目录名（默认 <run>-calibrated）")
    ap.add_argument("--swap", choices=("both", "random", "none"), default="both",
                    help="A/B 方向怎么喂（both = 正反各一条，标签 50/50，默认）")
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
        raise SystemExit(f"[aim] 没有这个文件：{weights}")
    try:
        config = (args.config.expanduser() if args.config else default_config_path(weights))
    except FileNotFoundError as exc:
        raise SystemExit(f"[aim] {exc}") from exc
    cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    dc = cfg.get("data") or {}
    tc = cfg.get("train") or {}
    root = dc.get("root")
    if not root:
        raise SystemExit(f"[aim] {config} 里没有 data.root，不知道去哪读样本")

    name = args.name or f"{_run_name(weights)}-calibrated"
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.set_float32_matmul_precision("high")
    amp = str(args.amp or tc.get("amp") or "bf16").lower()
    if amp not in ("bf16", "fp16", "off"):
        raise SystemExit(f"[aim] 不认识的 amp：{amp!r}")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[amp]

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model" not in checkpoint:
        raise SystemExit(f"[aim] {weights} 不是训练存档（里面没有 'model'）")

    model = build_model(_TASK, cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    print(
        f"[aim] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M 参数 · "
        f"{weights.name} · {config.name} · {device} · {amp}"
    )
    print(f"[aim] 数据根目录 {root}（和训练同分布：随机截断, swap={args.swap}）")

    batch_size = int(args.batch_size or dc.get("batch_size") or 32)
    workers = int(args.num_workers if args.num_workers is not None
                  else dc.get("num_workers", 0))
    pin_memory = bool(dc.get("pin_memory", True))

    valid_ds = _make_dataset(str(root), args.valid_split, swap=args.swap)
    valid_cache = _collect(
        model,
        _loader(valid_ds, batch_size=batch_size, workers=workers, pin_memory=pin_memory),
        device, amp_dtype, max_batches=args.max_valid_batches, desc="valid",
    )
    if valid_cache["logits"].numel() == 0:
        raise SystemExit(f"[aim] {root}/{args.valid_split} 里没有可用的预测点")

    print("[aim] 在 valid 上拟合 T + bias（加权 BCE，LBFGS）…")
    head = fit_binary(valid_cache["logits"], valid_cache["targets"])
    calibration = Calibration(task=_TASK, heads={"aim": head})
    print(f"[aim] T = {head.temperature:.6f}  bias = {head.bias[0]:+.6f}")

    test_ds = _make_dataset(str(root), args.test_split, swap=args.swap)
    test_cache = _collect(
        model,
        _loader(test_ds, batch_size=batch_size, workers=workers, pin_memory=pin_memory),
        device, amp_dtype, max_batches=args.max_test_batches, desc="test",
    )
    if test_cache["logits"].numel() == 0:
        raise SystemExit(f"[aim] {root}/{args.test_split} 里没有可用的预测点")

    valid_before = _split_report(valid_cache, None, bins=args.bins)
    valid_after = _split_report(valid_cache, calibration, bins=args.bins)
    test_before = _split_report(test_cache, None, bins=args.bins)
    test_after = _split_report(test_cache, calibration, bins=args.bins)
    _print_pair("valid", valid_before, valid_after)
    _print_pair("test", test_before, test_after)
    print(
        f"[aim] ECE {test_before['ece']:.4f} → {test_after['ece']:.4f}"
        f"（test，{args.bins} 桶）"
    )

    report = report_header(_TASK, weights=weights, config=config, checkpoint=checkpoint)
    report.update(
        {
            "data": {
                "root": str(root),
                "augment": True,          # 随机截断，和 train.py::try_split 同一条路径
                "swap": args.swap,
                "valid": {
                    "split": args.valid_split,
                    "windows": valid_before["windows"],
                    "points": valid_before["n"],
                },
                "test": {
                    "split": args.test_split,
                    "windows": test_before["windows"],
                    "points": test_before["n"],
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
                "weighting": "每条预测点等权（loss）/ 逐点 acc",
            },
        }
    )

    if args.swap == "none":
        print("[aim] ⚠ --swap none：标签全是正样本，ECE / acc 只反映正类置信度")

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
        f" · T={inference.calibration.head('aim').temperature:.6f}"
    )
    print(f"[ok] {paths['config']}")
    print(f"[ok] {paths['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
