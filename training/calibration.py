"""概率校准（temperature scaling + bias）—— **唯一**的推理入口。

## 为什么需要

训练目标（BCE / CE）只关心"排序对不对"，不关心概率的**数值**：模型可以把
A 击杀 B 的概率报成 0.93，而实际频率只有 0.72。ECE（expected calibration
error）量的就是"报出来的置信度"和"实际对的比例"差多少。

校准只学**两个**参数（每个 head 一组），在 valid 上拟、在 test 上报：

    z' = z / T + b        p' = sigmoid(z')   （二分类）
                          p' = softmax(z')   （11 类）

`T` 是温度（> 0，参数化成 `exp(log_t)` 保证恒正）。二分类头的 `b` 是**标量**；
11 类头的 `b` 是 **11 维向量** —— softmax 对"所有类一起加同一个常数"不变，所以
只有"每一类一个 bias"才表达得出"先验偏了"这件事（见 `fit_multiclass`）。

## 为什么是**唯一**入口

`app/ai/service.py`、`scripts/training_data_visualizer/aim/predict.py`、
`training/aim/weapon_embedding.py` 这些地方以前各自 `logits.sigmoid()` /
`logits.softmax(-1)`。校准之后"各自算"就是 bug 的来源（漏一处 = 网页上出现
一份没校准的概率）。所以概率**只能**从这里出：

    inf = load_inference(task, weights, config)   # → AimInference / SpatialInference
    p = inf.probs(batch)                          # 已套过 T + bias

存档里没有 `calibration` 块（= 训练直出的旧权重）会抛
`NotCalibratedError`，**不退回**未校准的概率 —— 先用
`training/aim/calibrate.py` / `training/spatial_prediction/calibrate.py` 产出一份
带 T / bias 的权重。

## 训练时的指标不受影响

`training/*/train.py` 里的 `valid/*` 是**训练口径**（未校准，和 train loss 同
一条曲线），不走这里。这不是"漏了一个入口"：校准参数就是拿那个未校准的输出
拟合出来的，训练过程中它还不存在。
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

# ═══════════════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════════════

#: 存档里放校准参数的那个键。`scripts/export_weights.py` 必须把它留下来。
CALIBRATION_KEY = "calibration"

#: 存档格式版本。改**语义**（不是加字段）时才 +1，老存档会被明确拒绝。
CALIBRATION_VERSION = 1

#: `next_death` / `next_kill` 的类别数：10 个玩家 + `NO_EVENT`。和
#: `training/spatial_prediction/model.py::NO_EVENT` 对齐（那边 `assert NO_EVENT == 10`）。
N_EVENT_CLASSES = 11

#: 被 mask 掉的类别（死人的列）填的**有限** logit。不能用 `-inf` / `finfo.min`：
#: temperature 要除以它，`-inf / T` 对 T 的梯度是 `nan`，会把拟合直接搞坏；
#: `-1e4` 在 softmax 里精确下溢成 0（`exp(-1e4 - max)`），和
#: `training/spatial_prediction/model.py::MASK_NEG` 同一个理由、同一个量级。
MASKED_LOGIT = -1.0e4


class NotCalibratedError(RuntimeError):
    """权重里没有 T / bias（训练直出的旧存档），不能拿来做概率推理。

    这不是"服务器内部错误"，是一条**给人看**的说明：告诉对方先跑哪个脚本。
    """


# ═══════════════════════════════════════════════════════════════════════════
# head 的声明：每个任务有哪些头、各自是二分类还是多分类
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class HeadSpec:
    """一个输出头的形状。`kind` 只有 `"binary"` / `"multiclass"` 两种。"""

    name: str
    kind: str
    n_classes: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("binary", "multiclass"):
            raise ValueError(f"head {self.name!r} 的 kind 只能是 binary / multiclass")
        if self.kind == "multiclass" and not self.n_classes:
            raise ValueError(f"多分类 head {self.name!r} 必须给 n_classes")


@dataclass(frozen=True)
class TaskSpec:
    """一个任务的完整输出头表（顺序 = 报告里出现的顺序）。"""

    task: str
    heads: tuple[HeadSpec, ...]

    def __post_init__(self) -> None:
        if not self.heads:
            raise ValueError(f"任务 {self.task!r} 至少要有一个 head")
        names = [h.name for h in self.heads]
        if len(set(names)) != len(names):
            raise ValueError(f"任务 {self.task!r} 的 head 重名：{names}")

    def names(self) -> tuple[str, ...]:
        return tuple(h.name for h in self.heads)

    def head(self, name: str) -> HeadSpec:
        for h in self.heads:
            if h.name == name:
                return h
        raise KeyError(f"任务 {self.task!r} 没有 head {name!r}（有 {self.names()}）")


AIM_TASK = TaskSpec("aim", (HeadSpec("aim", "binary"),))

SPATIAL_TASK = TaskSpec(
    "spatial_prediction",
    (
        HeadSpec("win", "binary"),
        HeadSpec("alive", "binary"),
        HeadSpec("can_kill", "binary"),
        HeadSpec("next_death", "multiclass", N_EVENT_CLASSES),
        HeadSpec("next_kill", "multiclass", N_EVENT_CLASSES),
    ),
)

#: 任务名 → 头表。`PINNED_WEIGHTS` 的 key 用的就是这些名字。
TASKS: dict[str, TaskSpec] = {spec.task: spec for spec in (AIM_TASK, SPATIAL_TASK)}

#: 每个任务建议跑的校准脚本（错误信息里直接贴出来）。
_SCRIPTS = {
    "aim": "python -m training.aim.calibrate <run>/last.pt",
    "spatial_prediction": "python -m training.spatial_prediction.calibrate <run>/last.pt",
}


def task_spec(task: str) -> TaskSpec:
    """按任务名取头表；没登记的任务直接报出可选值。"""
    try:
        return TASKS[task]
    except KeyError:
        raise ValueError(f"没登记的 task {task!r}，可选：{sorted(TASKS)}") from None


# ═══════════════════════════════════════════════════════════════════════════
# 参数：一个 head 的 T + bias，以及整个任务的 Calibration
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class HeadCalibration:
    """一个 head 的 `z' = z / T + b`。

    `bias` 的长度：二分类是 1（标量），多分类是 `n_classes`（每类一个；最后一类
    是参考类，恒 0，见 `fit_multiclass`）。
    """

    kind: str
    temperature: float
    bias: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.kind not in ("binary", "multiclass"):
            raise ValueError(f"kind 只能是 binary / multiclass，收到 {self.kind!r}")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError(f"temperature 必须是正的有限数，收到 {self.temperature!r}")
        if not self.bias:
            raise ValueError("bias 不能是空的")
        if self.kind == "binary" and len(self.bias) != 1:
            raise ValueError(f"二分类 head 的 bias 必须是标量，收到 {len(self.bias)} 个")
        if not all(math.isfinite(b) for b in self.bias):
            raise ValueError(f"bias 里必须是有限数，收到 {self.bias!r}")

    @property
    def T(self) -> float:
        """温度（`temperature` 的短名字，报告 / JSON 里用它）。"""
        return self.temperature

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "T": self.temperature, "bias": list(self.bias)}


@dataclass(frozen=True)
class Calibration:
    """一个任务的全部 head 的校准参数（存档里的 `ckpt["calibration"]`）。"""

    task: str
    heads: Mapping[str, HeadCalibration]
    version: int = CALIBRATION_VERSION

    def __post_init__(self) -> None:
        spec = task_spec(self.task)
        unknown = sorted(set(self.heads) - set(spec.names()))
        missing = sorted(set(spec.names()) - set(self.heads))
        if unknown or missing:
            raise ValueError(
                f"任务 {self.task!r} 的 head 对不上：多了 {unknown}，少了 {missing}"
            )
        for name in spec.names():
            got = self.heads[name]
            want = spec.head(name)
            if got.kind != want.kind:
                raise ValueError(
                    f"head {name!r} 的 kind 是 {got.kind!r}，期望 {want.kind!r}"
                )
            if want.kind == "multiclass" and len(got.bias) != int(want.n_classes):
                raise ValueError(
                    f"head {name!r} 的 bias 有 {len(got.bias)} 维，期望 {want.n_classes}"
                )

    # ── 取 / 转 ────────────────────────────────────────────────────────────

    def head(self, name: str) -> HeadCalibration:
        try:
            return self.heads[name]
        except KeyError:
            raise KeyError(f"任务 {self.task!r} 没有 head {name!r}") from None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "task": self.task,
            "heads": {k: v.to_dict() for k, v in self.heads.items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Calibration":
        """存档里的那块 dict → `Calibration`（形状 / 版本不对就大声报错）。"""
        if not isinstance(payload, Mapping):
            raise ValueError(f"calibration 应该是 dict，收到 {type(payload).__name__}")
        version = int(payload.get("version", 0))
        if version != CALIBRATION_VERSION:
            raise ValueError(
                f"calibration 版本是 {version}，本代码只认 {CALIBRATION_VERSION}"
            )
        task = str(payload.get("task") or "")
        raw_heads = payload.get("heads")
        if not isinstance(raw_heads, Mapping):
            raise ValueError("calibration.heads 应该是 dict")
        heads: dict[str, HeadCalibration] = {}
        for name, raw in raw_heads.items():
            if not isinstance(raw, Mapping):
                raise ValueError(f"calibration.heads[{name!r}] 应该是 dict")
            heads[str(name)] = HeadCalibration(
                kind=str(raw.get("kind") or ""),
                temperature=float(raw.get("T", raw.get("temperature", float("nan")))),
                bias=tuple(float(b) for b in (raw.get("bias") or ())),
            )
        return cls(task=task, heads=heads, version=version)


def read_calibration(checkpoint: Any, task: str | None = None) -> Calibration:
    """从 checkpoint 里取 `calibration` 块；没有 / 不对就抛 `NotCalibratedError`。

    `checkpoint` 可以是 `torch.load` 出来的整个存档，也可以直接是 `state_dict`
    （旧扁平文件）—— 后者一定没有校准块，同样报错，只是提示不一样。
    """
    if not isinstance(checkpoint, Mapping):
        raise NotCalibratedError(_not_calibrated_message(task, "存档不是 dict"))
    if "model" not in checkpoint:
        raise NotCalibratedError(
            _not_calibrated_message(task, "这是一份裸 state_dict，不是训练存档")
        )
    raw = checkpoint.get(CALIBRATION_KEY)
    if not raw:
        raise NotCalibratedError(_not_calibrated_message(task, "没有 calibration 块"))
    try:
        calibration = Calibration.from_dict(raw)
    except (TypeError, ValueError) as exc:
        raise NotCalibratedError(f"calibration 块读不了：{exc}") from exc
    if task is not None and calibration.task != task:
        raise NotCalibratedError(
            f"calibration 是给 {calibration.task!r} 的，这里要的是 {task!r}"
        )
    return calibration


def _not_calibrated_message(task: str | None, why: str) -> str:
    hint = _SCRIPTS.get(task or "", "python -m training.<task>.calibrate <run>/last.pt")
    return (
        f"这份权重没有概率校准参数（{why}）。\n"
        f"    推理必须带 T / bias —— 先跑：{hint}\n"
        f"    产出的 <run>-calibrated.pt 才带 calibration 块（不兼容训练直出的旧权重）。"
    )


def attach_calibration(checkpoint: Mapping[str, Any], calibration: Calibration) -> dict[str, Any]:
    """把校准块塞进一份存档（返回新 dict，不动入参）。

    优化器状态**不在这里删**：`scripts/export_weights.py` 就是干这个的，让它保留
    唯一的删/留规则（这样两条导出路径不会各删一套、各留一套）。
    """
    if not isinstance(checkpoint, Mapping) or "model" not in checkpoint:
        raise ValueError("不是训练存档（没有 'model' 键），没法挂校准参数")
    out = dict(checkpoint)
    out[CALIBRATION_KEY] = calibration.to_dict()
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 拟合：valid 上只学 T + bias（LBFGS 最小化加权 NLL）
# ═══════════════════════════════════════════════════════════════════════════


class _BinaryScale(nn.Module):
    """`z / exp(log_t) + b`（两个标量）。"""

    def __init__(self) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp() + self.bias


class _MulticlassScale(nn.Module):
    """`z / exp(log_t) + b`，`b` 是 `n_classes - 1` 维。

    为什么是 `n - 1` 维而不是 `n` 维：softmax 对"所有类一起加同一个常数"不变，
    `b` 沿全 1 方向的分量**不可辨识**（Hessian 奇异，LBFGS 会在这条零曲率方向上
    乱走）。把最后一类钉成 0 就是选一个规范：`b[-1] = 0`，其余 `n-1` 个自由。
    存档里仍然存满 `n` 维（最后一维 0），形状稳定、也好读。
    """

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"多分类至少 2 类，收到 {n_classes}")
        self.n_classes = int(n_classes)
        self.log_t = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(self.n_classes - 1, dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        bias = torch.cat([self.bias, self.bias.new_zeros(1)])
        return logits / self.log_t.exp() + bias


def _as_tensor(value: Any, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """numpy / list / tensor → 指定 device + dtype 的 tensor（不原地改入参）。

    `torch.as_tensor` 对同 dtype 的 CPU tensor 是**零拷贝**，后续如果哪里原地改了
    它就会污染调用方的缓存（校准脚本里那张 logits 缓存要反复用）。这里统一
    `to()` 一次，保证拿到的是自己的副本。
    """
    t = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return t.to(device=device, dtype=dtype)


def _weight_tensor(weights: Any, n: int, device: torch.device) -> torch.Tensor:
    if weights is None:
        return torch.ones(n, dtype=torch.float32, device=device)
    w = _as_tensor(weights, device=device, dtype=torch.float32).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"weights 有 {w.shape[0]} 个，logits 有 {n} 行")
    return w


def fit_binary(
    logits: Any,
    targets: Any,
    weights: Any = None,
    *,
    max_iter: int = 100,
    lr: float = 0.05,
    device: str | torch.device = "cpu",
) -> HeadCalibration:
    """二分类头：加权 BCE 最小化 → `(T, b)`。

    `logits` 和 `targets` 是等长 1-D（多标签的逐人 BCE 先拉平再进来）；
    `weights` 给了就按点加权（`alive` 头用"活人 × 回合权重"）。
    """
    device = torch.device(device)
    z = _as_tensor(logits, device=device, dtype=torch.float32).reshape(-1)
    y = _as_tensor(targets, device=device, dtype=torch.float32).reshape(-1)
    if z.shape[0] == 0:
        return HeadCalibration("binary", 1.0, (0.0,))
    if z.shape != y.shape:
        raise ValueError(f"logits {tuple(z.shape)} 和 targets {tuple(y.shape)} 形状不一致")
    w = _weight_tensor(weights, z.numel(), device)
    if float(w.sum()) <= 0:
        return HeadCalibration("binary", 1.0, (0.0,))

    scale = _BinaryScale().to(device)

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(scale(z), y, reduction="none")
        total = (loss * w).sum() / w.sum().clamp_min(1e-12)
        total.backward()
        return total

    opt = torch.optim.LBFGS(
        list(scale.parameters()),
        lr=float(lr),
        max_iter=int(max_iter),
        history_size=20,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )
    try:
        opt.step(closure)
    except RuntimeError as exc:  # 数值上走不下去时退回恒等映射，别让整个脚本炸
        print(f"[calibration] 二分类拟合失败（{exc}），退回 T=1 / b=0")
        return HeadCalibration("binary", 1.0, (0.0,))
    T = float(scale.log_t.exp().item())
    b = float(scale.bias.item())
    if not (math.isfinite(T) and T > 0 and math.isfinite(b)):
        print(f"[calibration] 二分类拟合出非有限参数（T={T}, b={b}），退回 T=1 / b=0")
        return HeadCalibration("binary", 1.0, (0.0,))
    return HeadCalibration("binary", T, (b,))


def fit_multiclass(
    logits: Any,
    labels: Any,
    weights: Any = None,
    *,
    max_iter: int = 100,
    lr: float = 0.05,
    device: str | torch.device = "cpu",
) -> HeadCalibration:
    """多分类头：加权 CE 最小化 → `(T, b)`（`b` 的最后一维恒 0，见 `_MulticlassScale`）。

    `logits` 是 `(N, C)`，`labels` 是 `(N,)` 的类别下标；被 mask 掉的列请先填
    `MASKED_LOGIT`（脚本里就是这么缓存的）—— 填 `-inf` 会让 T 的梯度变成 nan。
    """
    device = torch.device(device)
    z = _as_tensor(logits, device=device, dtype=torch.float32)
    if z.ndim != 2:
        raise ValueError(f"多分类 logits 应该是 (N, C)，收到 {tuple(z.shape)}")
    y = _as_tensor(labels, device=device, dtype=torch.long).reshape(-1)
    n, n_classes = int(z.shape[0]), int(z.shape[1])
    if n == 0:
        return HeadCalibration("multiclass", 1.0, (0.0,) * n_classes)
    if y.shape[0] != n:
        raise ValueError(f"labels 有 {y.shape[0]} 个，logits 有 {n} 行")
    w = _weight_tensor(weights, n, device)
    if float(w.sum()) <= 0:
        return HeadCalibration("multiclass", 1.0, (0.0,) * n_classes)

    scale = _MulticlassScale(n_classes).to(device)

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(scale(z), y, reduction="none")
        total = (loss * w).sum() / w.sum().clamp_min(1e-12)
        total.backward()
        return total

    opt = torch.optim.LBFGS(
        list(scale.parameters()),
        lr=float(lr),
        max_iter=int(max_iter),
        history_size=20,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )
    identity = HeadCalibration("multiclass", 1.0, (0.0,) * n_classes)
    try:
        opt.step(closure)
    except RuntimeError as exc:
        print(f"[calibration] 多分类拟合失败（{exc}），退回 T=1 / b=0")
        return identity
    T = float(scale.log_t.exp().item())
    bias = torch.cat([scale.bias.detach(), scale.bias.new_zeros(1)]).tolist()
    if not (math.isfinite(T) and T > 0 and all(math.isfinite(b) for b in bias)):
        print(f"[calibration] 多分类拟合出非有限参数（T={T}），退回 T=1 / b=0")
        return identity
    return HeadCalibration("multiclass", T, tuple(float(b) for b in bias))


# ═══════════════════════════════════════════════════════════════════════════
# 套用：logits → 校准后的 logits / 概率
# ═══════════════════════════════════════════════════════════════════════════


def binary_logits(calibration: Calibration, head: str, logits: torch.Tensor) -> torch.Tensor:
    """二分类头：`z / T + b`（返回 logits，概率再 sigmoid）。"""
    hc = calibration.head(head)
    return logits.to(torch.float32) / hc.temperature + hc.bias[0]


def binary_probs(calibration: Calibration, head: str, logits: torch.Tensor) -> torch.Tensor:
    return binary_logits(calibration, head, logits).sigmoid()


def multiclass_logits(
    calibration: Calibration,
    head: str,
    logits: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """多分类头：`z / T + b`。`valid`（bool）给了就先把非法类填 `MASKED_LOGIT`。

    先填再除：`finfo.min / T` 在 T < 1 时会溢出成 `-inf`，而 `-inf` 对 T 的梯度
    是 nan。`MASKED_LOGIT` 是有限数，softmax 里照样精确下溢成 0。
    """
    hc = calibration.head(head)
    z = logits.to(torch.float32)
    if valid is not None:
        z = z.masked_fill(~valid.to(torch.bool), MASKED_LOGIT)
    bias = torch.tensor(hc.bias, dtype=z.dtype, device=z.device)
    return z / hc.temperature + bias


def multiclass_probs(
    calibration: Calibration,
    head: str,
    logits: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    return multiclass_logits(calibration, head, logits, valid=valid).softmax(-1)


# ═══════════════════════════════════════════════════════════════════════════
# 指标：acc / loss / ECE（校准前后的对比就用这三个）
# ═══════════════════════════════════════════════════════════════════════════


def _wmean(values: torch.Tensor, weights: torch.Tensor) -> float:
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    return float((values * weights).sum() / total)


def ece_binary(
    probs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor | None = None,
    *, bins: int = 15,
) -> float:
    """二分类 ECE：按**报出来的正类概率**等宽分桶，比较 `mean(p)` 与 `mean(y)`。

    选这个口径（而不是"按 max(p) 分桶"）是因为它量的正是"p 这个数能不能当频率
    用"：`p = 0.3` 的那一桶里应该恰好 30% 正样本。权重（回合权重 / 活人掩码）
    逐点带进来，和 acc / loss 同一个分母。
    """
    return _ece(probs, targets.to(probs.dtype), weights, bins=bins)


def ece_multiclass(
    probs: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None,
    *, bins: int = 15,
) -> float:
    """多分类 ECE（标准做法）：按 `max(p)` 分桶，比较置信度与正确率。"""
    conf, pred = probs.max(-1)
    return _ece(conf, (pred == labels).to(conf.dtype), weights, bins=bins)


def _ece(
    confidence: torch.Tensor, correct: torch.Tensor, weights: torch.Tensor | None,
    *, bins: int,
) -> float:
    """`Σ_b (n_b / N) · |mean_conf_b − mean_acc_b|`（n_b 是**权重**和）。"""
    bins = max(1, int(bins))
    conf = confidence.detach().to(torch.float32).reshape(-1).clamp(0.0, 1.0)
    hit = correct.detach().to(torch.float32).reshape(-1)
    w = _weight_tensor(weights, conf.numel(), conf.device).detach()
    # `bincount` 在 CUDA 上虽然也有实现，但这里一个 head 只算一次、数据量是 N，
    # 搬回 CPU 反而更稳（也避免了不同 torch 版本的算子差异）。
    idx = (conf.cpu() * bins).long().clamp_(0, bins - 1)
    w = w.cpu()
    conf, hit = conf.cpu(), hit.cpu()
    denom = torch.bincount(idx, weights=w, minlength=bins)
    sum_conf = torch.bincount(idx, weights=w * conf, minlength=bins)
    sum_hit = torch.bincount(idx, weights=w * hit, minlength=bins)
    gap = (sum_conf - sum_hit).abs() / denom.clamp_min(1e-12)
    return float((gap * denom).sum() / denom.sum().clamp_min(1e-12))


def binary_metrics(
    logits: Any, targets: Any, weights: Any = None, *, bins: int = 15
) -> dict[str, float]:
    """二分类头的 `acc` / `loss`（加权 BCE）/ `ece` + 有效点数。"""
    z = _as_tensor(logits, device=torch.device("cpu"), dtype=torch.float32).reshape(-1)
    y = _as_tensor(targets, device=torch.device("cpu"), dtype=torch.float32).reshape(-1)
    if z.shape[0] == 0:
        return {"n": 0, "acc": 0.0, "loss": 0.0, "ece": 0.0}
    w = _weight_tensor(weights, z.numel(), torch.device("cpu"))
    loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    probs = z.sigmoid()
    correct = ((probs > 0.5) == (y > 0.5)).to(torch.float32)
    return {
        "n": int((w > 0).sum()),
        "acc": _wmean(correct, w),
        "loss": _wmean(loss, w),
        "ece": ece_binary(probs, y, w, bins=bins),
    }


def multiclass_metrics(
    logits: Any, labels: Any, weights: Any = None, *, bins: int = 15
) -> dict[str, float]:
    """多分类头的 `acc` / `loss`（加权 CE）/ `ece` + 有效行数。"""
    z = _as_tensor(logits, device="cpu", dtype=torch.float32)
    if z.ndim != 2:
        raise ValueError(f"多分类 logits 应该是 (N, C)，收到 {tuple(z.shape)}")
    y = _as_tensor(labels, device="cpu", dtype=torch.long).reshape(-1)
    if z.shape[0] == 0:
        return {"n": 0, "acc": 0.0, "loss": 0.0, "ece": 0.0}
    w = _weight_tensor(weights, z.shape[0], torch.device("cpu"))
    loss = F.cross_entropy(z, y, reduction="none")
    probs = z.softmax(-1)
    correct = (probs.argmax(-1) == y).to(torch.float32)
    return {
        "n": int((w > 0).sum()),
        "acc": _wmean(correct, w),
        "loss": _wmean(loss, w),
        "ece": ece_multiclass(probs, y, w, bins=bins),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 推理：模型 + 校准参数（所有概率都从这里出）
# ═══════════════════════════════════════════════════════════════════════════


def aim_forward(
    model: nn.Module, calibration: Calibration, batch: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """aim 一次前向 → `{"probs": (B,T), "pred_mask": (B,T) bool}`。

    只返回**校准后**的概率；`probs` 不是 `model(batch)["probs"]`（那是未校准的）。
    """
    raw = model(dict(batch))
    z = binary_logits(calibration, "aim", raw["logits"])
    return {"probs": z.sigmoid(), "pred_mask": raw["pred_mask"]}


def spatial_forward(
    model: nn.Module, calibration: Calibration, batch: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """spatial 一次前向 → 5 个 head 的**校准后**概率。

    死人那几列在这里就被清成 0（`next_*` 再在 11 类上重新归一化）：模型的
    forward 只是把它们压成很负的 logit，不负责"概率"这一步；网页上不能出现
    "某个已经死掉的人有 3% 概率成为下一个死的人"。
    """
    raw = model(dict(batch))
    alive = batch["ctx_player_mask"].bool()
    b = int(alive.shape[0])
    one = alive.new_ones(b, 1)

    win = binary_probs(calibration, "win", raw["logit_win"]).reshape(-1)
    alive_p = binary_probs(calibration, "alive", raw["logit_alive"]).masked_fill(~alive, 0.0)
    can_p = binary_probs(calibration, "can_kill", raw["logit_can_kill"]).masked_fill(
        ~alive, 0.0
    )

    # `next_*` 的第 11 类（NO_EVENT）恒合法，10 个玩家看 `ctx_player_mask`。
    valid = torch.cat([alive, one], dim=1)
    out = {"win": win, "alive": alive_p, "can_kill": can_p}
    for head, key in (
        ("next_death", "logit_next_death"),
        ("next_kill", "logit_next_kill"),
    ):
        probs = multiclass_probs(calibration, head, raw[key], valid=valid) * valid
        out[head] = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
    return out


class _Inference:
    """`模型 + 校准参数` 的壳：所有推理入口拿到的是它，不是裸 `nn.Module`。"""

    task: str = ""

    def __init__(
        self,
        model: nn.Module,
        calibration: Calibration,
        device: str | torch.device = "cpu",
        *,
        weights: str | Path | None = None,
        config: str | Path | None = None,
    ) -> None:
        if calibration.task != self.task:
            raise ValueError(
                f"校准参数是给 {calibration.task!r} 的，这里要的是 {self.task!r}"
            )
        self.model = model
        self.calibration = calibration
        self.device = torch.device(device)
        self.weights = Path(weights) if weights is not None else None
        self.config = Path(config) if config is not None else None
        #: 存档里的元信息（`Bundle.info()` 直接透出去）。
        self.epoch: Any = None
        self.step: Any = None
        self.best: Any = {}
        #: 权重旁边那份 `config.yaml` 的完整 dict（可视化页面要展示）。`load_inference`
        #: 会填；手工 new 出来的实例是空的。
        self.raw_config: Mapping[str, Any] = {}
        self.n_params = int(sum(p.numel() for p in model.parameters()))

    def to(self, device: str | torch.device) -> "_Inference":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def eval(self) -> "_Inference":
        self.model.eval()
        return self

    def probs(self, batch: Mapping[str, torch.Tensor]) -> Any:
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(task={self.task!r}, device={str(self.device)!r}, "
            f"params={self.n_params / 1e6:.2f}M)"
        )


class AimInference(_Inference):
    """aim：`probs(batch) → (B,T)` 的 P(A 击杀 B)。"""

    task = "aim"

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return aim_forward(self.model, self.calibration, batch)

    def probs(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.forward(batch)["probs"]


class SpatialInference(_Inference):
    """spatial：`probs(batch) → {"win","alive","can_kill","next_death","next_kill"}`。"""

    task = "spatial_prediction"

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return spatial_forward(self.model, self.calibration, batch)

    def probs(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.forward(batch)


_INFERENCE_CLASSES = {"aim": AimInference, "spatial_prediction": SpatialInference}


def build_model(task: str, raw_config: Mapping[str, Any]) -> nn.Module:
    """`config.yaml`（整个 dict）→ 模型。只认 dataclass 认识的字段。

    旧 run 的 config 里还留着已经删掉的超参（`view_grid` / `spatial_layers` …），
    直接 `**` 展开会 TypeError。
    """
    from dataclasses import fields as dataclass_fields

    model_cfg = dict(raw_config.get("model") or {})
    if task == "aim":
        from training.aim.model import AimConfig, AimModel

        known = {f.name for f in dataclass_fields(AimConfig)}
        return AimModel(AimConfig(**{k: v for k, v in model_cfg.items() if k in known}))
    if task == "spatial_prediction":
        from training.spatial_prediction.model import SpatialConfig, SpatialModel

        known = {f.name for f in dataclass_fields(SpatialConfig)}
        return SpatialModel(
            SpatialConfig(**{k: v for k, v in model_cfg.items() if k in known})
        )
    raise ValueError(f"没登记的 task {task!r}")


def default_config_path(weights: str | Path) -> Path:
    """权重旁边那份 yaml：扁平布局 `<run>.yaml` 优先，老布局 `<run>/config.yaml` 兜底。"""
    weights = Path(weights)
    flat = weights.with_suffix(".yaml")
    if flat.is_file():
        return flat
    legacy = weights.parent / "config.yaml"
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(
        f"{weights} 旁边既没有 {flat.name} 也没有 {legacy.name}，读不出模型结构"
    )


def load_inference(
    task: str,
    weights: str | Path,
    config: str | Path | None = None,
    *,
    device: str | torch.device | None = None,
) -> _Inference:
    """`(task, <run>.pt)` → 带校准参数的推理对象（**旧权重会抛 `NotCalibratedError`**）。

    这是 `app/ai/models.py`、可视化预测器和校准脚本共用的那一条路径：读 yaml →
    建模型 → 装 state_dict → 取 T/bias（没有就报错）→ 上设备。任何一步读不懂都
    直接抛，不静默退回未校准概率。
    """
    import yaml

    task_spec(task)  # 未知任务在这里就报，别等到建模型
    weights = Path(weights)
    config = Path(config) if config is not None else default_config_path(weights)
    raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config} 不是 yaml dict")

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    calibration = read_calibration(checkpoint, task)

    model = build_model(task, raw)
    state = checkpoint["model"]
    try:
        model.load_state_dict(state)
    except (RuntimeError, KeyError, TypeError) as exc:
        raise ValueError(
            f"{weights.name} 和 {config.name} 对不上：{str(exc).splitlines()[0]}"
        ) from exc

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    inference = _INFERENCE_CLASSES[task](
        model, calibration, device, weights=weights, config=config
    )
    inference.epoch = checkpoint.get("epoch")
    inference.step = checkpoint.get("step")
    inference.best = checkpoint.get("best") or {}
    inference.raw_config = raw
    return inference


# ═══════════════════════════════════════════════════════════════════════════
# 导出：.pt（含 calibration）+ .yaml + 测试报告
# ═══════════════════════════════════════════════════════════════════════════


def json_safe(value: Any) -> Any:
    """报告里的东西 → JSON 能吃的（numpy 标量 / `inf` / `nan` 都要处理）。"""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return json_safe(item())
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def round_floats(value: Any, digits: int = 6) -> Any:
    """报告里的浮点统一截到 `digits` 位（JSON 里不要出现一长串二进制小数）。"""
    if isinstance(value, Mapping):
        return {k: round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(v, digits) for v in value]
    if isinstance(value, float):
        return round(value, digits)
    return value


def export_calibrated(
    checkpoint: Mapping[str, Any],
    calibration: Calibration,
    *,
    config: str | Path,
    out_dir: str | Path,
    name: str,
    report: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """把校准后的存档导成 `<out>/<name>/` 下的三件套，返回路径 dict。

    产物（`<out>/<name>/`）：

        <name>.pt          `scripts/export_weights.py` 导出的"只带权重"文件，
                           **里面一定有 `calibration` 块**（T / bias）
        <name>.yaml        `model:` 段（和训练时一模一样）
        calibration.json   测试报告（校准前 / 后、T / bias）

    为什么要绕一下 `export_weights.py` 而不是直接 `torch.save`：那个脚本是"只留
    哪些键"的**唯一**实现（丢掉 AdamW 动量，665 MB 而不是 2 GB）。这里把一份
    完整存档放到暂存目录里交给它，再把导出的扁平文件搬进最终目录 —— 两条导出
    路径不会各删一套、各留一套。
    """
    from scripts.export_weights import export as export_weights

    out_dir = Path(out_dir).expanduser().resolve()
    name = str(name)
    if name in ("last", "best"):
        # `export_weights.targets_of` 会把 `last.pt` / `best.pt` 当成训练目录里的
        # 权重名，产物落到上一级去 —— 那个名字在这里没有意义。
        raise ValueError("校准产物不能叫 last / best（和训练目录的约定冲突）")
    if not name:
        raise ValueError("校准产物需要一个名字（--name）")

    final = out_dir / name
    if final.exists() and not force:
        raise FileExistsError(f"{final} 已存在（要覆盖加 --force）")
    # 上一次中途失败留在 `<out>/` 下的扁平文件：export 会静默覆盖，先拦一下。
    stale = [out_dir / f"{name}.pt", out_dir / f"{name}.yaml"]
    if not force and any(p.exists() for p in stale):
        raise FileExistsError(
            f"{out_dir} 下已经有 {name}.pt / {name}.yaml（要覆盖加 --force）"
        )
    final.mkdir(parents=True, exist_ok=True)

    # 暂存：`<out>/<name>/last.pt` + `config.yaml` → export 产出 `<out>/<name>.pt`
    # 和 `<out>/<name>.yaml`，再搬进 `<out>/<name>/` 里（扁平布局，`pinned_run` 认）。
    torch.save(attach_calibration(checkpoint, calibration), final / "last.pt")
    shutil.copyfile(Path(config), final / "config.yaml")
    code = export_weights(final / "last.pt", force=True)
    if code != 0:
        raise RuntimeError(f"export_weights 导出失败（exit {code}）：{final / 'last.pt'}")

    out_pt = out_dir / f"{name}.pt"
    out_yaml = out_dir / f"{name}.yaml"
    shutil.move(str(out_pt), str(final / out_pt.name))
    shutil.move(str(out_yaml), str(final / out_yaml.name))
    (final / "last.pt").unlink(missing_ok=True)
    (final / "config.yaml").unlink(missing_ok=True)

    paths = {"weights": final / out_pt.name, "config": final / out_yaml.name}
    if report is not None:
        report_path = final / "calibration.json"
        report_path.write_text(
            json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        paths["report"] = report_path
    return paths


def report_header(task: str, *, weights: str | Path, config: str | Path,
                  checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """报告的开头（任务 / 时间 / 来源）—— 两个脚本共用，字段名不会各写一套。"""
    return {
        "task": task,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": {
            "weights": str(Path(weights)),
            "config": str(Path(config)),
            "epoch": checkpoint.get("epoch"),
            "step": checkpoint.get("step"),
        },
    }
