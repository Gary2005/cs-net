#!/usr/bin/env python3
"""`training/calibration.py`（概率校准 / 唯一推理入口）的单元测试。

**不用真权重、不用真数据**：合成的 logits 就够验"拟合出来的 T / bias 对不对"；
两个模型都用 `d_model=16` 的迷你版，一次前向几毫秒。真权重的端到端在
`training/*/calibrate.py` 里跑（那要几十 GB 的 npz）。

这里量的是那些"错了也不报错、只会悄悄给出错概率"的地方：

* `fit_binary` / `fit_multiclass`：从"已经按 T=2.5 缩放过"的合成数据里把 T 找回来；
  拟合后 ECE 必须**下降**（这是校准唯一的意义）。
* `fit_multiclass` 的 bias 最后一维必须是 0（softmax 的平移不变性，不钉住就不可辨识）。
* 存档校验：版本 / head 缺失 / T <= 0 都要抛；训练直出的旧存档抛 `NotCalibratedError`
  （信息里带该跑哪个脚本）。
* `export_calibrated`：产物里**必须有** `calibration`、**必须没有** `optimizer`，还要有
  同名 `.yaml` 和 `calibration.json`（这是网页真正读的三件套）。
* `load_inference`：扁平 `<run>.pt` + `<run>.yaml` 布局能读回来；概率正好等于
  `sigmoid(z / T + b)` / `softmax(z / T + b)`。
* `spatial_forward`：死人那几列概率是 0、`next_*` 每行和为 1；`T < 1` 时也不能因为
  `finfo.min` 出 nan（缓存里把死人列换成 `MASKED_LOGIT` 就是为这个）。

Run:  python app/tests/test_calibration.py
"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

_passed = 0
_failed: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  \u2713 {name}")
    else:
        _failed.append(name)
        print(f"  \u2717 {name}" + (f"\n      {detail}" if detail else ""))


def eq(name: str, got, want) -> None:
    check(name, got == want, f"got {got!r}, want {want!r}")


def close(name: str, got: float, want: float, tol: float) -> None:
    check(name, abs(float(got) - float(want)) <= tol,
          f"got {got!r}, want {want!r} ± {tol!r}")


def raises(name: str, exc_type: type[BaseException], fn) -> BaseException | None:
    try:
        fn()
    except exc_type as exc:
        check(name, True)
        return exc
    except BaseException as exc:  # noqa: BLE001
        check(name, False, f"抛的是 {type(exc).__name__}: {exc}")
        return None
    check(name, False, "没有抛异常")
    return None

def scratch() -> Path:
    base = _ROOT / ".build" / "test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    d = base / uuid.uuid4().hex[:12]
    d.mkdir()
    return d


# ═══════════════════════════════════════════════════════════════════════════
# 拟合
# ═══════════════════════════════════════════════════════════════════════════


def test_fit_binary() -> None:
    """把 `z / 2.5 + 0.3` 当真实概率采样，拟合要回到 T≈2.5 / b≈0.3。"""
    from training.calibration import (
        CALIBRATION_KEY,
        Calibration,
        HeadCalibration,
        binary_logits,
        binary_metrics,
        fit_binary,
    )

    g = torch.Generator().manual_seed(0)
    z = torch.randn(20000, generator=g) * 2.0
    p = torch.sigmoid(z / 2.5 + 0.3)
    y = (torch.rand(20000, generator=g) < p).to(torch.float32)

    head = fit_binary(z, y)
    eq("kind 是 binary", head.kind, "binary")
    eq("bias 是标量", len(head.bias), 1)
    close("T 收回 2.5", head.temperature, 2.5, 0.25)
    close("bias 收回 0.3", head.bias[0], 0.3, 0.08)

    cal = Calibration(task="aim", heads={"aim": head})
    eq("存档里 key 是 calibration", CALIBRATION_KEY, "calibration")
    before = binary_metrics(z, y)
    after = binary_metrics(binary_logits(cal, "aim", z), y)
    check("校准后 ECE 下降", after["ece"] < before["ece"] * 0.8,
          f"{before['ece']:.4f} → {after['ece']:.4f}")
    check("校准后 loss 下降", after["loss"] < before["loss"],
          f"{before['loss']:.4f} → {after['loss']:.4f}")
    eq("逐点数量原样带出来", after["n"], 20000)

    # 空输入 / 全零权重：退回恒等映射，而不是 nan
    empty = fit_binary(torch.zeros(0), torch.zeros(0))
    eq("空输入 T = 1", empty.temperature, 1.0)
    eq("空输入 bias = 0", empty.bias, (0.0,))
    zero_w = fit_binary(z, y, torch.zeros(20000))
    eq("全零权重 T = 1", zero_w.temperature, 1.0)

    # 已经是校准好的数据：T 应该贴着 1
    p1 = torch.sigmoid(z)
    y1 = (torch.rand(20000, generator=g) < p1).to(torch.float32)
    head1 = fit_binary(z, y1)
    close("本来就校准 → T ≈ 1", head1.temperature, 1.0, 0.1)


def test_fit_multiclass() -> None:
    """11 类：`z / 3 + bias` 采样，拟合回 T≈3；bias 最后一维恒 0。"""
    from training.calibration import (
        Calibration,
        HeadCalibration,
        fit_multiclass,
        multiclass_logits,
        multiclass_metrics,
    )

    g = torch.Generator().manual_seed(1)
    n, n_classes = 20000, 11
    z = torch.randn(n, n_classes, generator=g) * 1.5
    bias = torch.zeros(n_classes)
    bias[3] = 0.6
    probs = (z / 3.0 + bias).softmax(-1)
    y = torch.multinomial(probs, 1, generator=g).squeeze(1)

    head = fit_multiclass(z, y)
    eq("kind 是 multiclass", head.kind, "multiclass")
    eq("bias 是 11 维", len(head.bias), n_classes)
    eq("bias 最后一维（NO_EVENT）是 0", head.bias[-1], 0.0)
    close("T 收回 3.0", head.temperature, 3.0, 0.35)
    check("bias[3] 学到正数", head.bias[3] > 0.2, f"bias[3]={head.bias[3]:.3f}")

    binary = HeadCalibration("binary", 1.0, (0.0,))
    cal = Calibration(task="spatial_prediction", heads={
        "win": binary,
        "alive": binary,
        "can_kill": binary,
        "next_death": head,
        "next_kill": head,
    })
    before = multiclass_metrics(z, y)
    after = multiclass_metrics(multiclass_logits(cal, "next_death", z), y)
    check("校准后 ECE 下降", after["ece"] < before["ece"] * 0.6,
          f"{before['ece']:.4f} → {after['ece']:.4f}")
    check("校准后 loss 下降", after["loss"] < before["loss"],
          f"{before['loss']:.4f} → {after['loss']:.4f}")

    # 死人列是 `-1e4`（缓存里的写法）：T < 1 时也不能变成 nan
    z2 = z.clone()
    z2[:, 4] = -1.0e4
    tiny = Calibration(task="spatial_prediction", heads={
        **cal.heads,
        "next_death": HeadCalibration("multiclass", 0.5, (0.0,) * n_classes),
    })
    out = multiclass_logits(tiny, "next_death", z2)
    check("T < 1 + 掩码列：不出 nan", bool(torch.isfinite(out).all()),
          f"{out[0, 4]}")
    check("掩码列在 softmax 里精确是 0", float(out.softmax(-1)[:, 4].abs().max()) == 0.0)


# ═══════════════════════════════════════════════════════════════════════════
# 存档校验 / 导出
# ═══════════════════════════════════════════════════════════════════════════


def test_calibration_dict() -> None:
    from training.calibration import (
        Calibration,
        HeadCalibration,
        NotCalibratedError,
        attach_calibration,
        read_calibration,
    )

    head = HeadCalibration("binary", 2.0, (0.1,))
    sp = Calibration(task="spatial_prediction", heads={
        "win": head,
        "alive": head,
        "can_kill": head,
        "next_death": HeadCalibration("multiclass", 1.5, (0.0,) * 11),
        "next_kill": HeadCalibration("multiclass", 1.5, (0.0,) * 11),
    })
    back = Calibration.from_dict(sp.to_dict())
    eq("to_dict / from_dict 往返", back.to_dict(), sp.to_dict())

    raises("版本不对要抛", ValueError,
           lambda: Calibration.from_dict({**sp.to_dict(), "version": 99}))
    raises("T <= 0 要抛", ValueError, lambda: HeadCalibration("binary", 0.0, (0.0,)))
    raises("binary bias 多维要抛", ValueError,
           lambda: HeadCalibration("binary", 1.0, (0.0, 0.0)))
    raises("缺 head 要抛", ValueError,
           lambda: Calibration(task="aim", heads={}))
    raises("11 类 bias 维度不对要抛", ValueError,
           lambda: Calibration(task="spatial_prediction", heads={
               "win": head, "alive": head, "can_kill": head,
               "next_death": HeadCalibration("multiclass", 1.0, (0.0,)),
               "next_kill": HeadCalibration("multiclass", 1.0, (0.0,) * 11),
           }))

    legacy = {"model": {"w": torch.zeros(1)}}
    exc = raises("训练直出的旧存档要抛 NotCalibratedError", NotCalibratedError,
                 lambda: read_calibration(legacy, "aim"))
    check("… 信息里带该跑哪个脚本",
          exc is not None and "training.aim.calibrate" in str(exc), str(exc))
    raises("裸 state_dict 也要抛", NotCalibratedError,
           lambda: read_calibration({"w": torch.zeros(1)}, "aim"))
    raises("任务对不上要抛", NotCalibratedError,
           lambda: read_calibration(attach_calibration(legacy, sp), "aim"))

    attached = attach_calibration({**legacy, "epoch": 3}, sp)
    eq("attach 保留其他键", attached["epoch"], 3)
    eq("attach 写入 calibration", attached["calibration"], sp.to_dict())
    check("attach 不改入参", "calibration" not in legacy)


def test_export_calibrated() -> None:
    """产物三件套：带 calibration 的 .pt（没有 optimizer）、同名 .yaml、报告 json。"""
    from training.calibration import (
        Calibration,
        HeadCalibration,
        export_calibrated,
        read_calibration,
    )

    tmp = scratch()
    try:
        config = tmp / "run.yaml"
        config.write_text("model:\n  d_model: 16\n  n_heads: 2\n", encoding="utf-8")
        ckpt = {
            "model": {"weight": torch.zeros(4)},
            "optimizer": {"state": {"x": torch.zeros(1024)}},
            "epoch": 7,
            "step": 1234,
            "cfg": {"model": {"d_model": 16}},
        }
        cal = Calibration(task="aim", heads={
            "aim": HeadCalibration("binary", 2.5, (0.25,)),
        })
        paths = export_calibrated(
            ckpt, cal, config=config, out_dir=tmp / "out", name="20260101-000000-cal",
            report={"task": "aim", "metrics": {"test": {"before": {"ece": 0.1}}}},
        )
        eq("产物目录名", paths["weights"].parent.name, "20260101-000000-cal")
        eq("权重和 yaml 同名", paths["weights"].with_suffix(".yaml"), paths["config"])
        check("报告 json 也在同一目录", paths["report"].parent == paths["weights"].parent)
        check("暂存文件没留下", not (paths["weights"].parent / "last.pt").exists())

        saved = torch.load(paths["weights"], map_location="cpu", weights_only=False)
        check("权重里有 calibration", "calibration" in saved)
        eq("optimizer 被丢掉", "optimizer" in saved, False)
        eq("model / epoch / step / cfg 都留着",
           sorted(saved), ["calibration", "cfg", "epoch", "model", "step"])
        eq("T 原样写进去", read_calibration(saved, "aim").head("aim").temperature, 2.5)

        report = json.loads(paths["report"].read_text(encoding="utf-8"))
        eq("报告能读回来", report["task"], "aim")
        eq("yaml 是那份 config 的拷贝",
           paths["config"].read_text(encoding="utf-8"),
           config.read_text(encoding="utf-8"))

        raises("目录已存在要 --force", FileExistsError,
               lambda: export_calibrated(ckpt, cal, config=config,
                                         out_dir=tmp / "out", name="20260101-000000-cal"))
        raises("名字不能叫 last / best", ValueError,
               lambda: export_calibrated(ckpt, cal, config=config,
                                         out_dir=tmp / "out2", name="last"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════
# 推理入口（迷你模型）
# ═══════════════════════════════════════════════════════════════════════════

_AIM_CFG = (
    "model:\n"
    "  d_model: 16\n"
    "  n_heads: 2\n"
    "  rel_layers: 1\n"
    "  temporal_layers: 1\n"
    "  time_bins: 16\n"
    "  dropout: 0.0\n"
)

_SPATIAL_CFG = (
    "model:\n"
    "  d_model: 16\n"
    "  n_heads: 2\n"
    "  layers: 1\n"
    "  head_hidden: 8\n"
    "  dropout: 0.0\n"
)


def _aim_batch(frames: int = 8) -> dict[str, torch.Tensor]:
    """一条最小 aim 样本（A = 槽位 0、B = 槽位 1，另外 1 个活人）。"""
    from training.aim.dataset import collate_aim

    item = {
        "ctx_player": torch.rand(frames, 10, 20),
        "ctx_player_mask": torch.zeros(frames, 10, dtype=torch.int8),
        "ctx_player_weapon": torch.zeros(frames, 10, dtype=torch.int8),
        "obstruction": torch.zeros(frames, 10, 10, dtype=torch.int8),
        "ctx_projectile": torch.zeros(frames, 32, 4),
        "ctx_projectile_id": torch.full((frames, 32), -1, dtype=torch.int8),
        "global_feat": torch.zeros(frames, 5),
        "seconds": torch.arange(frames, dtype=torch.float32) / 64.0,
        "map_id": torch.tensor(0, dtype=torch.int8),
        "label": torch.tensor(True),
    }
    item["ctx_player_mask"][:, 0] = 1
    item["ctx_player_mask"][:, 1] = 2
    item["ctx_player_mask"][:, 2] = 3
    return collate_aim([item])


def _spatial_batch(rows: int = 4) -> dict[str, torch.Tensor]:
    """一层最小 spatial 样本：前 5 个玩家活着，标签随便。"""
    from training.spatial_prediction.dataset import collate_spatial

    samples = []
    for _ in range(rows):
        s = {
            "ctx_player": torch.rand(10, 20),
            "ctx_player_mask": torch.zeros(10, dtype=torch.bool),
            "ctx_player_team": torch.zeros(10, dtype=torch.int8),
            "ctx_player_weapon": torch.zeros(10, dtype=torch.int8),
            "ctx_player_inv": torch.zeros(10, 43, dtype=torch.uint8),
            "obstruction": torch.zeros(10, 10, dtype=torch.int8),
            "ctx_projectile": torch.zeros(32, 4),
            "ctx_projectile_id": torch.full((32,), -1, dtype=torch.int8),
            "global_feat": torch.zeros(5),
            "seconds": torch.tensor(0.0),
            "frame_index": torch.tensor(0, dtype=torch.int32),
            "ct_win": torch.tensor(False),
            "alive_end": torch.zeros(10, dtype=torch.bool),
            "can_kill": torch.zeros(10, dtype=torch.bool),
            "next_death": torch.tensor(10, dtype=torch.int8),
            "next_kill": torch.tensor(10, dtype=torch.int8),
            "map_id": torch.tensor(0, dtype=torch.int8),
            "round_id": torch.tensor(0, dtype=torch.int16),
        }
        s["ctx_player_mask"][:5] = True
        samples.append(s)
    return collate_spatial(samples)


def _save_tiny(task: str, raw_cfg: str, tmp: Path, calibration: dict | None) -> Path:
    """把迷你模型存成 `<tmp>/<run>.pt` + `<tmp>/<run>.yaml`，返回权重路径。"""
    from training.calibration import build_model

    import yaml

    raw = yaml.safe_load(raw_cfg)
    model = build_model(task, raw)
    ckpt = {"model": model.state_dict(), "epoch": 1, "step": 10, "cfg": raw}
    if calibration is not None:
        ckpt["calibration"] = calibration
    run = "20260101-000000"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / f"{run}.yaml").write_text(raw_cfg, encoding="utf-8")
    path = tmp / f"{run}.pt"
    torch.save(ckpt, path)
    return path


def test_load_inference() -> None:
    from training.calibration import (
        AIM_TASK,
        AimInference,
        Calibration,
        HeadCalibration,
        NotCalibratedError,
        SpatialInference,
        load_inference,
        aim_forward,
        spatial_forward,
    )

    tmp = scratch()
    try:
        uncalibrated = _save_tiny("aim", _AIM_CFG, tmp / "a", None)
        raises("没校准的 aim 权重：load_inference 抛 NotCalibratedError",
               NotCalibratedError,
               lambda: load_inference("aim", uncalibrated, device="cpu"))

        cal = Calibration(task="aim", heads={
            "aim": HeadCalibration("binary", 2.0, (0.5,)),
        })
        weights = _save_tiny("aim", _AIM_CFG, tmp / "b", cal.to_dict())
        inference = load_inference("aim", weights, device="cpu")
        check("拿到的是 AimInference", isinstance(inference, AimInference))
        eq("task", inference.task, "aim")
        eq("校准参数读回来", inference.calibration.head("aim").temperature, 2.0)
        eq("存档 meta 透出来", (inference.epoch, inference.step), (1, 10))
        check("raw_config 有 model 段", "model" in inference.raw_config)

        batch = _aim_batch(8)
        with torch.inference_mode():
            probs = inference.probs(batch)
            raw = inference.model(batch)["logits"]
            expected = torch.sigmoid(raw.float() / 2.0 + 0.5)
        eq("probs 形状 = (B,T)", tuple(probs.shape), (1, 8))
        check("probs 就是 sigmoid(z/T+b)",
              bool(torch.allclose(probs, expected, atol=1e-6)),
              f"max diff {(probs - expected).abs().max():.2e}")
        check("probs 落在 [0,1]", bool(((probs >= 0) & (probs <= 1)).all()))

        out = aim_forward(inference.model, inference.calibration, batch)
        eq("forward 带 pred_mask", tuple(out["pred_mask"].shape), (1, 8))
        check("pred_mask 全是真帧", bool(out["pred_mask"].all()))

        # spatial：5 个 head 的形状 / 死人列 / 归一化
        sp_cal = Calibration(task="spatial_prediction", heads={
            "win": HeadCalibration("binary", 1.5, (0.1,)),
            "alive": HeadCalibration("binary", 2.0, (0.0,)),
            "can_kill": HeadCalibration("binary", 0.5, (0.0,)),
            "next_death": HeadCalibration("multiclass", 1.5, (0.0,) * 11),
            "next_kill": HeadCalibration("multiclass", 1.5, (0.0,) * 11),
        })
        sp_weights = _save_tiny("spatial_prediction", _SPATIAL_CFG, tmp / "c",
                                sp_cal.to_dict())
        sp = load_inference("spatial_prediction", sp_weights, device="cpu")
        check("拿到的是 SpatialInference", isinstance(sp, SpatialInference))
        batch = _spatial_batch(4)
        with torch.inference_mode():
            out = spatial_forward(sp.model, sp.calibration, batch)
        eq("win 形状", tuple(out["win"].shape), (4,))
        eq("alive 形状", tuple(out["alive"].shape), (4, 10))
        eq("next_death 形状", tuple(out["next_death"].shape), (4, 11))
        alive = batch["ctx_player_mask"]
        check("死人的 alive 概率是 0",
              float(out["alive"][~alive].abs().max()) == 0.0)
        check("死人的 next_death 概率是 0",
              float(out["next_death"][:, :10][~alive].abs().max()) == 0.0)
        check("next_death 每行和为 1",
              bool(torch.allclose(out["next_death"].sum(-1), torch.ones(4), atol=1e-5)))
        check("所有 head 都有限", all(
            bool(torch.isfinite(v).all()) for v in out.values()))
        eq("head 数量", len(out), 5)
        eq("任务表头数", len(AIM_TASK.names()), 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_bundle_load() -> None:
    """`app/ai/models.py::Bundle.load` 也走同一条入口（旧权重 → ModelUnavailable）。"""
    from app.ai.models import Bundle, ModelUnavailable, RunRef
    from training.calibration import (
        AimInference,
        Calibration,
        HeadCalibration,
        SpatialInference,
    )

    aim_cal = Calibration(task="aim", heads={
        "aim": HeadCalibration("binary", 2.0, (0.5,)),
    })
    binary = HeadCalibration("binary", 1.0, (0.0,))
    sp_cal = Calibration(task="spatial_prediction", heads={
        "win": binary,
        "alive": binary,
        "can_kill": binary,
        "next_death": HeadCalibration("multiclass", 1.5, (0.0,) * 11),
        "next_kill": HeadCalibration("multiclass", 1.5, (0.0,) * 11),
    })

    tmp = scratch()
    try:
        aim_w = _save_tiny("aim", _AIM_CFG, tmp / "aim", aim_cal.to_dict())
        sp_w = _save_tiny("spatial_prediction", _SPATIAL_CFG, tmp / "sp", sp_cal.to_dict())

        def refs(aim_path: Path, sp_path: Path) -> tuple[RunRef, RunRef]:
            return (
                RunRef("aim", "aim-run", aim_path, aim_path.with_suffix(".yaml")),
                RunRef("spatial_prediction", "sp-run", sp_path,
                       sp_path.with_suffix(".yaml")),
            )

        aim_ref, sp_ref = refs(aim_w, sp_w)
        bundle = Bundle(aim_ref, sp_ref, device="cpu").load()
        check("bundle.aim 是 AimInference", isinstance(bundle.aim, AimInference))
        check("bundle.spatial 是 SpatialInference",
              isinstance(bundle.spatial, SpatialInference))
        eq("meta 的 key 是 aim / spatial（短名）", sorted(bundle.meta),
           ["aim", "spatial"])
        eq("meta 里带 calibration",
           bundle.meta["aim"]["calibration"]["heads"]["aim"]["T"], 2.0)
        eq("meta 里的 task 名不会被短名带偏",
           bundle.spatial.calibration.task, "spatial_prediction")
        info = bundle.info()
        eq("info 的 device", info["device"], "cpu")
        check("info 里有 label",
              "aim" in info["label"] and "spatial" in info["label"], info["label"])
        check("info 的 runs 带权重路径", "path" in info["runs"]["aim"])

        # 训练直出的旧权重：必须报错，不能静默用未校准的概率
        legacy = _save_tiny("aim", _AIM_CFG, tmp / "legacy", None)
        legacy_ref, _ = refs(legacy, sp_w)
        exc = raises("旧 aim 权重 → ModelUnavailable", ModelUnavailable,
                     lambda: Bundle(legacy_ref, sp_ref, device="cpu").load())
        check("… 错误里带校准脚本提示",
              exc is not None and "calibrate" in str(exc), str(exc))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    print("training/calibration 单元测试")
    for name, fn in [
        ("fit binary", test_fit_binary),
        ("fit multiclass", test_fit_multiclass),
        ("calibration dict", test_calibration_dict),
        ("export calibrated", test_export_calibrated),
        ("load inference", test_load_inference),
        ("bundle load", test_bundle_load),
    ]:
        print(f"\n[{name}]")
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            _failed.append(f"{name} raised {type(exc).__name__}")
            print(f"  \u2717 {name} raised {type(exc).__name__}: {exc}")
            import traceback

            traceback.print_exc()

    print(f"\n{_passed} passed, {len(_failed)} failed")
    for name in _failed:
        print(f"  FAILED: {name}")
    return 0 if not _failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
