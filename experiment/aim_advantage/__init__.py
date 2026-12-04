"""aim_advantage：`(x, y, map) → 对枪优势 logit` 的小 MLP + `G²` 栅格可视化。

    python -m experiment.aim_advantage.run all -c experiment/aim_advantage/config.yaml

数据 = `scripts/training_data/tasks/aim.py`（一次击杀一个 npz），**整条 257 帧轨迹逐帧
用**（一行 = 一帧的一对位置；`data.frames=last` 退回只取击杀那一帧）。输出一片场（不分
队伍），入口和口径见 `experiment/aim_advantage/README.md`。
"""
