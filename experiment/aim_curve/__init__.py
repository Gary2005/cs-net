"""`aim_curve`：每条 CT↔T 击杀的「死前 2 秒」对枪胜率曲线（逐 tick）。

入口：``python -m experiment.aim_curve.run --library <库目录>``
输出：``experiment/aim_curve/out/aim_curve.db``（SQLite）+ summary / early CSV。
"""

from __future__ import annotations

__all__ = ["store", "run"]
