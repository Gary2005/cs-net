"""`aim_curve`：每条 CT↔T 击杀的「死前 2 秒」对枪胜率曲线（逐 tick）。

入口：``python -m experiment.aim_curve.run --library <库目录>``
输出：``experiment/aim_curve/out/aim_curve.db``（SQLite）+ summary / early CSV。

按选手聚合：``python -m experiment.aim_curve.players``
输出：``experiment/aim_curve/out/players/``（NPZ / CSV / 逐人图）。

角色映射：``python -m experiment.aim_curve.roles``
输出：``experiment/aim_curve/out/players/players_roles.csv``。

多库汇总（stage1+2+3）：``run.py`` 的 ``--library`` 可重复给（``stage1=路径``），
输出到 ``experiment/aim_curve/out_all/``；``stage_summary`` 写 stage / 队伍 / 选手
三张汇总和 ``validation.json``。
"""

from __future__ import annotations

__all__ = ["store", "run"]
