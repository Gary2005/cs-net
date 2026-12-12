"""HLTV 2.0 的两个公式，纯算术、不 import numpy。

为什么单独一个模块
------------------
评分（Rating）在两处要用：回放页的统计面板（``visualizer/stats.py``）和玩家页的
跨场合计（``app/stats_api.py``）。后者的缓存命中路径**特意不 import numpy**
（见 ``app/stats_api`` 开头的说明：命中只需要读一个 JSON，不该为此拉起 90 ms 的
科学计算栈），所以公式不能写在 ``stats.py`` 里让统计接口去 import 它 —— 那样
一次缓存命中也会把 numpy 拖进来。这里只有一个模块、两个函数，两边都 import 它。

口径（和 HLTV 2.0 的公开公式一致，但我们这边的输入不是 HLTV 的口径）
-----------------------------------------------------------------
    Impact = 2.13 × KPR + 0.42 × APR − 0.41
    Rating = 0.0073 × KAST + 0.3591 × KPR − 0.5329 × DPR
             + 0.2372 × Impact + 0.0032 × ADR + 0.1587

KAST 用百分数（72.4，不是 0.724），ADR 用点数（84.1）。**结果叫「近似」**：
本项目的 ADR 按剩余血量截断（HLTV 按武器名义伤害累加），会低 20% 左右，所以
同一个人的 Rating 会比 HLTV 上的略低。这一点在界面的解释文案里写明，不要拿它
去和 HLTV 页面逐位对。
"""

from __future__ import annotations

#: HLTV 2.0 Rating 的系数。改这里等于改口径，界面上的解释文案也要跟着改。
_RATING = (0.0073, 0.3591, 0.5329, 0.2372, 0.0032, 0.1587)
#: Impact 的系数。
_IMPACT = (2.13, 0.42, -0.41)


def impact(kpr: float, apr: float) -> float:
    """Impact：每回合击杀与助攻的加权。KPR / APR 是**每回合**的比率。"""
    a, b, c = _IMPACT
    return a * float(kpr) + b * float(apr) + c


def rating(kast_pct: float, kpr: float, dpr: float, impact_value: float,
           adr: float) -> float:
    """HLTV 2.0 Rating。``kast_pct`` 是 0~100 的百分数，``adr`` 是每回合伤害。

    极端数据下公式会算出负数（一个击杀都没有、每回合都死），而负分在界面上
    没有意义，还容易被当成"算错了"。这里夹到 0：真实比赛里几乎碰不到这条线
    （DPR 1.0 + KPR 0 + KAST 50% 才会到 −0.1），夹住只影响那种最差的一档。
    """
    k_kast, k_kpr, k_dpr, k_impact, k_adr, bias = _RATING
    value = (k_kast * float(kast_pct) + k_kpr * float(kpr) - k_dpr * float(dpr)
             + k_impact * float(impact_value) + k_adr * float(adr) + bias)
    return max(0.0, value)
