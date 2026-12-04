"""模型：`concat(Fourier(x, y), map_embedding, team_embedding) → MLP → 1 个 logit`。

    x, y  [0,1]² ──FourierFeatures(2, 8)──► 34 维 ─┐
                                                   │
    map_id ──────────  Embedding(8, 32) ──► 32 维 ──┼─ concat ─► Linear×L (GELU) ─► 1
                                                   │
    team   (0=CT/1=T)  Embedding(2, 16) ──► 16 维 ──┘

第 1 步复用 `training/aim/model.py::FourierFeatures`（`training/spatial_prediction`
也是直接 import 它，不是抄一份）：`[0,1]` 的两个标量直接进 `Linear` 的话，模型分不清
"0.001 的位移"和"0.1 的位移"这两种尺度。Fourier 把每个通道摊成 `n_freq` 个频率的
`sin/cos`（频率在 `[f_min, f_max]` 上几何等距，`f` = 整个 `[0,1]` 区间的周期数），
不同分辨率的成分各占一个可学习方向。

`f_max = 128` 这一档值得说一下：`[0,1]` 覆盖 ±5000 HU，所以 `f = 128` 的周期是
`10000 / 128 ≈ 78 HU ≈ 2 m`。也就是说模型**最细只能分辨 2 米**。这不是抠参数，是
刻意的：再高就对单个 demo 的走位噪声过拟合了，而这个任务要的是"哪片区域容易拿到击杀"
这种尺度的先验。想让热力图更"锐"就调 `f_max`。

为什么有 `map`：
* 6 张图共用一个主干，靠 `map_embedding` 把"这是哪张图"喂进去。这和
  `training/spatial_prediction` 里 `map_emb(map_id)` 是同一个做法；
* **训练时排除 de_nuke / de_overpass**（见 `config.yaml` 的 `data.exclude`），它们的
  embedding 行拿不到梯度、停在初始化上 —— 这是有意的：模型对那两张图没有任何信息，
  给一个"乱猜"的 logit 比给一个"借来的"更诚实。所以这两张图也不交付。

为什么有 `team`：
* 同一个物理位置，**CT 站和 T 站是两件事** —— 攻方的架点、守方的回防，谁往哪边走、
  谁会先开枪都不一样。而 `can_kill` 这个标签本身是**不分队伍**的（谁最后拿到击杀都算），
  所以不多给一个输入，模型只能学"这两个队混在一起的平均站位"，两张图会糊成一张；
* 和 `map` 一样做成 embedding 而不是 one-hot：一行 16 维可学习向量，比 1 维 0/1 更能让
  主干给两支队伍分别留方向；
* 交付时**一个队伍一张概率图**（同一份权重，只换 `team` 的输入），"能走"仍然只有一张
  （两队合并）。

输出是 **logit**，训练用 `BCEWithLogitsLoss`（数值上比 `sigmoid + BCELoss` 稳）。
`head.bias` 初始化成 `logit(先验正例率)`：第 0 步的输出 = 全局常量基线，loss 从
`H(p)` 开始往下走，而不是从一个随机的 0.5 开始。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from training.aim.model import FourierFeatures, N_MAPS

#: 队伍词表大小（`data.TEAM_NAMES`：0 = CT / 1 = T）。这里写常量而不是 import
#: `data`，是为了让模型模块不依赖 numpy / 常量表 —— 它只需要这个数。
N_TEAMS = 2


class KillPositionMLP(nn.Module):
    """`(x, y, map_id, team) → logit`。整模型 9 万参数上下（`hidden=192`、3 层）。"""

    def __init__(
        self,
        *,
        n_maps: int = N_MAPS,
        n_teams: int = N_TEAMS,
        n_freq: int = 8,
        f_min: float = 1.0,
        f_max: float = 128.0,
        d_map: int = 32,
        d_team: int = 16,
        hidden: int = 192,
        layers: int = 3,
        dropout: float = 0.1,
        prior: float = 0.5,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"layers 至少 1，收到 {layers}")
        self.fourier = FourierFeatures(2, n_freq, f_min, f_max)
        self.map_emb = nn.Embedding(n_maps, d_map)
        self.team_emb = nn.Embedding(n_teams, d_team)
        self._cfg = {
            "n_maps": int(n_maps), "n_teams": int(n_teams), "n_freq": int(n_freq),
            "f_min": float(f_min), "f_max": float(f_max), "d_map": int(d_map),
            "d_team": int(d_team), "hidden": int(hidden), "layers": int(layers),
            "dropout": float(dropout),
        }
        dims = [self.fourier.out_dim + d_map + d_team] + [hidden] * int(layers)
        blocks: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        blocks.append(nn.LayerNorm(hidden))          # 层数多时给 head 一个稳的输入
        self.trunk = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 1)

        #: 0.02 和 `training/spatial_prediction` 的 `item_emb` 同量级：主干第一层的输出
        #: 量级是 `1/sqrt(in)`，embedding 用默认的 N(0,1) 会在第一步就盖过位置信号。
        nn.init.normal_(self.map_emb.weight, std=0.02)
        nn.init.normal_(self.team_emb.weight, std=0.02)
        prior = min(max(float(prior), 1e-4), 1 - 1e-4)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(prior / (1.0 - prior)))

    def forward(self, xy: torch.Tensor, map_id: torch.Tensor,
                team: torch.Tensor) -> torch.Tensor:
        """`xy (B, 2)` ∈ [0,1]²、`map_id (B,)`、`team (B,)`（0/1）int → `logits (B,)`。"""
        z = torch.cat(
            [self.fourier(xy), self.map_emb(map_id), self.team_emb(team)], dim=-1
        )
        return self.head(self.trunk(z)).squeeze(-1)

    # ── 存 / 取 ───────────────────────────────────────────────────────────

    def config(self) -> dict:
        """重建这个模型需要的全部超参（`training` 存盘、`export` 重建都靠它）。"""
        return dict(self._cfg)


@torch.no_grad()
def predict_logits(model: nn.Module, xy: torch.Tensor, map_id: torch.Tensor,
                   team: torch.Tensor, *, batch: int = 1 << 18) -> torch.Tensor:
    """分块前向（66 万行的 256² 栅格 × 6 张图 × 2 个队伍也不会把显存打爆）。"""
    model.eval()
    out: list[torch.Tensor] = []
    for a in range(0, xy.shape[0], batch):
        out.append(model(xy[a:a + batch], map_id[a:a + batch], team[a:a + batch]))
    return torch.cat(out) if out else xy.new_zeros(0)
