"""模型：`concat(Fourier(x, y), map_embedding) → MLP → 1 个 logit`。

    x, y  [0,1]² ──FourierFeatures(2, 8)──► 34 维 ─┐
                                                   ├─ concat ─► Linear×3 (GELU) ─► 1 个 logit
    map_id ──────────  Embedding(8, 32) ──► 32 维 ──┘

第 1 步复用 `training/aim/model.py::FourierFeatures`（`training/spatial_prediction` 也是
直接 import 它）：`[0,1]` 的两个标量直接进 `Linear`，模型分不清"0.001 的位移"和"0.1 的
位移"这两种尺度。Fourier 把每个通道摊成 `n_freq` 个频率的 `sin/cos`（频率在
`[f_min, f_max]` 上几何等距，`f` = 整个 `[0,1]` 区间的周期数），不同分辨率各占一个
可学习方向。

`f_max = 64` 对应 `10000 / 64 ≈ 156 HU ≈ 4 m` 的周期：模型**最细只分辨 4 米**。这条是试
出来的，不是拍的 —— 子集上 `f_max ∈ {128, 64, 32}` 的 eval 准确率是
`0.5627 / 0.5702 / 0.5668`：2 m 那一档的频段只够拟合单个 demo 的走位噪声，而位置优势本身
的尺度在"走廊 / 包点 / 拐角"这个量级。数据量再大可以调回 128。

## 输出是什么

一个**无单位**的 logit `z(x, y, map)`，只在**同一个地图内**有意义，读法是

    sigmoid( z(杀人者位置) − z(受害者位置) ) = P(这一枪是前者打死的)

也就是 Bradley–Terry / Elo 那一套：位置之间两两比较，`z` 只定相对高低。
所以交付的图上画的是 **`z − 该图的中位数`**（见 `export.py`），而不是 `z` 本身。

`head` **没有 bias**：每条样本的损失只看见 `z_k − z_v`，加在任何一行上的常数在差值里
会被整项消掉 —— 那个 bias 拿到的梯度恒为 0，会永远停在初值。既然它不可辨识，就别留一个
看起来像"基准胜率"的死参数，更别把输出当成校准过的概率去读。

## 为什么没有队伍输入

**一张图只有一片场**：CT 站的地方、T 站的地方，共用同一个 `z`，网络参数也完全共用。理由是
这两件事本来就差不多 —— 掩体、窄口、高台、交火距离，哪一样都不因为队伍而变；而"CT 整体比
T 强"这件事**不需要给每队各长一片场**：

* 每一条样本里两个人必然不同队（`data.load_pair` 核对过）。损失只看见
  `z(CT 位置) − z(T 位置)`，所以只要"CT 占优的位置在 `z` 上更高"，损失就下降 ——
  这个对比**直接压在同一个场里**，不需要两片场相减。
* 加一个 team embedding 确实能让主干学到"两片不同的场"，但它买到的那点容量（16 维、32 个
  参数）在 1024² 的图上只够表达一个很粗的修正，代价是把每个位置的样本劈成两半 —— 同一片
  区域，CT 的击杀和 T 的击杀各自只支撑一半数据。实测同一批缓存上 **0.5743 → 0.5702**，而
  这个量级的差连 seed 抖动都盖不住（只换 seed 0/1/2 是 0.5702 / 0.5622 / 0.5630）：两片场
  没有可测的收益。

代价是**"CT 相对 T 强多少"不再是一个可以并排看的东西**：交付只有一片场，这个差是一个
统计量（`export.py` 用 eval 集里两队击杀者站位上的 `z` 均值之差来报），不是两张图。一片场
只能给出一个全局排序，而数据里 CT 的击杀点整体更高（占 51%~55%），所以 `by_killer_team`
会呈现 CT 0.670 / T 0.455 这种不对称 —— 那不是 T 学坏了，是"一个场"的固有取舍。

## 为什么有 `map`

6 张图共用一个主干，靠 `map_embedding` 把"这是哪张图"喂进去（词表大小仍是 8：map_id
来自 `constants.MAP_TO_IDX`；`data.exclude` 掉的 de_nuke / de_overpass 那两行拿不到梯度、
停在初始化上，所以那两张图也不交付）。一张图内部所有位置共享同一个常数偏移，所以它只在
**交互**上起作用（同一片掩体在不同图上不一样）。
"""

from __future__ import annotations

import torch
from torch import nn

from training.aim.model import FourierFeatures, N_MAPS


class AimAdvantageMLP(nn.Module):
    """`(x, y, map_id) → logit`。整模型 8.8 万参数上下（`hidden=192`、3 层）。"""

    def __init__(
        self,
        *,
        n_maps: int = N_MAPS,
        n_freq: int = 8,
        f_min: float = 1.0,
        f_max: float = 128.0,
        d_map: int = 32,
        hidden: int = 192,
        layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"layers 至少 1，收到 {layers}")
        self.fourier = FourierFeatures(2, n_freq, f_min, f_max)
        self.map_emb = nn.Embedding(n_maps, d_map)
        self._cfg = {
            "n_maps": int(n_maps), "n_freq": int(n_freq),
            "f_min": float(f_min), "f_max": float(f_max), "d_map": int(d_map),
            "hidden": int(hidden), "layers": int(layers), "dropout": float(dropout),
        }
        dims = [self.fourier.out_dim + d_map] + [hidden] * int(layers)
        blocks: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        blocks.append(nn.LayerNorm(hidden))          # 层数多时给 head 一个稳的输入
        self.trunk = nn.Sequential(*blocks)
        #: `bias=False`：见模块 docstring —— 差值里被消掉，它拿到的是零梯度。
        self.head = nn.Linear(hidden, 1, bias=False)

        #: 0.02 和 `training/spatial_prediction` 的 `item_emb` 同量级：主干第一层的输出
        #: 量级是 `1/sqrt(in)`，embedding 用默认的 N(0,1) 会在第一步就盖过位置信号。
        nn.init.normal_(self.map_emb.weight, std=0.02)
        #: head 用**小随机**而不是 0：head 全 0 时主干拿到的梯度也是 0（要乘 head 的
        #: 权重），第一步只有 head 在动。0.01 让初始差值 ~0.01、初始 loss ≈ ln2，
        #: 又不会把整条主干的第一层压掉。
        nn.init.normal_(self.head.weight, std=0.01)

    def forward(self, xy: torch.Tensor, map_id: torch.Tensor) -> torch.Tensor:
        """`xy (B, 2)` ∈ [0,1]²、`map_id (B,)` int → `logits (B,)`。"""
        z = torch.cat([self.fourier(xy), self.map_emb(map_id)], dim=-1)
        return self.head(self.trunk(z)).squeeze(-1)

    # ── 存 / 取 ───────────────────────────────────────────────────────────

    def config(self) -> dict:
        """重建这个模型需要的全部超参（`train` 存盘、`export` 重建都靠它）。"""
        return dict(self._cfg)


@torch.no_grad()
def predict_logits(model: nn.Module, xy: torch.Tensor, map_id: torch.Tensor, *,
                   batch: int = 1 << 18) -> torch.Tensor:
    """分块前向（`1024² × 6 张图` 一次前向也不会把显存打爆）。"""
    model.eval()
    out: list[torch.Tensor] = []
    for a in range(0, xy.shape[0], batch):
        out.append(model(xy[a:a + batch], map_id[a:a + batch]))
    return torch.cat(out) if out else xy.new_zeros(0)
