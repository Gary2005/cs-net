# kill_position：`(x, y, map, team) → 可获得击杀的概率`

一个小实验：**只吃位置、地图和队伍**，用一个 MLP 学「站在这片区域的人，有多大比例后来
拿到了击杀」，然后把学到的函数铺满整张地图，输出 256×256 的栅格，叠在 CS2 的雷达底图上。

    x, y ∈ [0,1] ──Fourier(8 频)──┐
                                  │
    map_id ───── Embedding(8×32) ──┼─ concat ─► MLP(192×3) ─► 1 个 logit ─► sigmoid = P
                                  │
    team (0=CT/1=T) ─ Embedding(2×16) ┘

数据来自 **`scripts/training_data/tasks/spatial_prediction.py`** 造出来的 npz，训练只用
`train` split，可视化也用 `train`（任务要求）。**训练时排除 `de_nuke` / `de_overpass`**，
交付其余 6 张：`de_ancient` / `de_anubis` / `de_cache` / `de_dust2` / `de_inferno` / `de_mirage`。

**每张图三份数据**：`mask.npy`（能不能走，**两队合并一张**）+ `prob_ct.npy` / `prob_t.npy`
（CT / T 各一张概率图）。

---

## 一、交付物

6 张图已经全量跑完。**一个标签一个顶层目录**（`out/can_kill/`、`out/next_kill/` …），
因为缓存、产物、wandb run 都是按标签建的，写在一起会互相覆盖：

    out/<label>/<map>/...        交付物（下面这张表）
    out/<label>/manifest.json    全图汇总 + 统一色标 + 每图指标
    out/<label>/metrics.json     训练指标（holdout 在 valid+test 上）
    out/<label>/model.pt         87,809 参数的 MLP
    out/<label>/config.used.json 实际生效的配置
    out/compare/<map>.png        跨标签对比（`run compare` 生成，见 §三）

`data.out` 指到 `<label>/` 这一层；`run compare` 把 `out/` 当根，按 `data.LABELS` 的顺序
找子目录。（现在跑 `--set data.out=experiment/kill_position/out/next_kill` 就是这个约定。）

每张图一个目录 `out/<label>/<map>/`：

| 文件 | 内容 |
|---|---|
| `mask.npy` | **交付物 ①** `(256,256) bool`。训练数据有没有在这个格子里出现过（= 能走的下界）。**两队合并，只有一张** |
| `prob_ct.npy` | **交付物 ②** `(256,256) float32`。**CT** 站在这一格的可获得击杀概率；`mask == False` 处是 **NaN** |
| `prob_t.npy` | **交付物 ②** 同上，**T** 的 |
| `mask.png` | ①的图：能走的格子叠在雷达上（一张） |
| `prob_ct.png` / `prob_t.png` | ②的图：两张概率热力图叠在雷达上（带色标）。**灰色 = 这一队从没在这站过**（纯外推），见下 |
| `prob_ct_plain.png` / `prob_t_plain.png` | 裸热图（`origin="lower"`，+y 朝上） |
| `summary.png` | 2×3：雷达 / 能走的格子 / 实测 CT \| 模型 CT / 模型 T / 实测 T |
| `grid.npz` | `xc` `yc` `mask` `prob_ct` `prob_t` `counts_ct` `counts_t` `empirical_ct` `empirical_t` |
| `meta.json` | 坐标链、数组方向、数据来源、指标（含 `team_effect`）—— 给别的程序读 |

### 数组方向（最容易踩的一点）

    mask[j, i] / prob_ct[j, i] / prob_t[j, i]      i = x 格，j = y 格
    x01 ∈ [i/256, (i+1)/256)     y01 ∈ [j/256, (j+1)/256)
    格子中心 = ((i+0.5)/256, (j+0.5)/256)

`j = 0` 是 `y01 ≈ 0`（地图**下方**），所以它和"numpy 图像第 0 行在最上"是**反的**。
想和雷达同向就 `plt.imshow(arr, origin="lower", extent=(0,1,0,1))`。
`meta.json` 的 `array_convention` 段把这套写死了一份，程序读它比读这份 README 可靠。

### 从归一化坐标回到世界坐标 / 雷达像素

    world_x = (x01 * 2 - 1) * 5000 + MAP_CENTER[map].x
    world_y = (y01 * 2 - 1) * 5000 + MAP_CENTER[map].y
    radar_px = (world_x - pos_x) / scale          # 图像列
    radar_py = (pos_y  - world_y) / scale         # 图像行（+y 朝上，所以行是倒的）

`MAP_CENTER` 在 `scripts/training_data/constants.py`，`pos_x/pos_y/scale` 在
`visualizer/static/assets/radar/map.json`（**和网页 / `app/radar.py` 同一份**）。
两段都不在这里另抄一份常数，`data.MapFrame` 只是把它们串起来。

---

## 二、口径：这一格"有数据"和"概率"到底是什么意思

**一行 = 一个活着的玩家在一个采样帧上的位置。** 不是一帧：

* 标签 `can_kill` 本来就是逐玩家的 `(K,10)`；
* 死人行的位置列**不保证是 0**（见 `tasks/spatial_prediction.py` 的 `ctx_player`），
  混进来等于给地图原点灌负样本。

**标签 = `can_kill[k, p]`**：这一帧之后，p 还会不会拿到（至少一次）击杀。
所以 `prob_ct.npy` / `prob_t.npy` 里的数是

    P(这个人在这一帧之后至少拿到 1 个击杀 | 他此刻站在这一格 且 他的队伍是 CT/T)

"平均"体现在**对格子里的所有行取算术平均**：一个格子里有多少行就算多少行（每一行 =
一个玩家·帧），所以人待得久、回合数多的区域权重更大 —— 这正是"平均可获得击杀"的口径。

想换标签不用改代码，`config.yaml` 里 `data.label` 一处：

    can_kill     （默认）这一帧之后他还会不会拿到击杀
    next_kill    下一个击杀者是不是他（更"即时"，正例率低得多）
    next_death   下一个死的是不是他（画出来就是"危险位置"热力图）
    alive_end    他能不能活到回合结束

### 换标签跑 + 跨标签对比

缓存、产物、wandb run 都是**按标签**建的，所以换标签要各跑一遍（一次 `all` ≈ 30 min：
scan 8 + eval scan 2 + train 20 + export 1），而且**别让两个标签写进同一个目录**：

```bash
# can_kill 已经跑过，产物在 out/can_kill/
python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml \
    --set data.label=next_kill  --set data.out=experiment/kill_position/out/next_kill \
    --set wandb.run_name=next_kill
python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml \
    --set data.label=next_death --set data.out=experiment/kill_position/out/next_death \
    --set wandb.run_name=next_death

# 放一起看（只读 out/<label>/ 里的产物，不训练、不开 wandb）
python -m experiment.kill_position.run compare -c experiment/kill_position/config.yaml
```

`compare` 写 `out/compare/<map>.png`：**一行一个标签**（按 `data.LABELS` 顺序），
三列 = 模型 CT \| 模型 T \| **CT − T**（发散色标、0 居中：红 = CT 高，白 = 一样）。
第三列就是"两个队伍分得开吗"最直接的图，`±p99|Δ|` 印在标题上。

同时打印每张图 × 每个标签的 `mean|Δ|` / `max|Δ|` / `模型差 r` / `图内 r`，以及
**两个标签的 CT 图之间**的 Pearson —— 这个数接近 1 就说明"换个标签没换来新东西"。

⚠ 两件事别比错：

* **每一行有自己的色标**（不同标签的概率范围差一个量级），跨行只能比结构和差值，
  不能比颜色浓淡；
* **logloss / acc 不能跨标签比**（`can_kill` 正例率 0.41、`next_kill` / `next_death`
  只有 0.09 量级，基线本来就不同）。要比就比 AUC、`diff_vs_empirical.pearson`
  和格子级 `cells_vs_empirical.pearson`。

## 队伍这一维：为什么两张图可能几乎一样

`ctx_player_team` 是 **0 = CT / 1 = T / -1 = 未知**，`-1` 的行在 scan 时丢掉（实测这批
数据里一行都没有）。同一个物理位置，CT 站和 T 站是两件事，所以：

* 模型输入多一个 `team_embedding`（和 `map_embedding` 并列）；
* 交付 `prob_ct.npy` / `prob_t.npy` 两张图；
* `mask.npy` **只有一张**（两队合并）—— 一个格子有人站过就算走过，和队伍无关。

**样本小的时候这两张图会几乎重合**，原因是**可辨识性**而不是 bug：一格通常只有一支
队伍站过（CT 的架点 / T 的推进路线基本不重叠），"同一个人站在同一格、只换队伍"这件事
在数据里没发生过，模型没有信息去区分它。本地冒烟那份（de_inferno，7,350 行 / 2,252 格）
实测 `两队都站过的格子 552 个（各 ≥10 行的只有 1 个）、最大差 0.0027、r = 0.99999`
—— 这就是"没有信息"的样子。

**全量数据上这条已经不是问题**（6 张图 / 1.4 亿行）：94%~99.8% 的可走格子两队都站过
（4,283~6,167 格，其中各 ≥10 行的 4,233~5,807 格），两张图 `max|差|` 0.35~0.47、
`mean|差|` 0.08~0.12，**模型差与训练数据经验差的相关系数 0.67~0.88** —— 队伍这一维
真的学到了东西，不只是给整张图加了个常数。

读 `meta.json` 的 `metrics.team_effect`：

* `cells_with_both_teams[_10rows]`：能辨识的格子有多少；
* `diff_vs_empirical.pearson`：模型的**两队差** vs 数据的**两队差** —— "差得对不对"看这个；
* `max_abs_diff` / `pearson`：只说明"差多少"。后者是同一格上两张图的相关系数
  （`1` = 队伍完全不影响输出，`0` = 换队伍的差和换位置一样大），它由三个 std 决定
  （`r = (σct²+σt²−σd²)/(2σctσt)`），**别当成"两张图像不像"**；实测 −0.09~0.30 是正常的，
  因为 σd ≈ 0.12 已经和 σ ≈ 0.07~0.13 同量级。

**所以图上把外推的部分涂灰**：`prob_ct.png` 里只有 CT 站过的格子是彩色的，其余能走的
格子是中灰（= CT 从没有数据，值是模型外推的）。两张图靠这个才是"看着不一样"的，
也提醒你别把灰色的数当真。数据文件（`prob_*.npy`）仍然覆盖整个 `mask` —— 任务要求
"每个能走的格子都要有值"，外推值也给了；想自己按覆盖度裁掉就
`prob_ct[np.where(counts_ct == 0)] = np.nan`（`counts_ct` 在 `grid.npz` 里）。

**为什么排除 `de_nuke` / `de_overpass`**：这两张图的 `map` embedding 行拿不到梯度、停在
初始化上，模型对它们没有任何信息 —— 给一个"乱猜"的 logit 不如不交付。真要它们参与，
把 `data.exclude` 清空再重训一遍即可（代码不分地图，8 张都能跑）。

**"能走"是下界**：一个格子算"出现过"= 训练数据里有人在里面站过。没人站过不代表走不了
（demo 只覆盖了这些对局里的路线），只代表这批数据里没去过。`counts` 在 `grid.npz` 里，
想改判据（比如 `counts >= 3`）不用重扫。一格 ≈ 39 HU ≈ **1 m**。

⚠ 另一个"看起来空"的原因不是没数据：`[0,1]²` 覆盖的是 `±5000 HU`，而一张图实际只占
中间一块（de_inferno 的走位范围是 `x01 ∈ [0.29, 0.71]`、`y01 ∈ [0.33, 0.71]`，见
`prob_plain.png`）。这是**任务指定的坐标系**（和 `spatial_prediction` 的 `x,y` 完全一致），
不是裁错了 —— 好处是同一套 `[0,1]²` 对 8 张图通用，代价是有效分辨率只有 ~90 格宽。

---

## 三、怎么跑

只有**一个**配置文件 `config.yaml`，它就是本机这份全量数据的实验设置。

    # 全流程：scan（8 min）+ train（8~15 min）+ export（1 min）
    conda activate cs-net-v5
    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml

    # 只重画图（换了配色 / 色标，不用重训）
    python -m experiment.kill_position.run export -c experiment/kill_position/config.yaml

    # 单独重训（缓存已经在，跳过 scan）
    python -m experiment.kill_position.run train -c experiment/kill_position/config.yaml

三段各自碰什么：

    scan    读 data.root/<split>/*.npz，train 和 eval 各扫一遍，落两份缓存。**只做一次**
    train   只读缓存 → out/model.pt + out/metrics.json
    export  只读缓存 + checkpoint → out/<map>/ 的 npy / npz / png

`--set a.b=c` 和 `training/spatial_prediction/train.py` 一个写法（值按 YAML 解析，
所以 `--set data.maps=[de_inferno]` 是列表、`--set train.epochs=6` 是整数）。
`--data-root` / `--out` / `--no-draw` 是几个常用 `--set` 的简写。

### 进度条和 wandb

两个都已经接好，跑 `all` 就能看到：

    scan    tqdm 逐文件（`scan train` 22 万、`scan eval` 2.5 万），右侧是当前地图和序号
    train   每个 epoch 一条（`epoch 3/12`），右侧实时 `loss` 和 `lr`

wandb 默认 `mode: offline`：**不需要账号**，曲线写到 `.build/kill_position/wandb/`，
配置在 `config.yaml` 的 `wandb:` 段。要看面板就先装好 wandb 并同步一次：

    wandb sync .build/kill_position/wandb/wandb/offline-run-*

想直接传到云端：`wandb login` 之后把 `mode` 改成 `online`（或 `--set wandb.mode=online`）。
`enabled: false` 就完全不建 run，只剩命令行 + 进度条。

记了这些（一个 `all` 共用一个 run，所以数据量、曲线、图在同一面板）：

    data/*            每张图的训练行数 / 可走格子数 / 扫描耗时
    train/logloss     ┐
    holdout/auc       │ 每个 epoch 一行，分队伍的 auc_CT / auc_T 单独成键
    holdout/logloss   │
    lr, seconds       ┘
    map/<图>/summary  6 张图的 summary.png（训练完传上去）
    team_effect/<图>/*  两张图的最大差、两队各 ≥10 行的格子数、模型差 vs 数据差的 r

`team_effect/*/diff_r` 是判断"CT/T 差别是不是真的"的硬指标（模型差与经验差的相关系数，
全量数据上实测 0.67~0.88）；`cells_both_10rows` 是它的分母规模 —— 这两个一起看，
比看图像素靠谱。

### 训练用 train，泛化看 valid+test

`spatial_prediction` 的三个 split 是**按整份 demo** 切的 —— 实测 14,994 份 demo 里没有
一份跨两个 split。所以 valid/test 对训练来说是完全没见过的数据，直接拿它们当 eval 就行，
不用自己再切一刀 holdout：

* **train 100% 用上**（不用为了留验证集扔掉 2%）；
* **eval 有 1,204 份 demo / 1,610 万行（占 10.2%）**，比从 train 切 2% 大 5 倍；
* 唯一代价：反复盯着 valid/test 调超参等于在拟合它们。这次超参是照着本地单图定的、
  不做网格搜索，所以这个代价现在不存在。

缓存因此分成两份（`{map}.npz` = train 侧、`{map}.eval.npz` = valid+test 侧）：
**eval 侧只用来算指标**，不进 `mask`、不进经验均值、不参与训练 —— 交付的数组严格基于
train split，和"训练数据里出现过没有"这个定义一致。

没有 eval 数据时（`data.eval_splits: []`，或者目录里没有 npz）会退化到从 train 里切：

* `holdout_by: demo`（默认）—— 整份 demo 留出，holdout 里的每份 demo 训练时一行都没见过；
* `holdout_by: row` 是**错的**（会虚高）：一个回合采样 1 s 一帧、标签还是 `can_kill` 这种
  区间内持续为真的量，同一回合的相邻帧几乎重合，按行切等于把同一份信息摊在两边 ——
  模型只要认出"这是哪个回合"就能在 holdout 上蒙对，而那恰恰是它学不到也带不走的东西。
  缓存里那列 `grp`（demo 序号）就是为了按 demo 切。

注意 `config.yaml` 只认 6 张图、只认这个数据目录。想换数据（比如下面那份只有 1 个 demo
的单图小样）就临时覆盖，不要另建配置文件：

    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml ^
        --data-root .build/kill_position/prepared/spatial_prediction ^
        --out .build/kill_position/out_demo ^
        --set data.cache=.build/kill_position/cache_demo --set train.holdout_by=row

### 造数据（如果还没有这份 npz）

    python -m scripts.training_data.prepare --task spatial_prediction \
        --csz-dir <csz 目录> --out-dir <数据根目录>

---

## 四、本地验证（de_inferno，1 张图 / 7350 行）

本地只有 `examples/demos/g161-20261120205240053507484_de_inferno.dem`，所以按它的
`app/data/csz/*.csz` 造了一份单图数据跑通了全流程（59 s 造数 + 1 s 训练）：

    python -m scripts.training_data.prepare --task spatial_prediction ^
        --csz-dir app/data/csz --out-dir .build/kill_position/prepared/spatial_prediction
    python -m experiment.kill_position.run all -c experiment/kill_position/config.yaml ^
        --data-root .build/kill_position/prepared/spatial_prediction ^
        --out .build/kill_position/out_demo ^
        --set data.cache=.build/kill_position/cache_demo --set train.holdout_by=row

（这份小样只有 1 份 demo，valid/test 目录是空的，所以自动退化到"从 train 里切 holdout"；
又因为只有 1 份 demo，只能按行切 —— **这里的 holdout 数字只是拟合参考，不是泛化估计**。）

    文件 16 个（16 个回合）  行 7,350（CT 3,891 / T 3,459）  能走格子 2,252 / 65,536
    正例率 0.443（CT 0.443 / T 0.443）
    holdout（147 行，row 2%）logloss 0.669  AUC 0.612  brier 0.239；分队伍 CT 0.693 / T 0.478
    模型 P 范围：CT 0.272~0.651  T 0.272~0.651（两张图差 ≤0.003，见上面"队伍这一维"）
    格子 vs 经验均值（≥5 行）：CT 204 格 r = 0.504 / T 170 格 r = 0.174

`r` 看着低，但那是**样本量**的问题不是模型的问题：每个格子平均只有 3.3 行，格子经验
均值本身的二项噪声就有 ±0.22（n=5 时）。CT 的 r 明显更高也说明"CT 的击杀更贴站位、
T 的更不贴"——这个 demo 里 CT 有 8 个回防点，T 的击杀更多取决于推进时机。
全量数据（22 万文件 / 141M 行）下每格几千行，这个 r 才有意义。

**几何是对的**，`summary.png` 里能直接看出来：能走的格子严丝合缝地贴在雷达的走廊和房间
上（差一格都会露馅），而且 +y 没搞反（雷达的行是倒的，这两件事同时错就会整体镜像、也
"看起来像"，所以 `selftest` 单独钉了"y 变大 → 雷达行变小"这条）。

    python -m experiment.kill_position.run selftest

不需要任何数据：栅格边界、三条坐标链往返、反查表、标签的 11 类（`10` = 没有下一次，
不能当成人）、AUC 定义、`head.bias` 初始化 = 先验。

---

## 五、模型

    FourierFeatures(2 通道, 8 频, f∈[1,128]) → 34 维
    Embedding(8 张图 × 32) + Embedding(2 队伍 × 16)
    MLP: Linear(82→192) → GELU → Dropout(0.1) → Linear(192→192) ×2 → LayerNorm(192) → Linear(192→1)
    90,913 个参数

* **Fourier 复用 `training/aim/model.py::FourierFeatures`**（不是抄一份）—— 和
  `training/spatial_prediction` 用的是同一个类、同一组默认频率。`f_max = 128` 意味着
  一个周期 = 10000/128 ≈ 78 HU ≈ 2 m，也就是**模型最细只分辨到 2 米**。想让热力图更锐
  就调大它，代价是对单个 demo 的走位噪声更敏感。
* `x, y` **不再做任何归一化**：`ctx_player` 的前两列在写盘前就已经是 `[0,1]`
  （`tasks/aim.py::_SCALE/_BIAS` 里 `clip(v*0.5+0.5, 0, 1)`），模型吃的是和
  `training/spatial_prediction` 逐位相同的坐标。⚠ 这里**不要**再 `*0.5+0.5`。
* **队伍是 embedding 不是 one-hot**：和 `map` 一样，一行 16 维可学习向量比 1 维 0/1
  更能让主干给两支队伍分开留方向。两张图共用**同一份权重**，只换 `team` 这一个输入，
  所以它们的差别只来自队伍这一个变量。
* `head.bias` 初始化成 `logit(先验正例率)`：第 0 步输出就是"全局平均"，loss 从 `H(p)`
  往下走，而不是从随机的 0.5 开始（`selftest` 钉住了这条，也钉住了"换 team 后 logit
  必须变"——`head.weight` 初始全 0，所以那条检查要先把权重打散再比）。
* 损失 `BCEWithLogitsLoss`；AdamW + 线性 warmup + 余弦退火；**行级** holdout 2%。
  不用 valid/test split：`prepare` 的 split 是**按整张图**切的，跨图 holdout 和
  "6 张图一起训"这个设定冲突。

---

## 六、已知取舍

* **色标跨图、跨队伍统一**（所有图所有可走格子的 `p1~p99`，记在 `manifest.json` 的
  `scale`）。每张图各自归一的话，6 张图 × CT/T 之间的颜色就没法比了。
* **概率只在格子中心算**，一格里其他位置模型没算过；交付的 `prob_*.npy` 是这一格的代表值。
* **`mask` 用全量行统计，训练可能只用其中一部分**（`data.max_rows_per_map`）。两者口径
  不同是有意的：第 ① 问的是"训练数据出现过没有"，不是"训练时读到没有"。
* **重画不重训**：`export` 只依赖缓存 + checkpoint，所以换配色/色标/分辨率之外的东西
  不用重跑训练。⚠ 改 `data.grid` 必须清缓存（`counts` 是按 grid 存的，`CACHE_VERSION`
  不会因为换 grid 自动变）。
* `summary.png` 右栏（训练数据经验均值）在本地这张单图上是花的 —— 每格只有几行。
  它存在的意义是全量数据上做"模型 vs 实测"的对照，不是当作标签用。
* **队伍这一维在单图上不可辨识**（见"队伍这一维"）。要判断某张图的 CT/T 两张图值不值得
  分开看，读 `meta.json` 的 `metrics.team_effect`，别看图像素。全量数据上如果
  `cells_with_both_teams_10rows` 还是很小，说明这份数据里两队路线本来就不重叠，
  那 CT/T 分开交付就只是"两个外推"，不如合并成一张 —— 到那时再决定要不要去掉队伍维。
