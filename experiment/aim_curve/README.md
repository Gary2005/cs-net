# aim_curve · 每次击杀的「死前 2 秒」对枪胜率曲线

把一份 demo 库（`D:\cs-net-sgp-major-stage-3` 这种）里**每一次 CT↔T 击杀**变成
一条 **129 个 tick** 的 `P(受害者赢)` 曲线，连同击杀者 / 被击杀者 / 地图 / 回合 /
死亡时间一起写进 **SQLite**。曲线和回放页那条弧线是同一段窗口、同一批列。

```
python -m experiment.aim_curve.run --library D:\cs-net-sgp-major-stage-3
python -m experiment.aim_curve.run --dry-run            # 只统计，不跑模型
python -m experiment.aim_curve.run --demo '*inferno*' --limit 1   # 冒烟
```

> 环境：`conda activate cs-net-v5`。脚本在仓库根目录运行（`python -m ...`），
> 也可以 `python experiment/aim_curve/run.py`。
>
> **汇总版（stage1+2+3）** 在 `out_all/`；`out/` 仍是之前 stage3 单库那版，
> 没有动。见 [§8](#8-汇总版stage1--stage2--stage3out_all)。

---

## 1. 曲线到底是什么

模型是 `models/aim/20261207-141313-calibrated.pt`（网页 `PINNED_WEIGHTS["aim"]`
那份，带 calibration 的 T / bias）。推理窗口和回放页**完全一致**
（`app/ai/features.py`）：

```
AIM_WINDOW = 193                     # 3 s × 64 Hz + 1
窗口        [i1 - 192, i1]
i1         受害者最后一个活帧（死亡事件前一 tick）
列号        0 ................ 64 ............... 192
相对 i1    -3 s .............. -2 s ............. 0 s
曲线取      ↑ 从这一列开始（已看 64 帧 = 死前 3 s → 死前 2 s）
            └────────── 129 个 tick ─────────────┘
```

* 第 0 个点：模型已经看完 `[死前 3 s, 死前 2 s]` 这一段，所以它就是
  **死前 2 秒**那一列（`ARC_FROM_END = 128`，第 `193-1-128 = 64` 列）。
* 最后一个点：受害者**最后一个活帧**，和回放页 `duel.t1` 是同一帧。
* 值：**P(受害者赢)**，也就是回放页弧线的 `duel.p`（服务端把受害者放在
  模型的 A 端）。击杀者的胜率是 `1 - p_victim`，模型 `antisym=true`，两者精确互补。
* 采样率 64 Hz，所以相邻两个点差 `1/64 = 0.015625 s`；`CURVE_T = -2.0 … 0.0`。

`kills.kill_seconds` 是 `player_death` 事件本身的回合内秒数；`window_end_seconds`
是 `i1` 的秒数（通常比死亡事件早 `1/64 s`）。时间 0 点 = 本回合
`round_freeze_end`（和 `.csz` 的 `round_seconds` 一致）。

### 和回放页对拍（已验证）

用库里那份 AI 缓存（`ai/2464f4783aea5a5f/2bcdc1403d52_s16_r0.json`）对同一杀
`xelex -> Ax1Le`（kill 28.219 s）做了一次逐值对拍：

| | 值 |
|---|---|
| 回放页 `kills.p`（死前 2 s，窗口第 65 列） | **0.7057** |
| 本脚本 `p_victim[:, 1]`（第 65 列） | **0.7057** |
| 本脚本 `p_victim[:, 0]`（第 64 列，死前 2 s 的起点） | 0.6990 |

前两项完全一致 → 窗口、列号、A/B 方向、校准都对齐了；第 0 列比探针早一个 tick，
所以值略有差异。回放页 `duel.t1 = 28.203` 也和本脚本的 `window_end_seconds`
逐位相同。

### 和回放页的三个区别（都是故意的）

| | 回放页 | 这里 |
|---|---|---|
| 多场击杀挨得近 | `assign_duels()` 把每个采样点归给「死得最早」的一场，补枪时后一场前半段被前一场占掉 | **一杀一窗口，绝不共享**；每条击杀单独 `(i1, victim, killer)` 前向 |
| 预测结果 | 读 `app/data/ai/<demo>/*.json` 磁盘缓存 | **完全不读预测缓存**，模型 / 特征 / 权重现算 |
| 窗口里死过人 | `plan_duels()` 直接丢掉这场，不画弧线 | 记一条 `skips`（原因写清楚），不影响其他击杀 |

唯一共用的是 `<csz>.obs/r<回合>.npz`（逐帧遮挡）。它是**模型输入**，不是预测
结果，也不含「哪场对枪」的选择。本仓库地图 OBJ 的 mtime 和建库时不同，严格
basis 对不上，所以脚本会先做结构检查 + **锚点抽检**（5 帧和当前几何逐格对拍），
通过就直接复用，不通过才现算（默认不写回用户库）。抽检结果会打一行
`[obs] de_inferno basis=...: 5/5 个锚点与当前几何一致 → 复用`。

---

## 2. 过滤规则

* **只留敌人**：`team[killer] != team[victim]`，且两边都是 `CT` / `T`。
* **去掉自杀**：`a == v`。
* **去掉世界伤害**：`a < 0` / `v < 0`（摔死、无归属的 C4 等）。
* **去掉 C4 爆炸**：`w` 的武器名是 `C4 Explosive`（无论击杀者是谁）。
* **默认保留**手雷 / 火 / 闪 / 烟 / 诱饵 / 刀（回放页也保留，模型训练时也在
  这些击杀上训过）。只想看枪械击杀加 `--exclude-utility`。
* **死得太早的击杀**：`i1 < 192`（窗口不足 3 秒）或 `kill_seconds < 3.0`
  → `reason='early_kill'`，**报告并过滤**。理论上职业局不该有；如果出现，
  脚本会在结尾打印明细，并写进 `early_kills.csv`。

每条被过滤的击杀都进 `skips` 表，`reason` 是机器可读标签：
`suicide` / `world` / `team_kill` / `unknown_team` / `c4` / `utility` /
`early_kill` / `window_dead_victim` / `window_dead_killer` /
`victim_never_alive` / `bad_event` / `bad_slot` / `bad_time`。

> **回合结束那一枪**（`t = ticks[-1] + 1`）保留，和
> `app/ai/service.py::_round_kills` 一致：它的受害者最后一个活帧就是最后一帧，
> 窗口仍然是 193 帧。

---

## 3. 输出

```
<out>/aim_curve.db       SQLite（默认 experiment/aim_curve/out/）
<out>/summary.json       本次运行的汇总（模型指纹、跳过原因、磁盘）
<out>/early_kills.csv    reason='early_kill' 的逐条明细
```

### 表

| 表 | 一行是什么 | 关键列 |
|---|---|---|
| `meta` | 这次运行的定义 | `model`（权重路径 / 参数 / device / epoch）、`aim_window`、`curve_start_col`、`curve_owner='victim'` |
| `demos` | 一份 `.csz` | `demo`（文件名 stem）、`map`、`n_rounds`、`n_kills`、`n_early`、`status`、`csz_bytes`、`csz_mtime_ns` |
| `kills` | 一条击杀 | 见下 |
| `skips` | 一条被过滤的击杀 | `reason`、`detail`、`kill_seconds` |

`kills` 的列：

```
demo, map, round_idx, round_id,
killer_slot, victim_slot,
killer_name, killer_steamid, killer_team,
victim_name, victim_steamid, victim_team,
kill_tick, kill_seconds,
window_end_tick, window_end_seconds,
weapon, hs, dmg, late,
p_victim BLOB,        -- 129 × float32，P(受害者赢)，列 64..192
p_start, p_end        -- p_victim[0] / p_victim[-1]，方便直接排序
```

`p_victim` 用 `np.frombuffer(blob, dtype=np.float32)` 读；第 i 个点的时刻是
`window_end_seconds - 2.0 + i/64`。

### 读回 numpy

```python
from experiment.aim_curve.store import load_curves

d = load_curves("experiment/aim_curve/out/aim_curve.db")
d["p_victim"].shape       # (N, 129)
d["p_killer"]             # 1 - p_victim
d["t"]                    # (129,), -2.0 … 0.0（相对最后活帧）
d["killer"], d["victim"], d["map"], d["round_id"], d["kill_seconds"]
```

也可以直接 SQL：

```sql
-- 每个击杀者的平均曲线（按 tick 平均太啰嗦，先看死前 2 s / 最后一帧）
SELECT killer_name, COUNT(*) AS n,
       AVG(p_start) AS p_victim_at_minus2s,
       AVG(p_end)   AS p_victim_at_death_frame
FROM kills GROUP BY killer_name ORDER BY n DESC;

-- 某张图、某个选手的所有击杀
SELECT * FROM kills WHERE map='de_inferno' AND killer_name='ZywOo';
```

---

## 4. 断点续跑 / 重算

默认**断点续跑**：`demos` 里 `status='done'` 且 `.csz` 的 `size + mtime_ns`
没变就跳过。每份 demo 一个事务，Ctrl+C 只会丢掉当前这一份。

批量默认**按批起子进程**（`--batch-demos`，默认 8 份一批）：一份 demo 把
CUDA context 弄坏（`device-side assert` 是 sticky 的，同一进程里之后每一份都会
报同一个错）时，父进程只丢掉那一份、换一个新进程接着跑剩下的，不会连坐整批。
跑完 `demos` 里会出现三种 `status`：

* `done`：算完了；
* `skipped`：阵容不是 10 人（替补 / 换人 / 少于 10 人），模型没有对应的输入
  形状 —— **不进 AI 数据**，也不重试（重新提取后 `size + mtime_ns` 变了自己会重跑）；
* `error`：真的失败了，下次运行会再试一次。

* `--overwrite`：删掉整个 DB 重算。
* `--no-resume`：不跳过已完成的 demo（保留其它 demo 的行）。
* `--demo <glob>` / `--limit N`：只跑一部分。
* `--dry-run`：只扫 csz，统计可算击杀 / 早杀 / 磁盘，不加载 torch、不写 DB
  （只写 `<out>/dry_run.json`）。
* `--no-obs-verify`：不抽检 `.obs`，直接复用（快，但换过地图 / 算法版本时
  可能拿到旧几何）。
* `--write-obs`：现算的遮挡写回 `<csz>.obs`（默认不往用户库里写）。
* `--no-supervisor`：不开子进程、全在本进程里跑（调试用；一份坏了会连坐后面
  所有份，和以前的 `--fail-fast` 是两种不同的止血方式）。

---

## 5. 成本 / 磁盘（实测）

库：`D:\cs-net-sgp-major-stage-3`，**82 份 csz / 1808 回合**。`--dry-run` 实测
**11 777 条**可算对枪、**0 条早杀**；跳过 `team_kill` 21 / `window_dead_killer` 16 /
`suicide` 3（`window_dead_killer` 是投掷物在本人死后才生效的击杀：窗口里击杀者
已经死了，回放页同样不给弧线）。

单份 demo（`1win-vs-mouz-m1-inferno`，16 回合 / 89 杀）：

| 项 | 数值 |
|---|---|
| 加载 `.csz` | ~7 s |
| 单回合特征（`.obs` 命中） | ~0.2–0.6 s |
| 单回合模型（4–7 个窗口，bf16/cuda） | ~0.15–0.5 s |
| 单份 demo 总耗时 | **~16 s** |
| 曲线本身 | 129 × 4 B = **516 B/杀** |
| SQLite 实际 | **~1.2–1.6 KB/杀**（行 + 4 个索引 + 页开销） |

全库：82 份 × ~15 s ≈ **20–30 分钟**（8 张图各多一次 ~10 s 的锚点抽检；
第一张图还要付一次 numba 编译 ~7 s）。磁盘 **约 14–18 MB**
（11 777 杀 × 1.2–1.6 KB；`--dry-run` 按 1.6 KB 估是 17.97 MiB）。
遮挡缓存 `.obs` 是库自带的，不占本脚本的输出。

> 如果地图 OBJ 的 mtime 和建库时不同（本仓库就是），严格 basis 会 miss。
> 默认的锚点抽检会在第一份该地图的 demo 上花 ~5–10 s（numba 编译 + 地图 BVH），
> 之后同一 `(map, basis)` 直接复用，不会每回合重算。

---

## 6. 实现结构

```
experiment/aim_curve/
  run.py            CLI + 扫描 + 推理 + 写库
  players.py        按选手聚合曲线 + 逐人 CSV / 图
  roles.py          从 HLTV 本地镜像抽 狙击手 / IGL / 步枪手
  stage_summary.py  stage / 队伍 / 选手汇总、跨 stage 去重校验
  plot_all_players.py  全部选手总览 + 左右排名
  plot_teams.py     每队 5 人一张（同样版式）
  store.py          SQLite 建表 / 写行 / summary / load_curves
  features.py       `build_round_tensors` 的镜像（显式传入遮挡，不读缓存）
  obstruction.py    `.obs` 复用 + 锚点抽检（basis 对不上时现算）
  out/              运行产物（gitignore 的目录，第一次跑时创建）
  out_all/          stage1+2+3 汇总版产物（同样是 gitignore 的目录）
```

`run.py` 的扫描和推理是分开的：`scan_round()` 只读原始 `alive / teams /
events`，先把自杀 / 队友 / C4 / 早杀挑掉，再为**有候选击杀的回合**建张量。
所以一个 16 回合的 demo 不会为几百条无关击杀白算特征。

---

## 7. 按选手聚合

`players.py` 把每条击杀变成两个选手视角的曲线：

```
击杀者: [1 - p_victim, 1.0]     # 末点 = 实际击杀
被击杀者: [p_victim, 0.0]       # 100% 经 1-x 变换后为 0
```

按选手收集两类曲线，逐 tick 取算术平均，得到该选手的对枪胜率曲线。
补点 x 是 `+1/64 s`（`player_death` 比最后活帧晚一个 tick）；端点因此等于
该选手的击杀占比，`mean_as_killer` / `mean_as_victim` 是分角色均值。

```bash
python -m experiment.aim_curve.players
```

输出到 `out/players/`：

```
players.npz            所有选手的均值 / 标准差 / 标准误 / 分位数 / 计数
duels.npz              逐杀原始曲线 + 双方选手下标
players_summary.csv    一人一行（关键时刻、时间平均、趋势）
curves/<player>.csv    一人一个 130 行明细
plots/<player>.png     一人一张图
_overview.png          全部选手总览
players_roles.csv      角色映射（roles.py，可选）
```

### 角色映射

HLTV 的选手统计页会写 `Main AWPer for <队>` / `In-game leader for <队>`，
`roles.py` 从本地镜像里把这两行抽出来，归成 `sniper` / `igl` / `rifleman`：

```bash
python -m experiment.aim_curve.roles ^
  --site "F:\视频素材\AI video\player-statistics\web_download\sgp-major-stage3\sgp-major-stage3" ^
  --players experiment/aim_curve/out/players/players.npz ^
  --out experiment/aim_curve/out/players/players_roles.csv
```

输出 `players_roles.csv`：`player`（和曲线数据同名，可直接 join）、`hltv_name`、
`role`、`team`、`is_awper`、`is_igl`。demo 昵称与 HLTV 写法不同时（如
`dev1ce` / `device`）会保留 `hltv_name` 做对照。

### 全部选手总览图

```bash
python -m experiment.aim_curve.plot_all_players
```

输出 `out/players/all_players_ranked.png`：中间 80 条胜率曲线，左侧按
`t=-2s` 胜率排名，右侧按实际击杀占比排名，颜色区分狙击手 / IGL / 步枪手。
同时写 `players_rankings.csv`（两套排名、`rank_change`）。

每队一张同样版式的图：

```bash
python -m experiment.aim_curve.plot_teams
```

输出 `out/players/teams/<team>.png`（16 支队伍）+ `teams/README.md`。

---

## 8. 汇总版：stage1 + stage2 + stage3（out_all/）

`out/` 是之前只跑 stage3 的单库结果；**汇总版在 `out_all/`**，目录结构沿用
`out/`，另外多了 stage 维度的汇总与校验。`--library` 现在可以重复给：

```bash
python -m experiment.aim_curve.run ^
  --library D:\cs-net-sgp-major-stage-1 ^
  --library D:\cs-net-sgp-major-stage-2 ^
  --library D:\cs-net-sgp-major-stage-3 ^
  --out experiment/aim_curve/out_all

python -m experiment.aim_curve.players ^
  --db experiment/aim_curve/out_all/aim_curve.db ^
  --out experiment/aim_curve/out_all/players
```

`--library` 的 stage 标签默认从目录名里的 `stage-N` 推断（这里分别是
`stage1` / `stage2` / `stage3`），也可以显式写 `--library stage1=<路径>`。
只给一个库时行为与以前完全一样，默认库仍是 stage3。

### 8.1 数据范围（实测）

| stage | demo | 回合 | 对枪曲线（kill） | 被过滤 | 早杀 | 队伍 | 选手 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stage1 | 53 | 1100 | 7001 | 24 | 0 | 16 | 80 |
| stage2 | 53 | 1176 | 7671 | 23 | 0 | 16 | 80 |
| stage3 | 82 | 1808 | 11777 | 40 | 0 | 16 | 80 |
| **合计** | **188** | **4084** | **26449** | **87** | **0** | **32 去重后** | **160 去重后** |

过滤原因合计：`team_kill` 43 / `window_dead_killer` 35 / `suicide` 8 /
`world` 1。`stage3` 的 `library.db` 有 85 条 `demo_files`，但磁盘上只有 82 个
`.csz`（`1win-vs-mouz` 3 张图各多存了一条记录）；`run.py` 扫的是实际 `.csz`
文件，所以每张图只算一次。

### 8.2 跨 stage 去重口径

* **demo**：`demos.stage` / `kills.stage` / `skips.stage` 记录每份 demo 属于哪个
  stage；188 个 demo 来自三个库、没有跨库同名或重复内容。`validation.json` 的
  `duplicate_demos=0`、`duplicate_kill_keys=0`、`demos_with_multiple_stages=0`、
  `kills_with_wrong_stage=0`。
* **队伍**：同一个队在多个 stage 的比赛是**不同的 demo**，全部保留；但汇总时
  按规范队名合并成**一支队**（只统计一次），不把同一队按 stage 拆成多支。
  14 支跨 stage 队伍：

  | 路径 | 队伍 |
  |---|---|
  | stage1 → stage2 → stage3 | 100 Thieves、Ninjas in Pyjamas |
  | stage1 → stage2 | Eternal Fire、FlyQuest、Imperial、Liquid、Lynn Vision、PARIVISION |
  | stage2 → stage3 | 1win、Astralis、FUT、G2、Natus Vincere、Nemiga |

  队名采用 HLTV 规范名：demo 元数据里的 `The One` → `1win`、`GOSH` →
  `BC.Game`、`PVISION` → `PARIVISION`、`BB TEAM` → `BETBOOM`、
  `Aurora Gaming` → `Aurora`、`Team Falcons` → `Falcons`、`FUT ESPORTS` → `FUT`、
  `Team Spirit` → `Spirit`、`Team Vitality` → `Vitality`、`Nemiga Gaming` →
  `Nemiga`、`Team Liquid` → `Liquid`、`FaZe Clan` → `FaZe`、`Imperial Esports` →
  `Imperial`、`Lynn Vision Gaming` → `Lynn Vision`、`G2 Esports` → `G2`、
  `9z Globant` → `9z`。
* **选手**：同样只出一行（160 人，不是 240 行）；`players_summary_full.csv` 的
  `n_stages` / `stages` / `n_duels_stage1..3` 记录他参加了哪些 stage、每阶段
  多少对枪，均值曲线是全部 stage 的所有对枪合并。选手跨 stage 没有换队
  （按 steamid + 阵容校验，都是同一队 5 人）。
* **角色**：从用户提供的两份本地 HLTV 镜像合并（stage1+2 的
  `26major-stage1+2-player-stats` + stage3 的 `26major-stage3-player-stats`），
  160/160 全覆盖，0 冲突。`players_roles.csv` 的 `player` 已对齐 demo 昵称；
  `dev1ce/device`、`NAF-FLY/NAF`、`Techno4K/Techno` 等做了别名归一。

### 8.3 新增的汇总文件（都在 `out_all/`）

| 文件 | 内容 |
|---|---|
| `summary.json` | 全量统计 + `by_stage`、去重校验、14 支跨 stage 队伍 |
| `validation.json` | demo/kill 键重复数、stage 归属、角色覆盖、每队人数等硬校验 |
| `players/stage_summary.csv` | 每个 stage 的 demo / 回合 / kill / 队数 / 人数 / 角色数 |
| `players/players_summary_full.csv` | **一人一行**：总表 + team / role / n_stages / stages / n_duels_stage1..3 |
| `players/players_stage_breakdown.csv` | **选手 × stage** 长表（240 行） |
| `players/teams_summary.csv` | **一队一行**：跨 stage 合并后的队伍曲线与排名、stage 路径、分阶段样本 |
| `players/team_stage_breakdown.csv` | **队伍 × stage** 长表（48 行） |
| `players/players_rankings.csv` | 160 人的两端排名（含 team / role） |
| `players/players_roles.csv` | 160 名选手的 role / team 映射（合并两份镜像） |
| `players/all_players_ranked.png` | 160 人总览排名图（标题带 `stage1+2+3`） |
| `players/teams/<team>.png` + `teams/README.md` | 32 支队伍的分图；标题/README 带 stage 路径 |

`players_summary.csv` / `players_stage_breakdown.csv` 等指标口径和之前的
`players_summary.csv` 完全一致（均值曲线的端点 = 击杀占比）。`teams_summary.csv`
的队伍曲线是把 5 名队员的所有对枪等权汇总后按 `n_duels` 加权的均值曲线。
`out_all/players.zip` 是 `out_all/players/` 的打包。

### 8.4 汇总脚本

```bash
python -m experiment.aim_curve.stage_summary
python -m experiment.aim_curve.plot_all_players ^
  --players experiment/aim_curve/out_all/players/players.npz ^
  --roles experiment/aim_curve/out_all/players/players_roles.csv ^
  --out experiment/aim_curve/out_all/players/all_players_ranked.png ^
  --rankings-out experiment/aim_curve/out_all/players/players_rankings.csv ^
  --scope stage1+2+3
python -m experiment.aim_curve.plot_teams ^
  --players experiment/aim_curve/out_all/players/players.npz ^
  --roles experiment/aim_curve/out_all/players/players_roles.csv ^
  --out-dir experiment/aim_curve/out_all/players/teams
```

`stage_summary.py` 只读 `out_all/aim_curve.db` 与 `players_roles.csv`，可随时重跑
覆盖上面五张汇总 CSV / validation。`plot_teams` 会自动读同目录的
`teams_summary.csv` 把 stage 路径带进每张队伍图。
