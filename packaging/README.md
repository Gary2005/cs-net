# 打包成 Windows 双击即用的 zip

给玩家的是两个 zip，解压后双击 `cs-net.exe`，不需要 Python、conda、命令行：

| 包 | 体积 | 权重 | 适合谁 |
|---|---|---|---|
| `cs-net-5.2.2-win64-lite.zip` | ~690 MB | 不随包，首次开 AI 时点横幅下载（665 MB） | 默认选择 |
| `cs-net-5.2.2-win64-full.zip` | ~1.31 GB | 随包，解压即离线可用 | 网络差 / 离线机器 |

地图几何**两个包里都是解压好的**：943 MB 的文本 OBJ 压进 zip 只占约 300 MB，
不值得换玩家一次"点横幅 + 等解压 + 额外占 943 MB"。

## 解压后的形状

```
cs-net-5.2.2-win64\
├─ cs-net.exe                 双击这个（图标是 logo）
├─ _internal\                 Python 运行时 + 依赖 + 模板/静态资源（不能删）
├─ maps\optimized_obj_files\*.obj
├─ models\...                 仅 full 版
├─ build-info.json            版本、commit、torch 版本、权重 sha256
└─ （没有 data\）              库在你自己选的文件夹里，不在程序目录
```

双击之后是一块**控制台**：打出和 `python -m app.server` 同一份横幅（库 / 玩家 /
回放三个地址 + 当前库 + 地图路径），然后滚请求日志，`Ctrl+C` 或关窗口就停。
默认**不自动开浏览器**、也不弹窗口 —— 冻结后的 exe 里让别的程序开浏览器并不可靠
（`webbrowser` / `os.startfile` 会返回成功但什么也不发生），与其猜不如把地址摆在
能复制的地方。第一次用浏览器打开那个地址会进选择页（新建库 / 打开已有文件夹）。

想换形态：`--open` 顺便开浏览器，`--tray` 用托盘图标代替控制台，`--window` 弹那个
带「打开界面 / 复制地址 / 退出」按钮的小窗口。端口默认 5000，被占用会自动换一个
并说一声（不像 `app.server` 那样抛 OSError）。

库不在程序目录里（绿色版）：程序目录只放程序和 `models\` / `maps\`，换版本时整个
删掉重解压即可，库文件夹不受影响；只记路径、不写注册表。最近打开的库列表和运行日志
落在 `%LOCALAPPDATA%\cs-net`（exe 所在目录不可写时也用它），规则在
[`app/library.py`](../app/library.py)，`CSNET_APP_HOME` 可以强制指定。

## 本地怎么打

```bash
# 1) 一个干净的 3.12 环境（原生轮子全是 cp312，别用 3.10/3.11）
python -m venv .build\packenv
.build\packenv\Scripts\pip install -r packaging\requirements-build.txt -r packaging\requirements-app.txt

# 2) 火/烟辅助程序（CI 里由 go build 提供）
bash tools/demo_extract/build_sidechannel.sh

# 3) 地图先解压，权重先就位（full 版要用）
python scripts/extract_maps.py
python scripts/download_models.py

# 4) 打 onedir，再压成两个 zip
.build\packenv\Scripts\python -m PyInstaller packaging\cs-net.spec --noconfirm
pwsh -File packaging\package.ps1 -Flavor both
dist\cs-net\cs-net.exe --packaging-selftest      # 先自检，再发
```

产物在 `packaging\out\`。

## 换版本

版本号只有一处：`app/__init__.py` 的 `__version__`。顶栏徽标、控制台横幅、托盘 /
窗口标题、`--version`、打出来的 zip 名、`build-info.json` 全部从它派生，改一行就够。

给玩家看的文档里还有几处**照抄**的版本（本文件上面的包名表、`USAGE.txt` 里的横幅
示例、两份 README 的下载说明、`topbar.css` 的注释）。它们没法 import，用脚本按句式
改写，一条命令同步：

```powershell
python scripts/bump_version.py            # 补丁号 +1：5.2.2 -> 5.2.3
python scripts/bump_version.py 5.3.0      # 指定版本
python scripts/bump_version.py --check    # 只查不写；不一致时退出码 1
```

脚本认的是 `cs-net-<x.y.z>-win64` / `cs-net v<x.y.z>` / `现在是 v<x.y.z>` 这三种句式，
不依赖旧值 —— 所以以前漏改的版本号也会被一起纠正。`app/tests/test_version_consistency.py`
把"文档 == `__version__`"钉进测试（`app/tests/run_all.ps1` 会跑），漏改在流水线就红。

发版时 tag 必须和 `__version__` 一致：`release-win.yml` 第一步就核对，`v5.2.3` 配
5.2.2 会直接失败，不会打出一个名字和内容对不上的包。

## CI 怎么跑

`.github/workflows/release-win.yml`：

* **push 一个 `v*` tag** → 构建 + 自检 + 组包 + 建 GitHub Release（`lite` / `full` /
  `sha256sums.txt` 三个资产；说明只有 logo + 版本标题，其余留白，发布后手改）；
* **手动 `workflow_dispatch`** → 只跑构建，产物进 artifact（14 天），不建 Release。
  改 `cs-net.spec` 之后用这个验证，不用先想版本号。

流水线里最要紧的一步是自检，它跑的是**打出来的 exe**，而且把 `PATH` 清成只剩
`C:\Windows\system32;C:\Windows`。不清的话，漏收的 DLL 会从 runner 的 Python 环境
里被找到 —— 那就是"CI 全绿、玩家那边 `DLL load failed`"的经典来源。

## 几个刻意的选择

**onedir，不是 onefile。** `--onefile` 等于把 1.5 GB 打成自解压包，每次双击都要
解到 `%TEMP%`，冷启动半分钟，还容易被杀软误报。

**CPU 版 torch。** 默认 Windows 轮子是 `+cu128`（4.4 GB 的 CUDA DLL）。推理是
10 个人、几百毫秒的事，GPU 一点忙帮不上，却要多背 3.5 GB，还要赌玩家机器上
没有 CUDA 运行时的 `DLL load failed`。`app/ai/models.py` 里 `torch.cuda.is_available()`
在 CPU 轮子上恒为 False，自动落回 CPU，代码零改动。

**地图在 CI 里解压。** 见开头：外层 zip 从 207 MB（已是压缩格式）变成约 250 MB，
多 40 MB 下载，换掉玩家一次解压步骤和 943 MB 临时空间。

**权重不随 lite 包。** 公开分发时 0.66 GB 比 1.28 GB 的下完率高得多；权重还能在
HF 上独立更新，不用为了换模型重发整个包。full 版是兜底。

**`--packaging-selftest` 写进 exe 里。** 不是单测，是给产物做的体检：import
`torch` / `numba` / `demoparser2` / `polars` / `pyarrow`、走一遍 `demo_extract` 和
`app.ai` 两条最容易漏的链、必要时**真的解析一张 demo**（`CSNET_SELFTEST_DEMO`）、
起真的 HTTP 服务打 `/healthz` `/library` `/replay` `/api/maps` 等路由，最后打印一行
`SELFTEST_JSON`。缺隐藏 import 时，玩家看到的是"库页面和回放都正常、只有 AI 面板
500"或者"一提取就 `ModuleNotFoundError`" —— 那种 bug 只能靠它挡。

**polars / pyarrow 是 `collect_all` 硬收进来的。** `demoparser2` 是纯 Rust 扩展，
它在 Rust 里 `PyImport_ImportModule("polars")`，PyInstaller 的静态分析看不见。
5.0.0 第一版就栽在这里：源码和自检都正常，玩家一点"提取"就
`ModuleNotFoundError: No module named 'polars'`。这两个包一共给包加了约 245 MB
（未压缩），但少了它们提取功能就是废的。

**scipy 不是可选依赖。** `demo_extract/voxel.py` 的烟雾凸包有两条路：装了 scipy
走 Qhull（C 实现，一颗满云 2.2 ms），没装就**静默**回落到纯 Python beneath-beyond
（147 ms）。两条路算出来的凸包逐格相同，所以测试全绿、画面一样，只有速度差 65 倍
—— 而"逐帧两两遮挡"每颗烟每个 journal 记录都要重建一次。5.0.0 第一版就漏了它：
同一个 7068 帧的回合，遮挡阶段 **102 秒**，补上 scipy 之后 **9.1 秒**（同一个 exe、
同一个回合，除此之外没有任何差别），玩家看到的就是"两两遮挡 1536/7068 帧… 24%
· 28.9 s"。现在 `app/selftest.py::_check_smoke_hull` 把 `HULL_BACKEND == "qhull"`
钉死，少收 scipy 的包在"打包自检"那一步就红，不必等玩家盯着进度条。

**而"装上 scipy"还不等于"能用 Qhull"。** `scipy.spatial` 会程序化 import
`scipy._external.array_api_compat.numpy.fft`（PyInstaller 自带的 hook 还停在
`scipy._lib.…` 的老位置），静态分析看不见它 —— 于是 `import scipy` 成功、
`from scipy.spatial import ConvexHull` 却抛 `ModuleNotFoundError`，又被 `voxel.py`
的 `try/except ImportError` 吞成"没装 scipy"。spec 里因此显式
`collect_submodules("scipy.spatial")` + `collect_submodules("scipy._external.array_api_compat")`；
自检那条会把第一个起不来的模块名打出来，不用再猜。

## 体积预算（实测 5.0.0）

| 组成 | 压缩后 |
|---|---|
| Python 运行时 + 依赖（含 CPU torch 的 114 MB 轮子、polars + pyarrow 的 245 MB、scipy 的 70 MB） | ~380 MB |
| Valve 静态资源（武器模型 / 贴图 / 雷达图，295 MB） | ~260 MB |
| 地图几何（解压后 943 MB 的 OBJ） | ~300 MB |
| 权重 665 MB | full 才有 |

所以 lite **688 MB**、full **1306 MB**。都远在 GitHub Release 单文件 2 GB 之下，
不需要分卷。

## 常见问题

**"Windows 已保护你的电脑"** —— 包没做代码签名，zip 又带 Mark-of-the-Web。
点"更多信息 → 仍要运行"，或者右键 exe → 属性 → 解除锁定。买代码签名证书能消掉它，
这是 v2 的事。

**解压很慢** —— 3 万个小文件，Windows 自带解压要好几分钟，还容易被杀软实时扫描
拖住。建议 7-Zip / Bandizip。

**`_internal` 不能删也不能改名** —— 那是程序本体。`README.txt` 里第一行就该写这个。

**AI 面板一直转/报错** —— 先看 `%LOCALAPPDATA%\cs-net\logs\desktop.log`（或库文件夹
里的 `logs\desktop.log`），再跑一次 `cs-net.exe --packaging-selftest`，把
`SELFTEST_JSON` 那行发出来。

**想知道玩家装的是哪个版本** —— `cs-net.exe --version`，或者看包里的
`build-info.json`（版本、commit、torch 版本、两份权重的 sha256）。
