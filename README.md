<p align="center">
  <img src="visualizer/static/logo.svg" width="120" height="120" alt="cs-net logo">
</p>

<h1 align="center">CS-NET <img src="https://img.shields.io/badge/version-v5-38bdf8?style=flat-square" alt="v5"></h1>

<p align="center">
  <strong>A CS2 3D AI analysis and replay tool</strong>
</p>

<p align="center">
  <a href="README_CN.md">中文</a>
  ·
  <a href="https://gary2005.github.io/cs-net/?lang=en">Website</a>
  ·
  <a href="#quick-start">Quick start</a>
  ·
  <a href="#download-the-ai-models">Download models</a>
  ·
  <a href="#using-the-web-app">Using the web app</a>
  ·
  <a href="#repository-layout">Repository layout</a>
  ·
  <a href="#docs">Docs</a>
  ·
  <a href="#licensing">Licensing</a>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
</p>

---

## What this is

cs-net v5 is an AI analysis tool that runs locally, with 3D replay built in.

## Quick start

Requirements: Python ≥ 3.10, and a Go toolchain (only to build the smoke/fire
side-channel, once).

```bash
git clone https://github.com/Gary2005/cs-net.git
cd cs-net

conda create -n cs-net-v5 python=3.10 -y
conda activate cs-net-v5
pip install -r requirements.txt

# 1) build the Go side-channel (smoke voxels + fire cells, once per machine)
bash tools/demo_extract/build_sidechannel.sh      # PowerShell: bash is Git Bash's

# 2) unpack the map geometry (maps/*.obj.zip -> *.obj, ~1 GB on disk)
python scripts/extract_maps.py

# 3) preprocess each map vertex's walkable-voxel id for vertex-tint map control
python scripts/build_vertex_tile.py

# 4) run the app
python -m app --port 5000                         # pick a library, then serve
```

Step 2 can also be done in the browser: while `maps/` is still packed, the library
page shows an **解压地图 / Unpack maps** banner, and one click queues the same
script. Like the weights, it is a one-time thing per checkout.

### No environment? Download the zip

Every release ships two Windows x64 zips that need neither Python nor conda.
`<x.y.z>` in the names below stands for that release's version:

* `cs-net-<x.y.z>-win64-lite.zip` — no weights; the AI panel downloads them (665 MB)
  the first time you click the banner;
* `cs-net-<x.y.z>-win64-full.zip` — weights included, works offline.

Unpack, double-click `cs-net.exe`, done. The map geometry is already unpacked in
both; the library (settings, `library.db`, `csz\`) lives in a folder **you pick**,
so the program folder can be deleted and replaced on every update without
touching it. Details: [packaging/README.md](packaging/README.md).

### Download the AI models

The two checkpoints behind the AI panels are 665 MB together and do not belong in
git, so they live on Hugging Face. Download them **once**, either way:

* in the app: open the library page and click **下载模型 / Download models** in the
  banner that appears when `models/` is missing something;
* from the CLI: `python scripts/download_models.py`.

Both run the same script, which is built on `huggingface_hub` (resume and
checksums included). It probes `huggingface.co` first and, when that is
unreachable, **switches `HF_ENDPOINT` to `hf-mirror.com`** automatically — the
same thing as exporting `HF_ENDPOINT=https://hf-mirror.com` yourself. `--mirror`
forces the mirror, `--endpoint URL` pins a host, and `--check` reports what is
missing without downloading anything.

`python scripts/check_env.py` verifies the whole environment (Python, modules,
side-channel binary, browser, unrar); run it if something looks off.

### Probability calibration (run once after training)

The models emit **logits**; the AI panels need **probabilities**. Temperature
scaling (`z' = z / T + b`, one T / bias per head) is fitted on `valid` and
reported on `test`:

```bash
python -m training.aim.calibrate              models/aim/<run>.pt
python -m training.spatial_prediction.calibrate models/spatial_prediction/<run>.pt
```

Each run writes `models/<task>/<run>-calibrated/`: the exported
`<run>-calibrated.pt` (**with the `calibration` block**), its `.yaml`, and
`calibration.json` (acc / loss / ECE before and after, plus T / bias). Point
`app/ai/models.py::PINNED_WEIGHTS` at the new `.pt` to switch.

**Inference only accepts calibrated weights**: pointing it at a training
checkpoint makes the AI panels say "run the calibration script first" instead of
silently serving uncalibrated probabilities (`app/ai/service.py` and the
visualizer predictor both go through the single
`training/calibration.py` entry point).

## Using the web app

0. **Pick a library** — a library is a folder (settings, `library.db`, `csz\`,
   `ai\`, logs). `python -m app` starts the server and opens straight onto the
   chooser page: create a new folder or open an existing one, and recent ones are
   remembered. Switch later with the library chip in the top bar. The program
   folder can be deleted and replaced when updating; the library is untouched and
   can be moved or shared. Know the path already?
   `python -m app --library D:\cs-net-libs\main`.
1. **Add a watch folder** — top bar → **设置 / Settings** → paste the directory
   that holds your demos (candidates found on this machine are listed) → **Save**
   → **扫描 / Scan**. The library starts empty on purpose: the folder has to be
   yours.
   No folder to watch? **上传 / Upload** in the top bar takes one or more `.dem`
   files (or a 5E `.zip`), or drag them onto the page: they land in the
   library's upload staging area and are removed once the `.csz` is written; a
   demo whose content is already in the library is recognised and skipped
   instead of being parsed again. Settings →
   **入库时把 .dem 复制到库文件夹** keeps a copy inside the library too.
2. **Wait for extraction** — each `.dem` becomes a `.csz` in the background
   (110 MB → ~7 MB). Progress shows in the list and in the **任务 / Tasks** drawer.
3. **Watch it back** — tick one or more demos → **载入分析 / Load analysis** →
   the 3D replay page: players, grenades, smoke volumes, fire cells, kill feed,
   minimap, visibility.
4. **Browse players** — the **玩家 / Players** page aggregates every demo in the
   library; each profile has aim/impact stats, and a **AI 数据 / AI stats** tab.
   The **一键分析 / Analyze all** button in the top bar fills both caches
   (traditional + AI) for every demo in one background pass and skips whatever
   is already cached, so profiles open instantly afterwards. The library page
   has the same button, backed by the same endpoint.
   **加入关注 / Watch** follows the **Steam account**, not the name, so the same
   person stays highlighted whichever platform (or in-game name) they play under.
5. **Turn on AI** — in the right sidebar's **Analysis** switches on the replay page:
   **AI 预测面板** (round win chance, per-player five heads) and **AI 对枪**
   (who wins the next duel, as an arc).
   The library page's top bar has the same **一键分析 / Analyze all** button as
   the players page: one click fills the traditional and AI caches for every
   demo in the library (the badge counts what is still missing).
   **Run AI analysis after ingest** in Settings is on by default, so a freshly
   extracted demo is queued right away and replays / stats open without waiting.
6. **Share** — the match stats dialog and the player profile both have a
   **分享图片 / Share image** button that exports a PNG with the logo and the
   project link. Warmup kills are excluded from every number: some platforms
   (5E) record the pre-match warmup, which used to double round 0's K/D.

## Repository layout

```
app/                              The web app: demo library, player pages, AI panels (Flask + SQLite)
visualizer/                       3D replay studio (Flask + Three.js) — also the site logo
site/                             Static GitHub Pages showcase (no build step)
tools/demo_extract/               .dem -> .csz extractor: per-tick, zstd, smoke/fire decoders
training/                         PyTorch models and trainers (what the AI panels load)
scripts/training_data/            .csz -> task datasets for training
scripts/                          Helpers: download_models.py, extract_maps.py, check_env.py, export_weights.py
packaging/                        PyInstaller spec + zip script for the double-click Windows build
maps/optimized_obj_files/         Decimated map geometry (.obj.zip — unpack with extract_maps.py)
models/                           The two pinned checkpoints (git-ignored, downloaded)
```

The `.csz` codec is exact: `codec.save` → `codec.load` is bit-identical
(`codec.equal`), not approximate. The extractor samples every tick (≈64 Hz) and
reads smoke voxels and fire cells through a small Go side-channel for the fields
`demoparser2` cannot reach.

## Docs

| Doc | Contents |
|---|---|
| [app/README.md](app/README.md) | Demo library, thumbnails, player pages, AI panels, HTTP API |
| [visualizer/README.md](visualizer/README.md) | Replay studio behaviour and internals |
| [tools/demo_extract/README.md](tools/demo_extract/README.md) | `.csz` field tree, sampling modes, smoke voxels, fire cells |
| [tools/demo_extract/API.md](tools/demo_extract/API.md) | Field-level reference, measured magnitudes, pitfalls |
| [scripts/training_data/README.md](scripts/training_data/README.md) | Writing a task, slicing samples, dataset pitfalls |
| [packaging/README.md](packaging/README.md) | The double-click Windows build: spec, sizing, release workflow |

## Licensing

The **code** in this repository is MIT — see [LICENSE](LICENSE).

The **game content** is not. `visualizer/static/assets/` (weapon models,
textures, smoke/fire sprites, HUD icons, radar images) and the geometry in
`maps/optimized_obj_files/` are derived from Valve's Counter-Strike 2 content,
© Valve Corporation.
