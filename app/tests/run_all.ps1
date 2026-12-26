# Run every demo-library check in one go.
#
# Usage:  pwsh -File app/tests/run_all.ps1
# Exit code is non-zero if any check fails.
#
# Note on stderr: demoparser2 is Rust, and `test_library.py` deliberately feeds
# it malformed files to prove the panic handling holds.  Those panics print a
# backtrace to stderr, which PowerShell turns into a NativeCommandError and an
# exit code of 1 even though the script succeeded -- so each step's output is
# redirected to its own file and the real exit code is what decides.  That file
# is also the only way a CI failure is ever diagnosable: before, stderr went to
# `$null`, so the v5.0.0 release build failed with nothing but
# "app tests failed" in the log (see the tail printed on failure).

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location $root

$python = if ($env:CSNET_PYTHON) { $env:CSNET_PYTHON } else { 'python' }
$failed = @()

# 打开库之后的后台预热会 import torch（4 GB 的 CUDA 运行库）。测试进程里既不需要
# 也不该等它，所以整个测试运行关掉；`test_preload.py` 自己会临时打开来验行为。
$env:CSNET_NO_PRELOAD = '1'

# A step that never ran anything (`& $null tool`, python not on PATH) exits 0 and
# would read as "passed" while nothing was checked -- the bug the visualizer
# runner documents.  Resolve the interpreter once, up front.  Do NOT probe this
# with `$Error.Count` inside Step: with `*>` the native stderr of test_library
# (demoparser2 panics on purpose) lands in the error stream too, so counting
# errors marks passing steps as failed.
if (-not (Get-Command $python -ErrorAction SilentlyContinue)) {
    Write-Host "python 找不到：$python（用 CSNET_PYTHON 指定解释器）" -ForegroundColor Red
    Pop-Location
    exit 1
}

# One log per step, kept for the whole run and picked up by the CI artifact step
# (`build/test-logs/**`).  Kept on success too -- a green step whose warnings
# mention a deprecation is exactly the thing someone looks for later.
$logDir = Join-Path $root 'build/test-logs/app'
New-Item -ItemType Directory -Force $logDir | Out-Null

function Step($name, $script) {
    Write-Host ""
    Write-Host "=== $name " -NoNewline
    Write-Host ("=" * [Math]::Max(0, 58 - $name.Length))
    $log = Join-Path $logDir ((Split-Path -Leaf $script) -replace '\.py$', '.log')
    & $python $script *> $log
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  -> $name FAILED (exit $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "  ---- tail of $log ----" -ForegroundColor Red
        Get-Content $log -Tail 60 -ErrorAction SilentlyContinue |
            ForEach-Object { Write-Host "  $_" }
        $script:failed += $name
        return
    }
    # Everything else went to the log, so echo the one line that matters -- CI
    # logs stay readable without losing the detail.
    $summary = Get-Content $log -ErrorAction SilentlyContinue |
        Where-Object { $_ -match 'checks passed|passed, \d+ failed' } |
        Select-Object -Last 1
    if ($summary) { Write-Host ("  " + $summary.Trim()) }
}

Step 'paths (dev / frozen / %LOCALAPPDATA%)'          'app/tests/test_paths.py'
Step 'library folders (marker / lock / move / copy)'  'app/tests/test_library_profiles.py'
Step 'library units (config / metadata / db / probe)' 'app/tests/test_library.py'
# 提取现在跑在子进程里（demoparser2 的 Rust 调用会长时间占着 GIL，线程里跑会把
# Web 请求一起冻住）。这里只验协议、错误映射和开关，用假子进程，不解析真 demo。
Step 'extraction process boundary (protocol / errors)' 'app/tests/test_extract_worker.py'
Step 'radar transform + sampling'                     'app/tests/test_radar.py'
Step 'player aggregation + steam avatars'             'app/tests/test_players.py'
Step 'HTTP API'                                       'app/tests/test_api.py'
Step 'front-end wiring (ids / api paths)'             'app/tests/test_ui_wiring.py'
# 版本号只有一处（app/__init__.py 的 __version__）：文档里一律写 cs-net-<x.y.z>
# 占位，所以这里钉的是"单处出处 + 文档里没有写死的具体版本"。
Step 'version single source + placeholder docs'        'app/tests/test_version_consistency.py'
# Model inputs / duel pairing / cache keys / the two /api/ai routes.  Does NOT
# load the real checkpoints (that is test_ai_overlay.mjs, needs a server).
Step 'AI prediction (pairing / windows / cache / api)' 'app/tests/test_ai.py'
# 概率校准（training/calibration.py）：T / bias 的拟合、指标 / ECE、存档校验、导出三件套、
# 以及"没校准的旧权重必须报错"这条不兼容约定。模型是 d_model=16 的迷你版，不碰真权重。
Step 'probability calibration (T / bias / ECE / export / 旧权重)' 'app/tests/test_calibration.py'
# The five AI-stats numbers (kill / round impact, position risk, duel score), the
# per-match aggregate + its disk cache, and the two player-profile endpoints.
# Uses hand-computed fixtures, so no GPU and no real checkpoints.
Step 'AI stats (impact / position / duel score)'       'app/tests/test_ai_stats.py'
# AI 缓存：一场算过没有（比赛级汇总 + 每个回合载荷）、把一场交给 AI 队列、以及
# 入库后自动排队。模型入口换成假的，所以既不加载权重也不跑推理。
Step 'AI cache (per-demo check / queue / auto after ingest)' 'app/tests/test_ai_prewarm.py'
# 打开库之后的后台预热：只排一次、跑在后台、失败不炸；以及"库页面/开库接口会
# 触发它、统计端点不再顶层 import service"这几条防回归的源码约定。
Step 'AI runtime preload (library open)'                'app/tests/test_preload.py'
# 库页面和玩家索引页共用的「一键分析」：每一场的传统统计 + AI 统计 + 图权一次补齐，
# 已缓存的跳过，没有权重时只补传统统计。推理和 build_stats 都换成假的，
# 只跑控制器、去重和两条 HTTP 路由。
Step 'one-click analysis (trad + AI batch, both pages)'    'app/tests/test_analysis.py'
Step 'map control s(v) core + cache rules'             'app/tests/test_map_control.py'
Step 'map vertex-tile cache (boundary / order / npz)'   'app/tests/test_map_vertex_cache.py'
# scripts/download_models.py (mirror fallback, resume, size checks) and the two
# /api/ai/models* routes.  A local HTTP server impersonates the HF repo, so this
# neither downloads 665 MB nor needs the real checkpoints.
Step 'model download (mirror fallback / resume / api)' 'app/tests/test_download_models.py'
# scripts/extract_maps.py (.part + atomic rename, byte progress, bad zips) and the
# two /api/library/maps* routes.  Every zip here is a few hundred bytes, so this
# never unpacks the real 943 MB of map geometry.
Step 'map unpacking (.part / progress / api)'            'app/tests/test_extract_maps.py'
# The launcher and `--packaging-selftest`: this one really starts a server on a
# random port and hits /healthz /library /replay /api/maps, so it is ~15 s slower
# than the others -- but it is the only thing that catches "the entry point does
# not come up", which otherwise only a player would ever see.
Step 'desktop launcher + packaging selftest'             'app/tests/test_desktop.py'

Write-Host ""
if ($failed.Count -gt 0) {
    Write-Host ("FAILED: " + ($failed -join ', ')) -ForegroundColor Red
    Write-Host "step logs: $logDir" -ForegroundColor Red
    Pop-Location
    exit 1
}
Write-Host "All demo-library checks passed." -ForegroundColor Green
Pop-Location
exit 0
