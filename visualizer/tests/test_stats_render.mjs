#!/usr/bin/env node
/**
 * test_stats_render.mjs — 「统计」弹窗的**渲染**测试（headless Chrome + CDP）。
 *
 * 数据的正确性归 `test_stats.py` 和 `app/tests/test_library.py` 管（聚合、
 * 伤害口径、和库里的记分板对拍）。这里只管**点开之后画出来的东西**：
 *
 *   * 点右侧栏最上面的「统计」→ 弹窗真的开了，两个顶层页签都在
 *   * 传统页签的二级视图是 概览 → 对枪细节 → 逐回合 → 经济：概览只有两队核心榜和
 *     本场领先；对枪细节才出 6 列细节表与完整 13 列合计；逐回合一次只一张
 *     矩阵，四个指标靠按钮切换；经济出五档分类、两队装备价值时间线和单回合明细
 *   * 切到 AI 页签「有反应」：有进度条（冷启动）或者直接出表（缓存命中）
 *   * 完整合计表的表头就是设计里那 13 列，顺序也对
 *   * 每张矩阵的回合列数 == 这场比赛的实际回合数，每人一行
 *   * **正在回放的那一回合**被标出来（换回合之后还得跟着动，所以这里用点回合号
 *     的方式走一遍真实交互）
 *   * 单回合明细的选回合方式和矩阵一样：一排能点的回合号；点一下 = 回放跳到
 *     那一回合、弹窗**不关**、矩阵高亮列和下面这张表一起换
 *   * 三条关闭路径：✕ / 点遮罩 / Esc —— 这是个**整页遮罩**，关不掉就等于把回放页
 *     锁死了（顶栏、时间轴、画布都在它下面）
 *   * 全程没有 JS 异常
 *
 * 最后截一张图存到 `.build/stats_modal.png`，肉眼看一眼版式（数字列对齐、
 * 表头不换行这些只有看图才知道）。
 *
 * 用法：
 *   python -m app.server --port 5099 --no-watch &
 *   node visualizer/tests/test_stats_render.mjs http://127.0.0.1:5099 /path/to/match.csz
 *
 * 需要 Chrome + 一个在跑的服务端 + 一份 .csz；缺任何一个都以 2 退出（= 没跑成，
 * 不是"通过"）。
 */

import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

// 和其他 CDP 测试共用同一份候选表（Windows 上以前只能靠外面设 CHROME_PATH）
const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].filter(Boolean);

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const BASE = process.argv[2] || 'http://127.0.0.1:5099';
const CSZ = process.argv[3];
const SHOT = process.argv[4] || join(ROOT, '.build', 'stats_modal.png');
const ECON_SHOT = SHOT.endsWith('.png')
  ? SHOT.slice(0, -4) + '_economy.png' : SHOT + '_economy.png';
const ECON_DETAIL_SHOT = SHOT.endsWith('.png')
  ? SHOT.slice(0, -4) + '_economy_detail.png' : SHOT + '_economy_detail.png';

if (!CSZ) {
  console.error('用法: node visualizer/tests/test_stats_render.mjs <server-url> <match.csz>');
  process.exit(2);
}
const CHROME = CHROME_CANDIDATES.find((p) => existsSync(p));
if (!CHROME) {
  console.log('SKIP: no Chrome found (set CHROME_PATH)');
  process.exit(2);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let passed = 0, failed = 0;
const check = (name, ok, detail = '') => {
  if (ok) { passed++; console.log(`  ok   ${name}`); }
  else { failed++; console.log(`  FAIL ${name}${detail ? '   ' + detail : ''}`); }
};

// ── 先让服务端把这场比赛的会话建起来（弹窗读的是 /api/stats）──────────────
const postJson = async (path, body) => {
  const r = await fetch(BASE + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return { status: r.status, json: await r.json().catch(() => null) };
};

const { status: loadStatus, json: load } = await postJson('/api/load', { path: CSZ });
if (loadStatus !== 200 || !load || !load.job_id) {
  console.error(`FAIL 无法加载 ${CSZ}: ${loadStatus} ${JSON.stringify(load)}`);
  process.exit(1);
}
let summary = null;
for (let i = 0; i < 900; i++) {
  const st = await (await fetch(`${BASE}/api/load/status?job_id=${load.job_id}`)).json();
  if (st.state === 'done') { summary = st.summary; break; }
  if (st.state === 'error') { console.error('解析失败: ' + st.error); process.exit(1); }
  await sleep(1000);
}
if (!summary) { console.error('FAIL 解析超时'); process.exit(1); }
check(`服务端加载了这场比赛（${summary.rounds.length} 回合）`, summary.rounds.length > 0);

// 接口层的形状先量一遍：渲染那边拿到的就是这份数据
const statsRes = await fetch(BASE + '/api/stats');
const stats = await statsRes.json();
const nPlayers = (stats.players || []).length;
check('/api/stats 有每场合计', statsRes.status === 200 && nPlayers > 0, `${statsRes.status}`);
check('每回合四个数组都和人数等长',
  (stats.per_round || []).length === stats.rounds
  && stats.per_round.every((r) => ['kills', 'deaths', 'damage', 'damage_taken']
    .every((k) => r[k].length === nPlayers)));
check('/api/stats 带每回合经济分类（两队、五档之一）',
  stats.economy?.available === true
  && stats.economy.rounds.length === stats.rounds
  && stats.economy.rounds.every((r) => r.teams.length === 2
    && r.teams.every((t) => stats.economy.buy_types.includes(t.buy_type))));

// ── 起 Chrome + 接 CDP ──────────────────────────────────────────────────────
// 随机端口：写死端口时连着跑两次，上一轮的 Chrome 还没释放就会连不上
const PORT = Number(process.env.CDP_PORT || (20000 + Math.floor(Math.random() * 20000)));
const profile = mkdtempSync(join(tmpdir(), 'stats-'));
const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--no-sandbox',
  // 软件 WebGL：headless 里没有真 GPU，不给这个 three.js 拿不到 context
  '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--window-size=1400,900', 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] });

let wsUrl = null;
for (let i = 0; i < 60 && !wsUrl; i++) {
  await sleep(250);
  try {
    const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    wsUrl = list.find((t) => t.type === 'page')?.webSocketDebuggerUrl;
  } catch { /* not up yet */ }
}
if (!wsUrl) {
  console.log('SKIP: could not reach Chrome DevTools');
  chrome.kill();
  process.exit(2);
}

const ws = new WebSocket(wsUrl);
await new Promise((r) => { ws.onopen = r; });
let msgId = 0;
const pending = new Map();
const consoleErrors = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === 'Runtime.exceptionThrown') {
    consoleErrors.push(m.params.exceptionDetails.exception?.description
      || m.params.exceptionDetails.text);
  }
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
    consoleErrors.push(m.params.args.map((a) => a.value || a.description).join(' '));
  }
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
const send = (method, params = {}) => new Promise((res) => {
  const id = ++msgId; pending.set(id, res);
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, returnByValue: true });
  if (r.result?.exceptionDetails) {
    throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 600));
  }
  return r.result?.result?.value;
};

await send('Runtime.enable');
await send('Page.enable');
await send('Page.navigate', { url: `${BASE}/replay` });

let ready = false;
for (let i = 0; i < 120 && !ready; i++) {
  await sleep(500);
  ready = await evaluate(`(() => {
    const app = document.getElementById('app');
    return !!app && !app.classList.contains('hidden')
      && !!document.getElementById('player-card-0');
  })()`).catch(() => false);
}
check('回放页起来了（#app 可见 + 玩家卡片已在）', ready);

check('弹窗一开始是关着的',
  await evaluate(`document.getElementById('stats-modal').classList.contains('hidden')`) === true);

// 右栏的本场速览和回合按钮是这一版的新入口。先等自动统计到齐（测试起点已经
// 打过 /api/stats，正常情况下这里直接命中）。
let quickReady = false;
for (let i = 0; i < 80 && !quickReady; i++) {
  await sleep(250);
  quickReady = await evaluate(`document.querySelectorAll('#quick-stats .quick-team').length === 2
    && document.querySelectorAll('#quick-stats .quick-table tr.quick-player').length === ${nPlayers}`).catch(() => false);
}
const replayChrome = await evaluate(`(() => {
  const buttons = [...document.querySelectorAll('#round-grid .round-btn')];
  return {
    quick_ready: document.querySelectorAll('#quick-stats .quick-team').length === 2,
    quick_rows: document.querySelectorAll('#quick-stats .quick-table tr.quick-player').length,
    quick_groups: [...document.querySelectorAll('#quick-stats .quick-table tr.quick-team-row')]
      .map((r) => r.textContent.replace(/\\s+/g, ' ').trim()),
    quick_headers: [...document.querySelectorAll('#quick-stats .quick-table thead th')]
      .map((th) => th.textContent.trim()),
    quick_legacy: document.querySelectorAll('#quick-stats .quick-leader').length,
    quick_data: [...document.querySelectorAll('#quick-stats .quick-table tr.quick-player')].map((r) => ({
      idx: Number(r.dataset.player),
      name: r.querySelector('.quick-player-inner span').textContent.trim(),
      vals: [...r.querySelectorAll('td')].slice(1).map((td) => td.textContent.trim()),
    })),
    buttons: buttons.length,
    winners: buttons.map((b) => b.querySelector('.round-btn-win').textContent.trim()),
    aria: buttons.every((b) => (b.getAttribute('aria-label') || '').length > 8),
    active: document.querySelector('#round-grid .round-btn.active')?.dataset.round,
    pressed: document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round,
    old_select: !!document.getElementById('round-select'),
    details_open: document.getElementById('inspector-details').open,
    details_label: document.querySelector('.inspector-toggle')?.textContent.trim(),
    ai_parent: document.getElementById('ai-panel')?.parentElement?.id,
    stats_button: document.getElementById('btn-stats').textContent.trim(),
    logo_loaded: (() => { const i = document.getElementById('map-logo'); return !!i && !i.hidden && i.naturalWidth > 0; })(),
  };
})()`);
const quickDataOk = replayChrome.quick_data.every((row) => {
  const p = stats.players.find((x) => Number(x.idx) === row.idx);
  return p && row.name === p.name
    && row.vals[0] === `${p.kills}/${p.deaths}/${p.assists}`
    && row.vals[1] === Number(p.adr).toFixed(1)
    && row.vals[2] === `${Number(p.hs_pct).toFixed(1)}%`
    && row.vals[3] === Number(p.rating).toFixed(2);
});
check('右栏自动填好本场速览，传统数据小面板列出全员 K/D/A、ADR、爆头率和评分',
  replayChrome.quick_ready && replayChrome.quick_rows === nPlayers
  && replayChrome.quick_groups.length === 2
  && JSON.stringify(replayChrome.quick_headers) === JSON.stringify(['选手', 'K/D/A', 'ADR', '爆头率', '评分'])
  && replayChrome.quick_legacy === 0 && quickDataOk,
  JSON.stringify({ quick: replayChrome.quick_headers, groups: replayChrome.quick_groups,
    rows: replayChrome.quick_rows, data: replayChrome.quick_data.slice(0, 2) }));
check('回合选择是一组带 CT/T 获胜方的按钮，旧的回合下拉已移除',
  replayChrome.buttons === stats.rounds && !replayChrome.old_select
  && replayChrome.winners.every((w) => ['CT', 'T', '—'].includes(w))
  && replayChrome.aria && replayChrome.active === '0' && replayChrome.pressed === '0',
  JSON.stringify(replayChrome));
check('详细信息默认折叠，AI 回合胜率在右栏，统计按钮叫「详细统计」',
  replayChrome.details_open === false && replayChrome.details_label === '详细信息'
  && replayChrome.ai_parent === 'right-panel' && replayChrome.stats_button === '详细统计',
  JSON.stringify(replayChrome));
check('顶栏地图徽章加载成功', replayChrome.logo_loaded);
await evaluate(`document.querySelector('.inspector-toggle').click()`);
await sleep(100);
const detailsShown = await evaluate(`(() => {
  const d = document.getElementById('inspector-details');
  return d.open && d.querySelector('.inspector-details-body').getBoundingClientRect().height > 100
    && d.querySelector('#inspector-extract').textContent.includes('cs2.demo');
})()`);
check('点「详细信息」才展开提取与回合检查', detailsShown === true);
await evaluate(`document.querySelector('.inspector-toggle').click()`);

// 真点一下按钮（不是直接调 openStats()：验的是那根线接没接上）
await evaluate(`document.getElementById('btn-stats').click()`);
let opened = false;
for (let i = 0; i < 40 && !opened; i++) {
  await sleep(250);
  opened = await evaluate(`!document.getElementById('stats-modal').classList.contains('hidden')
    && document.querySelectorAll('#stats-body .stats-team-card').length === 2`).catch(() => false);
}
check('点「统计」→ 弹窗打开且概览的两张队伍卡画好了', opened);

const overview = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const cards = [...body.querySelectorAll('.stats-team-card')];
  const tables = cards.map(c => c.querySelector('.stats-team-table'));
  const tabs = document.getElementById('stats-subtabs');
  return {
    team_cards: cards.length,
    team_names: cards.map(c => c.querySelector('.stats-team-name').textContent.trim()),
    team_scores: cards.map(c => c.querySelector('.stats-team-score').textContent.trim()),
    team_rows: tables.map(t => t.querySelectorAll('tbody tr').length),
    team_head: [...tables[0].querySelectorAll('thead th')]
      .map(th => th.textContent.replace('?', '').trim()),
    highlights: [...body.querySelectorAll('.stats-highlight')].map(h => h.textContent.trim()),
    has_overview: !!body.querySelector('.stats-overview'),
    has_matrix_now: !!body.querySelector('.stats-matrix-wrap'),
    has_round_detail_now: !!document.getElementById('stats-round-detail'),
    tips: body.querySelectorAll('th.has-tip').length,
    tabs: [...document.querySelectorAll('.stats-tab')].map(b => b.textContent.trim()),
    subtabs: tabs ? [...tabs.querySelectorAll('.stats-subtab')].map(b => b.textContent.trim()) : [],
    subtab_active: tabs?.querySelector('.stats-subtab.active')?.textContent.trim() || '',
    subtab_hidden: tabs?.hidden ?? true,
    subtitle: document.getElementById('stats-subtitle').textContent,
    overflowY: getComputedStyle(body).overflowY,
  };
})()`);

check('两个页签：传统数据 / AI 数据',
  JSON.stringify(overview.tabs) === JSON.stringify(['传统数据', 'AI 数据']),
  JSON.stringify(overview.tabs));
check('传统数据有第二层视图：概览 / 对枪细节 / 逐回合 / 经济',
  !overview.subtab_hidden
  && JSON.stringify(overview.subtabs) === JSON.stringify(['概览', '对枪细节', '逐回合', '经济'])
  && overview.subtab_active === '概览',
  JSON.stringify({ hidden: overview.subtab_hidden, tabs: overview.subtabs, active: overview.subtab_active }));
check('默认概览只有两张队伍卡和亮点，不直接铺开四张矩阵',
  overview.team_cards === 2 && overview.has_overview
  && !overview.has_matrix_now && !overview.has_round_detail_now,
  JSON.stringify(overview));
check('队伍卡列出队名 / 比分，选手按队伍分成两组',
  overview.team_scores.join(':') === `${stats.teams[0].score}:${stats.teams[1].score}`
  && overview.team_rows.reduce((a, b) => a + b, 0) === nPlayers
  && overview.team_rows.every((n) => n > 0),
  JSON.stringify({ scores: overview.team_scores, rows: overview.team_rows }));
check('概览选手榜的核心列：K / D / A / K/D / ADR / KAST / 评分',
  JSON.stringify(overview.team_head) === JSON.stringify(
    ['选手', 'K', 'D', 'A', 'K/D', 'ADR', 'KAST', '评分']),
  JSON.stringify(overview.team_head));
check('三个“本场领先”都从现有数据算出', overview.highlights.length === 3,
  JSON.stringify(overview.highlights));
check('概览表头带口径解释标记', overview.tips >= 4, String(overview.tips));
check('副标题写出比分 / 地图 / 回合数 / 人数',
  overview.subtitle === `${stats.map} · ${stats.teams[0].score} : ${stats.teams[1].score} · ${stats.rounds} 回合 · ${nPlayers} 人`,
  overview.subtitle);
check('弹窗内容区仍可独立滚动', overview.overflowY === 'auto', overview.overflowY);

// 悬停表头 → 解释浮层（"把口径写在 title 上"就是这一条）
const tip = await evaluate(`(() => {
  const th = document.querySelector('#stats-body th.has-tip');
  const r = th.getBoundingClientRect();
  th.dispatchEvent(new MouseEvent('mouseover', {
    bubbles: true, clientX: r.left + 3, clientY: r.top + 3,
  }));
  const box = document.querySelector('.stat-tip');
  return box ? { show: box.classList.contains('show'), len: box.textContent.length } : null;
})()`);
check('悬停表头弹出解释浮层', !!tip && tip.show === true && tip.len > 20,
  JSON.stringify(tip));

// ── 第二层：对枪细节（细节表 + 完整 13 列合计）───────────────────────────
await evaluate(`document.querySelector('.stats-subtab[data-stats-view="duels"]').click()`);
await sleep(120);
const duels = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const detail = body.querySelector('.stats-detail');
  const summary = body.querySelector('.stats-summary-full');
  return {
    active: document.querySelector('.stats-subtab.active')?.textContent.trim(),
    n_tables: body.querySelectorAll('.stats-table').length,
    detail_head: detail ? [...detail.querySelectorAll('thead th')]
      .map(th => th.textContent.replace('?', '').trim()) : [],
    detail_cells: detail?.querySelector('tbody tr:not(.team-row) td:nth-child(4)')?.textContent.trim(),
    detail_rows: detail ? detail.querySelectorAll('tbody tr:not(.team-row)').length : 0,
    summary_rows: summary ? summary.querySelectorAll('tbody tr:not(.team-row)').length : 0,
    summary_head: summary ? [...summary.querySelectorAll('thead th')].map(th => th.textContent.trim()) : [],
    tips: body.querySelectorAll('th.has-tip').length,
    matrix: !!body.querySelector('.stats-matrix-wrap'),
  };
})()`);
check('切到“对枪细节”后出现细节表 + 完整 13 列合计',
  duels.active === '对枪细节' && duels.n_tables === 2
  && duels.detail_rows === nPlayers && duels.summary_rows === nPlayers && !duels.matrix,
  JSON.stringify(duels));
check('细节表是「首杀 / 首死 / 先手 / 侧背身 / 穿烟」六列',
  JSON.stringify(duels.detail_head) === JSON.stringify(
    ['选手', '首杀', '首死', '先手开枪', '侧背身击杀', '侧背身被击杀', '穿烟击杀']),
  JSON.stringify(duels.detail_head));
check('细节表的格子里是「分子/分母」', /^\d+\/\d+/.test(duels.detail_cells || ''), duels.detail_cells);
check('完整合计表保留原来的 13 列', JSON.stringify(duels.summary_head) === JSON.stringify(
  ['选手', 'K', 'D', 'A', '+/-', 'K/D', 'ADR', 'KPR', 'KAST%', '评分', '爆头率', '伤害', '承伤']),
JSON.stringify(duels.summary_head));
check('细节表头带解释标记', duels.tips >= 6, String(duels.tips));

// ── 第二层：逐回合（一次只展示一张矩阵）──────────────────────────────────
await evaluate(`document.querySelector('.stats-subtab[data-stats-view="rounds"]').click()`);
await sleep(120);
const rounds = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const matrices = [...body.querySelectorAll('.stats-matrix-wrap')];
  const m0 = matrices[0];
  return {
    active: document.querySelector('.stats-subtab.active')?.textContent.trim(),
    n_matrices: matrices.length,
    matrix_title: m0?.querySelector('.stats-matrix-head')?.textContent.trim() || '',
    round_cols: m0 ? m0.querySelectorAll('th.round-col').length : 0,
    active_cols: body.querySelectorAll('th.round-col.active').length,
    active_round: m0?.querySelector('th.round-col.active')?.dataset.roundCol,
    active_cells: body.querySelectorAll('.stats-matrix td.round-cell.active').length,
    active_cell_round: body.querySelector('.stats-matrix td.round-cell.active')?.dataset.roundCell,
    metric_tabs: [...body.querySelectorAll('.stats-metric-tab')].map(b => b.textContent.trim()),
    metric_active: body.querySelector('.stats-metric-tab.active')?.textContent.trim() || '',
    round_detail_rows: document.querySelectorAll('#stats-round-detail tbody tr:not(.team-row)').length,
    chips: document.querySelectorAll('#stats-body .round-chips .round-chip').length,
    chip_active: document.querySelector('#stats-body .round-chips .round-chip.active')?.textContent.trim(),
    chips_in_detail: (() => {
      const block = document.querySelector('#stats-body .round-chips')?.closest('.stats-block');
      return !!block && block.querySelector('.section-title').textContent.includes('单回合明细');
    })(),
  };
})()`);
check('切到“逐回合”：四张矩阵只剩一张，其他指标在按钮里',
  rounds.active === '逐回合' && rounds.n_matrices === 1
  && JSON.stringify(rounds.metric_tabs) === JSON.stringify(['击杀', '死亡', '造成伤害', '承受伤害'])
  && rounds.metric_active === '击杀' && rounds.matrix_title.startsWith('击杀'),
  JSON.stringify(rounds));
check(`矩阵的回合列数 == 这场比赛的回合数（${stats.rounds}）`,
  rounds.round_cols === stats.rounds, `${rounds.round_cols}`);
check('正在回放的那一回合只在一张矩阵里被标出来',
  rounds.active_cols === 1 && rounds.active_round === '0',
  `active=${rounds.active_cols} round=${rounds.active_round}`);
check('当前回合的整列也跟着列头高亮',
  rounds.active_cells === nPlayers && rounds.active_cell_round === '0',
  `cells=${rounds.active_cells} round=${rounds.active_cell_round}`);
check('单回合明细：回合号一个回合一个，默认标着当前回放回合',
  rounds.chips === stats.rounds && rounds.chip_active === '1'
  && rounds.chips_in_detail === true && rounds.round_detail_rows === nPlayers,
  JSON.stringify({ chips: rounds.chips, active: rounds.chip_active,
    inside: rounds.chips_in_detail, rows: rounds.round_detail_rows }));

// 换回合之后高亮要跟着动 —— 这是唯一"开着弹窗还能操作回放"的路径
await evaluate(`(() => {
  document.querySelector('#round-grid .round-btn[data-round="4"]').click();
})()`);
await sleep(2500);
const follow = await evaluate(`(() => ({
  col: document.querySelector('th.round-col.active')?.dataset.roundCol,
  cell_round: document.querySelector('.stats-matrix td.round-cell.active')?.dataset.roundCell,
  active_cells: document.querySelectorAll('.stats-matrix td.round-cell.active').length,
  chip: document.querySelector('.round-chip.active')?.textContent.trim(),
  caption: document.querySelector('#stats-round-detail .stats-note')?.textContent || '',
}))()`);
check('换回合之后高亮跟着走（第 5 回合那一列）',
  follow.col === '4' && follow.cell_round === '4' && follow.active_cells === nPlayers,
  JSON.stringify(follow));
// 明细没有自己的"选中回合"，它跟的就是回放：列头高亮、明细那排数字、表标题三者同步
check('明细的回合号 / 表标题也跟着换到第 5 回合',
  follow.chip === '5' && follow.caption.includes('第 5 回合'), JSON.stringify(follow));

// 只换指标，不换回合：矩阵换一张，当前回合的明细还在原处。
await evaluate(`document.querySelector('#stats-body [data-stats-metric="damage"]').click()`);
await sleep(120);
const metricSwap = await evaluate(`(() => ({
  active: document.querySelector('#stats-body .stats-metric-tab.active')?.textContent.trim(),
  title: document.querySelector('#stats-body .stats-matrix-head')?.textContent.trim(),
  col: document.querySelector('th.round-col.active')?.dataset.roundCol,
  chip: document.querySelector('.round-chip.active')?.textContent.trim(),
  matrices: document.querySelectorAll('#stats-body .stats-matrix-wrap').length,
}))()`);
check('点击另一个回合指标 → 同一张矩阵换成该指标，仍只有一张',
  metricSwap.active === '造成伤害' && metricSwap.title.startsWith('造成伤害')
  && metricSwap.matrices === 1 && metricSwap.col === '4' && metricSwap.chip === '5',
  JSON.stringify(metricSwap));

// 切到 AI 页签：第一次要跑模型（几分钟），所以这里只要求"点了有反应" ——
// 有进度条（冷启动）或者直接出表（缓存命中）都算过。到这儿就别再等它跑完了。
await evaluate(`document.querySelector('.stats-tab[data-tab="ai"]').click()`);
let aiOn = false;
let subnavHiddenOnAi = false;
for (let i = 0; i < 40 && !aiOn; i++) {
  await sleep(250);
  const st = await evaluate(`(() => {
    const tab = document.querySelector('.stats-tab[data-tab="ai"]');
    if (!tab || !tab.classList.contains('active')) return null;
    return {
      hidden: document.getElementById('stats-subtabs').hidden,
      ready: !!document.getElementById('stats-progress-fill')
        || document.querySelectorAll('#stats-body .stats-ai').length > 0,
    };
  })()`).catch(() => null);
  if (st) {
    aiOn = st.ready;
    subnavHiddenOnAi = st.hidden;
  }
}
check('点 AI 页签 → 有进度条或直接出表', aiOn);
check('AI 页签下隐藏传统数据的二级视图导航', subnavHiddenOnAi === true);
await evaluate(`document.querySelector('.stats-tab[data-tab="trad"]').click()`);
await sleep(200);
const backTrad = await evaluate(`(() => ({
  active: document.querySelector('.stats-subtab.active')?.textContent.trim(),
  hidden: document.getElementById('stats-subtabs').hidden,
  matrices: document.querySelectorAll('#stats-body .stats-matrix-wrap').length,
}))()`);
check('切回传统页签还停在刚才的“逐回合”子视图',
  backTrad.hidden === false && backTrad.active === '逐回合' && backTrad.matrices === 1,
  JSON.stringify(backTrad));

// 点单回合明细上面那排回合号：跳回放 + 弹窗不关 + 所有表跟着换。
// （矩阵列头是同一个动作，见下一条；这里点的是明细里的，因为那才是新控件。）
await evaluate(`document.querySelectorAll('#stats-body .round-chips .round-chip')[8].click()`);
await sleep(2500);
const after = await evaluate(`(() => ({
  hidden: document.getElementById('stats-modal').classList.contains('hidden'),
  round: document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round,
  chip: document.querySelector('#stats-body .round-chips .round-chip.active')?.textContent.trim(),
  col: document.querySelector('th.round-col.active')?.dataset.roundCol,
  caption: document.querySelector('#stats-round-detail .stats-note')?.textContent || '',
}))()`);
check('点明细上的回合号 = 回放跳到第 9 回合，弹窗不关',
  after.hidden === false && after.round === '8', JSON.stringify(after));
check('点完所有表一起变（矩阵高亮列 / 回合号 / 表标题）',
  after.col === '8' && after.chip === '9' && after.caption.includes('第 9 回合'),
  JSON.stringify(after));

// 矩阵列头走同一条路：也是"跳回合 + 弹窗不关 + 一起变"
await evaluate(`document.querySelectorAll('th.round-col')[2].click()`);
await sleep(2500);
const colClick = await evaluate(`(() => ({
  hidden: document.getElementById('stats-modal').classList.contains('hidden'),
  round: document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round,
  chip: document.querySelector('#stats-body .round-chips .round-chip.active')?.textContent.trim(),
}))()`);
check('点矩阵列头 = 同一个动作（跳第 3 回合，弹窗不关，明细跟着换）',
  colClick.hidden === false && colClick.round === '2' && colClick.chip === '3',
  JSON.stringify(colClick));

// ── 经济：五档分类、两队时间线、单回合装备明细 ─────────────────────────
await evaluate(`document.querySelector('.stats-subtab[data-stats-view="economy"]').click()`);
await sleep(200);
const econUi = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const rounds = [...body.querySelectorAll('.econ-round')];
  const cards = [...body.querySelectorAll('.econ-team-card')];
  const detail = document.getElementById('stats-economy-round');
  return {
    active_tab: document.querySelector('.stats-subtab.active')?.textContent.trim(),
    team_cards: cards.length,
    per_card_chips: cards.map((c) => c.querySelectorAll('.econ-type-chip').length),
    chip_counts: cards.map((c) => [...c.querySelectorAll('.econ-type-chip b')]
      .map((b) => Number(b.textContent))),
    chart_cols: rounds.length,
    bars_per_col: rounds.map((r) => r.querySelectorAll('.econ-bar').length),
    tags_per_col: rounds.map((r) => r.querySelectorAll('.econ-type-tag').length),
    active_col: body.querySelector('.econ-round.active')?.dataset.roundCol,
    detail_cards: detail ? detail.querySelectorAll('.econ-round-card').length : -1,
    detail_rows: detail ? detail.querySelectorAll('.econ-loadout-table tbody tr').length : -1,
    detail_round: detail ? detail.textContent.includes('第 3 回合') : false,
    detail_tags: detail ? detail.querySelectorAll('.econ-type-tag').length : 0,
    legends: body.querySelectorAll('.econ-team-legend-item').length,
    has_rule: body.textContent.includes('队伍开局人均装备价值'),
    has_timeline: [...body.querySelectorAll('.section-title')]
      .some((el) => el.textContent.includes('经济时间线')),
    aria_ok: rounds.every((r) => r.getAttribute('aria-label')?.includes('点击')),
  };
})()`);
check('切到「经济」：两队分类卡 + 五档标签 + 两队时间线',
  econUi.active_tab === '经济' && econUi.team_cards === 2
  && econUi.per_card_chips.every((n) => n === 5)
  && econUi.chip_counts.every((counts) => counts.reduce((a, b) => a + b, 0) === stats.rounds)
  && econUi.legends === 2 && econUi.has_rule && econUi.has_timeline,
  JSON.stringify(econUi));
check(`经济时间线有 ${stats.rounds} 列，每列两队各一根装备价值柱和分类标签`,
  econUi.chart_cols === stats.rounds
  && econUi.bars_per_col.every((n) => n === 2)
  && econUi.tags_per_col.every((n) => n === 2) && econUi.aria_ok === true,
  JSON.stringify(econUi));
check('单回合装备明细跟着当前回放（第 3 回合）：两队、每一行都是选手',
  econUi.active_col === '2' && econUi.detail_cards === 2
  && econUi.detail_rows === nPlayers && econUi.detail_round
  && econUi.detail_tags >= 2,
  JSON.stringify(econUi));

// 点时间线的一列 = 和回合号同一个动作：跳回放、弹窗不关、高亮与明细一起换。
await evaluate(`document.querySelector('#stats-body .econ-round[data-round-col="4"]').click()`);
await sleep(2500);
const econClick = await evaluate(`(() => ({
  hidden: document.getElementById('stats-modal').classList.contains('hidden'),
  round: document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round,
  active_col: document.querySelector('#stats-body .econ-round.active')?.dataset.roundCol,
  detail_round: document.getElementById('stats-economy-round')?.textContent.includes('第 5 回合'),
  active_tab: document.querySelector('.stats-subtab.active')?.textContent.trim(),
}))()`);
check('点经济时间线的一个回合 = 跳回放 + 弹窗不关 + 高亮和明细一起换',
  econClick.hidden === false && econClick.round === '4'
  && econClick.active_col === '4' && econClick.detail_round === true
  && econClick.active_tab === '经济',
  JSON.stringify(econClick));
const econShot = await send('Page.captureScreenshot', { format: 'png' });
if (econShot.result?.data) {
  writeFileSync(ECON_SHOT, Buffer.from(econShot.result.data, 'base64'));
  console.log(`  (截图: ${ECON_SHOT})`);
}
await evaluate(`document.getElementById('stats-economy-round').scrollIntoView({block: 'start'})`);
await sleep(200);
const econDetailShot = await send('Page.captureScreenshot', { format: 'png' });
if (econDetailShot.result?.data) {
  writeFileSync(ECON_DETAIL_SHOT, Buffer.from(econDetailShot.result.data, 'base64'));
  console.log(`  (截图: ${ECON_DETAIL_SHOT})`);
}
await evaluate(`document.getElementById('stats-body').scrollTop = 0`);

// 截图留档（现在弹窗还开着、停在刚跳过去的那一回合）
await sleep(300);
const shot = await send('Page.captureScreenshot', { format: 'png' });
if (shot.result?.data) {
  writeFileSync(SHOT, Buffer.from(shot.result.data, 'base64'));
  console.log(`  (截图: ${SHOT})`);
}

// 三条关闭路径
await evaluate(`document.getElementById('btn-stats-close').click()`);
await sleep(200);
check('✕ 能关掉',
  await evaluate(`document.getElementById('stats-modal').classList.contains('hidden')`) === true);

await evaluate(`document.getElementById('btn-stats').click()`);
await sleep(200);
await evaluate(`document.getElementById('stats-modal').click()`);
await sleep(200);
check('点遮罩能关掉',
  await evaluate(`document.getElementById('stats-modal').classList.contains('hidden')`) === true);

await evaluate(`document.getElementById('btn-stats').click()`);
await sleep(200);
for (const type of ['keyDown', 'keyUp']) {
  await send('Input.dispatchKeyEvent',
    { type, key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
}
await sleep(300);
check('Esc 能关掉',
  await evaluate(`document.getElementById('stats-modal').classList.contains('hidden')`) === true);

check('全程没有 JS 异常', consoleErrors.length === 0, consoleErrors.join(' | '));

ws.close();
chrome.kill();
console.log(failed ? `\n${passed} passed, ${failed} FAILED`
                   : `\nstats modal render: ${passed} passed, 0 failed`);
process.exit(failed ? 1 : 0);
