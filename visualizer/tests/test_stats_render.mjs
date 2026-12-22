#!/usr/bin/env node
/**
 * test_stats_render.mjs — 「比赛统计」弹窗的渲染 / 交互回归（headless Chrome + CDP）。
 *
 * 数据正确性归 test_stats.py / app/tests/test_ai_stats.py 管；这里只验证用户
 * 看得见、点得到的东西：
 *
 *   * 顶部是传统数据 / AI 数据页签；传统数据的五个子视图排在下方，不是同一排
 *   * 概览：比分舞台、三名本场领先、两队名单；默认视图里没有表格；队名优先用
 *     Demo 库批次里的真实名字
 *   * 回合走势：每个选手一个固定色 + 圆形头像；点选 / 再点隐藏 / 多选 / 清空；
 *     指标按组切换，下拉框只列当前组；纵轴按当前已选选手的数值自动取整；
 *     悬浮列表按当前数值从高到低排；点击图上某个回合 / 用键盘浏览也能跳到回放
 *   * 经济：两队分类卡 + 经济柱状图 + 选手装备折线；不再有单回合装备表
 *   * 对位：两队 5×5 击杀矩阵，全部击杀 / 首杀 / AWP 击杀三种口径可切换
 *   * 整场汇总：核心 13 列 + 按需展开九列进阶指标
 *   * AI：回合走势 + AI 整场汇总 + 非表格的「本回合击杀」卡片（难度 + 逐人贡献；冷启动时只验进度）
 *   * 三条关闭路径、切换页签保留视图、全程没有 JS 异常
 *
 * 用法：
 *   python -m app.server --port 5099 --no-watch &
 *   node visualizer/tests/test_stats_render.mjs http://127.0.0.1:5099 /path/to/match.csz
 *   （match.csz 要在当前 Demo 库里；脚本会用它建批次，走真实入口）
 *
 * 截图默认写到 .build/stats_modal.png 等；可用第四个参数改路径。
 */

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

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
const shotFor = (suffix) => SHOT.replace(/\.png$/i, '') + suffix + '.png';

if (!CSZ) {
  console.error('用法: node visualizer/tests/test_stats_render.mjs <server-url> <match.csz> [screenshot.png]');
  process.exit(2);
}
const CHROME = CHROME_CANDIDATES.find((p) => existsSync(p));
if (!CHROME) {
  console.log('SKIP: no Chrome found (set CHROME_PATH)');
  process.exit(2);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let passed = 0;
let failed = 0;
const check = (name, ok, detail = '') => {
  if (ok) { passed++; console.log(`  ok   ${name}`); }
  else { failed++; console.log(`  FAIL ${name}${detail ? '   ' + detail : ''}`); }
};

// 和 main.js 的 signedContributionPct 同一格式：贡献用带符号的两位小数百分比。
const fmtContribution = (v) => {
  if (!Number.isFinite(v)) return '—';
  const pct = Math.round(v * 10000) / 100;
  if (Math.abs(pct) < 0.005) return '0.00%';
  return `${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(2)}%`;
};

// ── 先让服务端把这场比赛建起来，并量一遍接口形状 ─────────────────────────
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

const statsRes = await fetch(BASE + '/api/stats');
const stats = await statsRes.json();
const nPlayers = (stats.players || []).length;
const nRounds = stats.rounds || 0;
const byIdx = new Map((stats.players || []).map((p) => [Number(p.idx), p]));
check('/api/stats 有每场合计', statsRes.status === 200 && nPlayers > 0, `${statsRes.status}`);
check('每回合四个数组都和人数等长',
  (stats.per_round || []).length === nRounds
  && stats.per_round.every((r) => ['kills', 'deaths', 'damage', 'damage_taken']
    .every((k) => r[k].length === nPlayers)));
check('/api/stats 带每回合经济分类（两队、五档之一）',
  stats.economy?.available === true
  && stats.economy.rounds.length === nRounds
  && stats.economy.rounds.every((r) => r.teams.length === 2
    && r.teams.every((t) => stats.economy.buy_types.includes(t.buy_type))));
check('/api/stats 带对位矩阵：all / first / awp 三份 n×n 矩阵 + awp_ok',
  ['all', 'first', 'awp'].every((mode) =>
    Array.isArray(stats.matchups?.[mode])
    && stats.matchups[mode].length === nPlayers
    && stats.matchups[mode].every((row) => Array.isArray(row) && row.length === nPlayers))
  && typeof stats.matchups?.awp_ok === 'boolean');

// 默认选中：每队评分最高（并列看 ADR，再看下标）—— 和 main.js 的种子规则一致。
const defaultSelected = stats.teams.map((team) => [...team.players]
  .map((i) => byIdx.get(Number(i)))
  .filter(Boolean)
  .sort((a, b) => Number(b.rating) - Number(a.rating)
    || Number(b.adr) - Number(a.adr) || Number(a.idx) - Number(b.idx))[0]?.idx)
  .filter((v) => v != null);
const maxKillsFor = (idx) => Math.max(...stats.per_round.map((r) => Number(r.kills[idx]) || 0));
const highKillsIdx = [...stats.players].sort((a, b) => maxKillsFor(b.idx) - maxKillsFor(a.idx)
  || Number(b.kills) - Number(a.kills) || a.idx - b.idx)[0]?.idx;
const lowKillsIdx = [...stats.players].sort((a, b) => maxKillsFor(a.idx) - maxKillsFor(b.idx)
  || Number(a.kills) - Number(b.kills) || a.idx - b.idx)[0]?.idx;
const hexToRgb = (hex) => {
  const h = String(hex || '').trim().replace(/^#/, '');
  if (h.length !== 6) return hex;
  return `rgb(${parseInt(h.slice(0, 2), 16)}, ${parseInt(h.slice(2, 4), 16)}, ${parseInt(h.slice(4, 6), 16)})`;
};

// 回放正常从 Demo 库的批次进，批次条目带着库里（可编辑）的真实队名。测试
// 也走这条真实入口，验证统计里不再拿服务端的占位"队伍 A / 队伍 B"当队名。
const normPath = (p) => String(p || '').replace(/\\/g, '/').toLowerCase();
const libraryRes = await fetch(`${BASE}/api/library/list?limit=1000`);
const library = await libraryRes.json();
const libraryItem = (library.items || []).find((it) =>
  normPath(it.csz_path) === normPath(resolve(CSZ)));
let batchItem = null;
let replayUrl = '/replay';
if (libraryItem) {
  const opened = await postJson('/api/library/open', { ids: [libraryItem.id] });
  if (opened.status === 200 && opened.json?.replay_url) {
    batchItem = (opened.json.items || [])[0] || null;
    replayUrl = opened.json.replay_url;
  }
}
const libraryTeamNames = batchItem ? [batchItem.team_a_name, batchItem.team_b_name] : [];
check('Demo 库批次带真实队名，回放从批次入口打开',
  libraryRes.status === 200 && libraryTeamNames.length === 2
  && libraryTeamNames.every((name) => name && !/^(team|队伍)\s*[ab]$/i.test(name)),
  JSON.stringify({ replayUrl, libraryTeamNames, batchItem }));

// ── 起 Chrome + 接 CDP ──────────────────────────────────────────────────────
const PORT = Number(process.env.CDP_PORT || (20000 + Math.floor(Math.random() * 20000)));
const profile = mkdtempSync(join(tmpdir(), 'stats-'));
const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--no-sandbox',
  '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--window-size=1440,1000', 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] });

let wsUrl = null;
for (let i = 0; i < 80 && !wsUrl; i++) {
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
  const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.result?.exceptionDetails) {
    throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 800));
  }
  return r.result?.result?.value;
};
/** 等一个浏览器表达式变真；30 秒等不到只返回 false，由 check 判失败。 */
const waitFor = async (expr, limit = 30000) => {
  const t0 = Date.now();
  while (Date.now() - t0 < limit) {
    if (await evaluate(expr).catch(() => false)) return true;
    await sleep(150);
  }
  return false;
};
const click = (selector) => evaluate(
  `(() => { const el = document.querySelector(${JSON.stringify(selector)});
    if (!el) return false;
    if (typeof el.click === 'function') el.click();
    else el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
    return true; })()`
);
const screenshot = async (path) => {
  const r = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  if (r.result?.data) {
    writeFileSync(path, Buffer.from(r.result.data, 'base64'));
    console.log(`  (截图: ${path})`);
  }
};
const hoverAt = async (x, y) => {
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  await sleep(120);
};

await send('Runtime.enable');
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false,
});
await send('Page.navigate', { url: `${BASE}${replayUrl}` });

let ready = false;
for (let i = 0; i < 240 && !ready; i++) {
  await sleep(250);
  ready = await evaluate(`(() => {
    const app = document.getElementById('app');
    return !!app && !app.classList.contains('hidden') && !!document.getElementById('player-card-0');
  })()`).catch(() => false);
}
check('回放页起来了（#app 可见 + 玩家卡片已在）', ready);
check('弹窗一开始是关着的',
  await evaluate(`document.getElementById('stats-modal').classList.contains('hidden')`) === true);

// 右栏本场速览此时已经自动填好（统计从页面打开起就自动拉）。
let quickReady = false;
for (let i = 0; i < 120 && !quickReady; i++) {
  await sleep(250);
  quickReady = await evaluate(`document.querySelectorAll('#quick-stats .quick-table tr.quick-player').length === ${nPlayers}`)
    .catch(() => false);
}
check('右栏本场速览先于弹窗就绪', quickReady);
await sleep(300);
await screenshot(shotFor('_replay_quick'));

// ── 概览 ────────────────────────────────────────────────────────────────────
await evaluate(`document.getElementById('btn-stats').click()`);
const opened = await waitFor(`!document.getElementById('stats-modal').classList.contains('hidden')
  && document.querySelectorAll('#stats-body .stats-scoreboard').length === 1
  && document.querySelectorAll('#stats-body .stats-roster-player').length === ${nPlayers}`);
check('点「详细统计」打开弹窗，概览的比分舞台和两队名单画好了', opened);
await sleep(350);
await screenshot(SHOT);

const overview = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const tabs = document.getElementById('stats-subtabs');
  const navTabs = document.querySelector('.stats-tabs').getBoundingClientRect();
  const navSub = tabs.getBoundingClientRect();
  return {
    tables: body.querySelectorAll('table').length,
    scoreboard: body.querySelectorAll('.stats-scoreboard').length,
    scores: [...body.querySelectorAll('.stats-score-team .stats-score-number')].map((el) => el.firstChild.textContent.trim()),
    teams: [...body.querySelectorAll('.stats-score-team-head > span')].map((el) => el.textContent.trim()),
    quickTeams: [...document.querySelectorAll('#quick-stats .quick-team-name')].map((el) => el.textContent.trim()),
    rosterTeams: [...body.querySelectorAll('.stats-roster-team > span')].map((el) => el.textContent.trim()),
    nav: {
      tabsBottom: navTabs.bottom, tabsLeft: navTabs.left,
      subtabsTop: navSub.top, subtabsLeft: navSub.left, subtabsWidth: navSub.width,
    },
    highlights: body.querySelectorAll('.stats-highlight').length,
    highlightAvatars: body.querySelectorAll('.stats-highlight .stats-avatar-img').length,
    rosterPanels: body.querySelectorAll('.stats-roster-panel').length,
    rosterRows: body.querySelectorAll('.stats-roster-player').length,
    rosterAvatars: body.querySelectorAll('.stats-roster-player .stats-avatar').length,
    hasOverview: !!body.querySelector('.stats-overview'),
    active: document.querySelector('.stats-subtab.active')?.textContent.trim() || '',
    subtabHidden: tabs?.hidden ?? true,
    subtabs: tabs ? [...tabs.querySelectorAll('.stats-subtab')].map((b) => b.textContent.trim()) : [],
    tabs: [...document.querySelectorAll('.stats-tab')].map((b) => b.textContent.trim()),
    subtitle: document.getElementById('stats-subtitle').textContent,
    overflowY: getComputedStyle(body).overflowY,
  };
})()`);
check('两个顶层页签：传统数据 / AI 数据',
  JSON.stringify(overview.tabs) === JSON.stringify(['传统数据', 'AI 数据']),
  JSON.stringify(overview.tabs));
check('第二层视图按阅读顺序：概览 / 回合走势 / 经济 / 对位 / 整场汇总',
  overview.subtabHidden === false && overview.active === '概览'
  && JSON.stringify(overview.subtabs) === JSON.stringify(['概览', '回合走势', '经济', '对位', '整场汇总']),
  JSON.stringify({ hidden: overview.subtabHidden, active: overview.active, tabs: overview.subtabs }));
check('五个子视图排在顶层页签下方并左对齐，不再和传统数据 / AI 数据并排',
  overview.nav.subtabsTop >= overview.nav.tabsBottom - 0.5
  && Math.abs(overview.nav.subtabsLeft - overview.nav.tabsLeft) <= 2
  && overview.nav.subtabsWidth > 0,
  JSON.stringify(overview.nav));
check('概览没有表格：用比分舞台、三张领先卡和两队非表格选手名单来表达',
  overview.tables === 0 && overview.hasOverview && overview.scoreboard === 1
  && overview.highlights === 3 && overview.rosterPanels === 2
  && overview.rosterRows === nPlayers && overview.rosterAvatars === nPlayers
  && overview.highlightAvatars === 3,
  JSON.stringify(overview));
check('概览显示真实比分、两支队伍，并优先用 Demo 库的真实队名',
  overview.scores.join(':') === stats.teams.map((t) => String(t.score)).join(':')
  && overview.teams.length === 2
  && JSON.stringify(overview.teams) === JSON.stringify(libraryTeamNames)
  && JSON.stringify(overview.rosterTeams) === JSON.stringify(libraryTeamNames)
  && JSON.stringify(overview.quickTeams) === JSON.stringify(libraryTeamNames),
  JSON.stringify({ scores: overview.scores, teams: overview.teams,
    rosterTeams: overview.rosterTeams, quickTeams: overview.quickTeams,
    expected: libraryTeamNames }));
check('副标题写出地图 / 比分 / 回合数 / 人数',
  overview.subtitle === `${stats.map} · ${stats.teams[0].score} : ${stats.teams[1].score} · ${nRounds} 回合 · ${nPlayers} 人`,
  overview.subtitle);
check('弹窗主体仍是独立滚动区', overview.overflowY === 'auto', overview.overflowY);

// ── 回合走势 ────────────────────────────────────────────────────────────────
await click('.stats-subtab[data-stats-view="rounds"]');
const roundsShown = await waitFor(`!!document.querySelector('#stats-trad-chart .trend-chart')`);
check('切到「回合走势」渲染出折线图', roundsShown);
await sleep(250);

const chart0 = await evaluate(`(() => {
  const c = document.querySelector('#stats-trad-chart');
  const lines = [...c.querySelectorAll('.trend-line')];
  return {
    tables: document.getElementById('stats-body').querySelectorAll('table').length,
    groups: [...c.querySelectorAll('.trend-group')].map((b) => b.textContent.trim()),
    groupActive: c.querySelector('.trend-group.active')?.textContent.trim() || '',
    options: [...c.querySelectorAll('.trend-select option')].map((o) => o.textContent.trim()),
    title: c.querySelector('.trend-title-row h3')?.textContent.trim() || '',
    selected: [...c.querySelectorAll('.trend-player.selected')].map((b) => Number(b.dataset.chartPlayer)).sort((a, b) => a - b),
    players: c.querySelectorAll('.trend-player').length,
    avatars: c.querySelectorAll('.trend-player .trend-avatar').length,
    avatarImgs: c.querySelectorAll('.trend-player .trend-avatar-img').length,
    avatarRadius: getComputedStyle(c.querySelector('.trend-avatar')).borderRadius,
    lines: lines.length,
    lineIds: lines.map((l) => Number(l.dataset.playerIdx)).sort((a, b) => a - b),
    colors: lines.map((l) => l.style.stroke),
    selectedColors: [...c.querySelectorAll('.trend-player.selected')].map((b) => b.style.getPropertyValue('--pc')),
    allPlayerColors: [...c.querySelectorAll('.trend-player')].map((b) => b.style.getPropertyValue('--pc')),
    ticks: [...c.querySelectorAll('.trend-ytick')].map((t) => t.textContent.trim()),
    xCount: c.querySelectorAll('.trend-x').length,
    hitCount: c.querySelectorAll('.trend-hit').length,
    activeBands: [...c.querySelectorAll('.trend-round-bg.active')].map((r) => Number(r.dataset.roundCol)),
    activeX: [...c.querySelectorAll('.trend-x.active text')].map((t) => t.textContent.trim()),
    emptyHidden: c.querySelector('.trend-empty')?.hidden,
    clearDisabled: c.querySelector('.trend-clear')?.disabled,
  };
})()`);
check('回合走势没有表格；分组是交手表现 / 伤害输出 / 开局与细节',
  chart0.tables === 0
  && JSON.stringify(chart0.groups) === JSON.stringify(['交手表现', '伤害输出', '开局与细节'])
  && chart0.groupActive === '交手表现', JSON.stringify(chart0));
check('下拉框只列当前组的指标（五行），初始是击杀',
  chart0.title === '击杀'
  && JSON.stringify(chart0.options) === JSON.stringify(['击杀', '死亡', '击杀 − 死亡', '对枪击杀', '对枪死亡']),
  JSON.stringify(chart0.options));
check('默认点亮每队评分最高的一名选手，折线数量和选中的头像一致',
  JSON.stringify(chart0.selected) === JSON.stringify([...defaultSelected].sort((a, b) => a - b))
  && chart0.lines === defaultSelected.length && chart0.lines === chart0.selected.length
  && JSON.stringify(chart0.lineIds) === JSON.stringify(chart0.selected),
  JSON.stringify({ selected: chart0.selected, expected: defaultSelected, lines: chart0.lineIds }));
check('十名选手都有圆形头像按钮，选中折线颜色两两不同',
  chart0.players === nPlayers && chart0.avatars === nPlayers
  && chart0.avatarRadius === '50%'
  && new Set(chart0.allPlayerColors).size === nPlayers
  && new Set(chart0.colors).size === chart0.lines
  && JSON.stringify(chart0.colors) === JSON.stringify(chart0.selectedColors.map(hexToRgb)),
  JSON.stringify({ players: chart0.players, avatars: chart0.avatars, radius: chart0.avatarRadius,
    colors: chart0.colors, selected: chart0.selectedColors }));
check(`横轴每回合一个命中区（${nRounds}），有回合刻度，当前回放列高亮在第 1 回合`,
  chart0.hitCount === nRounds && chart0.xCount > 0
  && chart0.activeBands.length === 1 && chart0.activeBands[0] === 0
  && chart0.activeX.length === 1 && chart0.activeX[0] === '1',
  JSON.stringify({ x: chart0.xCount, hits: chart0.hitCount, bands: chart0.activeBands, activeX: chart0.activeX }));
check('纵轴从 0 起并按当前数值给整数刻度', Number(chart0.ticks[0]) === 0
  && chart0.ticks.length >= 2 && chart0.ticks.every((v) => /^\d+$/.test(v)),
chart0.ticks.join(','));
await screenshot(shotFor('_rounds'));

// 悬浮在第 8 回合：浮层列出每个已选选手在这一回合的真实数值。
const probeRound = Math.min(7, nRounds - 1);
const probePoint = await evaluate(`(() => {
  const r = document.querySelector('#stats-trad-chart .trend-hit[data-round-col="${probeRound}"]').getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
})()`);
await hoverAt(probePoint.x, probePoint.y);
const tip = await evaluate(`(() => {
  const t = document.querySelector('#stats-trad-chart .trend-tooltip');
  return {
    hidden: t.hidden,
    round: t.querySelector('.trend-tip-round')?.textContent.trim() || '',
    names: [...t.querySelectorAll('.trend-tip-name')].map((el) => el.textContent.trim()),
    values: [...t.querySelectorAll('.trend-tip-row strong')].map((el) => el.textContent.trim()),
    hoverBands: document.querySelectorAll('#stats-trad-chart .trend-round-bg.is-hover').length,
  };
})()`);
const probeExpected = [...defaultSelected].map((idx) => ({
  name: byIdx.get(Number(idx))?.name || `P${Number(idx) + 1}`,
  value: Number(stats.per_round[probeRound].kills[idx]) || 0,
})).sort((a, b) => b.value - a.value);
const probeGot = tip.names.map((name, i) => ({
  name, value: Number(tip.values[i].replace(/,/g, '')),
}));
check('悬浮某回合显示浮层 / 竖带，并按该回合数值从高到低列出已选选手真实值',
  tip.hidden === false && tip.round === `第 ${probeRound + 1} 回合` && tip.hoverBands === 1
  && JSON.stringify(probeGot) === JSON.stringify(probeExpected),
  JSON.stringify({ tip, expected: probeExpected }));
await screenshot(shotFor('_rounds_tooltip'));
await hoverAt(5, 5);
check('移出折线图后浮层收起', await evaluate(
  `document.querySelector('#stats-trad-chart .trend-tooltip').hidden`) === true);

// 多选：再点一个头像出现第三条线；再点一次同一个人隐藏。
const third = await evaluate(`(() => {
  const b = [...document.querySelectorAll('#stats-trad-chart .trend-player')]
    .find((x) => !x.classList.contains('selected'));
  const idx = Number(b.dataset.chartPlayer); b.click(); return idx;
})()`);
await waitFor(`document.querySelectorAll('#stats-trad-chart .trend-line').length === ${defaultSelected.length + 1}`);
const afterAdd = await evaluate(`(() => {
  const c = document.querySelector('#stats-trad-chart');
  const lines = [...c.querySelectorAll('.trend-line')];
  return { count: lines.length, hasThird: lines.some((l) => Number(l.dataset.playerIdx) === ${third}),
    pressed: c.querySelector('.trend-player[data-chart-player="${third}"]')?.getAttribute('aria-pressed'),
    colors: lines.map((l) => l.style.stroke),
    selectedCount: c.querySelectorAll('.trend-player.selected').length };
})()`);
check('点一个未选头像 → 新增一条同色折线，aria-pressed 变 true',
  afterAdd.count === defaultSelected.length + 1 && afterAdd.hasThird
  && afterAdd.pressed === 'true' && afterAdd.selectedCount === defaultSelected.length + 1
  && new Set(afterAdd.colors).size === afterAdd.count,
  JSON.stringify(afterAdd));
await click(`#stats-trad-chart .trend-player[data-chart-player="${third}"]`);
await waitFor(`document.querySelectorAll('#stats-trad-chart .trend-line').length === ${defaultSelected.length}`);
check('再点同一个头像 → 对应的线隐藏（恢复原来的条数）',
  await evaluate(`document.querySelectorAll('#stats-trad-chart .trend-line').length`) === defaultSelected.length);

// 清空 → 空态；单选手 → 纵轴只围绕他；再加一个高值选手 → 轴跟着放大。
await click('#stats-trad-chart [data-chart-clear]');
await waitFor(`document.querySelectorAll('#stats-trad-chart .trend-line').length === 0`);
const emptyState = await evaluate(`(() => { const c=document.querySelector('#stats-trad-chart'); return {
  emptyHidden: c.querySelector('.trend-empty').hidden, clearDisabled: c.querySelector('.trend-clear').disabled,
  ticks: [...c.querySelectorAll('.trend-ytick')].map((t) => t.textContent.trim()) }; })()`);
check('「清空选择」后没有折线，出现引导空态且清空按钮禁用',
  emptyState.emptyHidden === false && emptyState.clearDisabled === true, JSON.stringify(emptyState));
const topTick = async () => Number((await evaluate(
  `[...document.querySelectorAll('#stats-trad-chart .trend-ytick')].at(-1).textContent.trim()`)).replace(/,/g, ''));
const topAll = await topTick();
await click(`#stats-trad-chart .trend-player[data-chart-player="${lowKillsIdx}"]`);
await waitFor(`document.querySelectorAll('#stats-trad-chart .trend-line').length === 1`);
const topLow = await topTick();
const lowMax = maxKillsFor(lowKillsIdx);
const allMax = Math.max(...stats.players.map((p) => maxKillsFor(p.idx)));
check('只选一名低击杀选手时，纵轴自动缩小到他的范围（不再沿用全员范围）',
  topLow >= lowMax && topLow <= Math.max(lowMax * 2 + 2, lowMax + 2) && (lowMax < allMax ? topLow < topAll : topLow <= topAll),
  JSON.stringify({ topAll, topLow, lowMax, allMax }));
await click(`#stats-trad-chart .trend-player[data-chart-player="${highKillsIdx}"]`);
await waitFor(`document.querySelectorAll('#stats-trad-chart .trend-line').length === 2`);
const topHigh = await topTick();
check('再选一名高击杀选手 → 纵轴按两人的范围重新放大',
  topHigh >= Math.max(lowMax, maxKillsFor(highKillsIdx)) && topHigh > topLow,
  JSON.stringify({ topLow, topHigh, highMax: maxKillsFor(highKillsIdx) }));

// 指标分组切换：下拉框每次只列当前组的指标，换组时回到组内第一项。
await click('#stats-trad-chart .trend-group[data-stats-chart-group="damage"]');
await waitFor(`document.querySelector('#stats-trad-chart .trend-title-row h3')?.textContent.trim() === '造成伤害'`);
const groupSwap = await evaluate(`(() => { const c=document.querySelector('#stats-trad-chart'); return {
  group: c.querySelector('.trend-group.active')?.textContent.trim(),
  title: c.querySelector('h3')?.textContent.trim(),
  options: [...c.querySelectorAll('.trend-select option')].map((o) => o.textContent.trim()),
  lines: c.querySelectorAll('.trend-line').length }; })()`);
check('切到「伤害输出」：标题换成造成伤害，下拉框只列这组的三项，选手选择保留',
  groupSwap.group === '伤害输出' && groupSwap.title === '造成伤害'
  && JSON.stringify(groupSwap.options) === JSON.stringify(['造成伤害', '承受伤害', '净伤害'])
  && groupSwap.lines === 2, JSON.stringify(groupSwap));
await evaluate(`(() => { const s=document.querySelector('#stats-trad-chart .trend-select');
  s.value='damage_taken'; s.dispatchEvent(new Event('change', { bubbles: true })); })()`);
await waitFor(`document.querySelector('#stats-trad-chart h3')?.textContent.trim() === '承受伤害'`);
const damageTaken = await evaluate(`(() => { const c=document.querySelector('#stats-trad-chart'); return {
  title: c.querySelector('h3')?.textContent.trim(), value: c.querySelector('.trend-select')?.value,
  ticks: [...c.querySelectorAll('.trend-ytick')].map((t) => t.textContent.trim()) }; })()`);
check('换下拉框 → 同组换成「承受伤害」，Y 轴按伤害值重新取刻度（不再沿用击杀刻度）',
  damageTaken.title === '承受伤害' && damageTaken.value === 'damage_taken'
  && Number(damageTaken.ticks.at(-1)) > Number(chart0.ticks.at(-1)), JSON.stringify(damageTaken));
await click('#stats-trad-chart .trend-group[data-stats-chart-group="opening"]');
await waitFor(`document.querySelector('#stats-trad-chart .trend-title-row h3')?.textContent.trim() === '首杀'`);
const opening = await evaluate(`(() => { const c=document.querySelector('#stats-trad-chart'); return {
  title: c.querySelector('h3')?.textContent.trim(), options: c.querySelectorAll('.trend-select option').length,
  active: c.querySelector('.trend-group.active')?.textContent.trim() }; })()`);
check('切到「开局与细节」→ 组内第一项「首杀」，六个下拉选项',
  opening.title === '首杀' && opening.options === 6 && opening.active === '开局与细节', JSON.stringify(opening));

// 点击图上的回合一列 = 跳到回放那一回合，弹窗不关，高亮跟着换。
const jumpRound = Math.min(4, nRounds - 1);
await click(`#stats-trad-chart .trend-hit[data-round-col="${jumpRound}"]`);
const jumped = await waitFor(`document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round === '${jumpRound}'`);
await sleep(250);
const follow = await evaluate(`(() => { const c=document.querySelector('#stats-trad-chart'); return {
  open: !document.getElementById('stats-modal').classList.contains('hidden'),
  round: document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round,
  bands: [...c.querySelectorAll('.trend-round-bg.active')].map((r) => Number(r.dataset.roundCol)),
  activeX: [...c.querySelectorAll('.trend-x.active text')].map((t) => t.textContent.trim()),
  hits: c.querySelectorAll('.trend-hit.active').length }; })()`);
check('点图上的回合 → 回放跳到那一回合、弹窗不关、高亮列同步换过去',
  jumped && follow.open && follow.round === String(jumpRound)
  && JSON.stringify(follow.bands) === JSON.stringify([jumpRound])
  && follow.activeX.length === 1 && follow.activeX[0] === String(jumpRound + 1),
  JSON.stringify(follow));

// ── 经济 ────────────────────────────────────────────────────────────────────
await click('.stats-subtab[data-stats-view="economy"]');
const econShown = await waitFor(`!!document.querySelector('#stats-econ-chart .trend-chart')`);
check('切到「经济」出现选手装备折线图', econShown);
await sleep(250);
await screenshot(shotFor('_economy'));
await evaluate(`document.getElementById('stats-econ-chart').scrollIntoView({ block: 'start' })`);
await sleep(200);
await screenshot(shotFor('_economy_players'));
await evaluate(`document.getElementById('stats-body').scrollTop = 0`);

const economy = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const c = document.getElementById('stats-econ-chart');
  const rounds = [...body.querySelectorAll('.econ-round')];
  const cards = [...body.querySelectorAll('.econ-team-card')];
  return {
    tables: body.querySelectorAll('table').length,
    cards: cards.length,
    chips: cards.map((x) => x.querySelectorAll('.econ-type-chip').length),
    chipCounts: cards.map((x) => [...x.querySelectorAll('.econ-type-chip b')].map((b) => Number(b.textContent))),
    bars: rounds.map((r) => r.querySelectorAll('.econ-bar').length),
    rounds: rounds.length,
    lastActive: body.querySelector('.econ-round.active')?.dataset.roundCol,
    chart: !!c?.querySelector('.trend-chart'),
    groups: c?.querySelectorAll('.trend-group').length,
    title: c?.querySelector('h3')?.textContent.trim(),
    options: [...(c?.querySelectorAll('.trend-select option') || [])].map((o) => o.textContent.trim()),
    ticks: [...(c?.querySelectorAll('.trend-ytick') || [])].map((t) => t.textContent.trim()),
    lines: c?.querySelectorAll('.trend-line').length,
    selected: [...(c?.querySelectorAll('.trend-player.selected') || [])].map((b) => Number(b.dataset.chartPlayer)),
    legends: body.querySelectorAll('.econ-team-legend-item').length,
    oldDetail: !!document.getElementById('stats-economy-round'),
    hasRule: body.textContent.includes('队伍开局人均装备价值'),
  };
})()`);
check('经济没有表格：两队五档分类卡 + 经济柱状图 + 选手装备折线',
  economy.tables === 0 && economy.cards === 2
  && economy.chips.every((n) => n === 5)
  && economy.chipCounts.every((counts) => counts.reduce((a, b) => a + b, 0) === nRounds)
  && economy.legends === 2 && economy.hasRule && economy.oldDetail === false,
  JSON.stringify(economy));
check(`经济柱状图仍是 ${nRounds} 列、每列两队各一根柱；点击高亮跟着回放回合`,
  economy.rounds === nRounds && economy.bars.every((n) => n === 2)
  && Number(economy.lastActive) === jumpRound, JSON.stringify({ rounds: economy.rounds, bars: economy.bars.slice(0, 4), lastActive: economy.lastActive }));
check('选手装备折线：两项指标（个人装备价值 / 相对队内均值）、美元 Y 轴和沿用上一步的选手',
  economy.chart && economy.groups === 0
  && economy.title === '个人装备价值'
  && JSON.stringify(economy.options) === JSON.stringify(['个人装备价值', '相对队内均值'])
  && economy.ticks.every((v) => v.includes('$')) && economy.lines === 2,
  JSON.stringify(economy));

// 经济折线用同一个浮层：第 3 回合选中选手的装备价值不同，必须高的行在上，和折线高低一致。
const econTipRound = Math.min(2, nRounds - 1);
const econValues = new Map();
for (const team of stats.economy.rounds[econTipRound].teams) {
  for (const p of team.players) econValues.set(Number(p.idx), Number(p.value));
}
const econTipExpected = economy.selected.map((idx) => ({
  name: byIdx.get(Number(idx))?.name || `P${Number(idx) + 1}`,
  value: econValues.get(Number(idx)),
})).sort((a, b) => b.value - a.value);
const econTip = await evaluate(`(() => {
  const c = document.querySelector('#stats-econ-chart');
  const hit = c.querySelector('.trend-hit[data-round-col="${econTipRound}"]');
  const r = hit.getBoundingClientRect();
  hit.dispatchEvent(new PointerEvent('pointermove', {
    bubbles: true, clientX: r.left + r.width / 2, clientY: r.top + Math.min(60, r.height / 2),
  }));
  const t = c.querySelector('.trend-tooltip');
  return {
    hidden: t.hidden,
    names: [...t.querySelectorAll('.trend-tip-name')].map((el) => el.textContent.trim()),
    values: [...t.querySelectorAll('.trend-tip-row strong')].map((el) => el.textContent.trim()),
  };
})()`);
const econTipGot = econTip.names.map((name, i) => ({
  name, value: Number(econTip.values[i].replace(/[$,]/g, '')),
}));
check('经济装备价值悬浮也按该回合数值从高到低排列，与折线高低一致',
  econTip.hidden === false && econTipExpected.length >= 2
  && JSON.stringify(econTipGot) === JSON.stringify(econTipExpected),
  JSON.stringify({ tip: econTip, expected: econTipExpected }));
await evaluate(`document.getElementById('stats-econ-chart').scrollIntoView({ block: 'start' })`);
await sleep(200);
await screenshot(shotFor('_economy_tooltip'));
await evaluate(`document.getElementById('stats-body').scrollTop = 0`);

await evaluate(`(() => { const s=document.querySelector('#stats-econ-chart .trend-select');
  s.value='delta_avg'; s.dispatchEvent(new Event('change', { bubbles: true })); })()`);
await waitFor(`document.querySelector('#stats-econ-chart h3')?.textContent.trim() === '相对队内均值'`);
const econDelta = await evaluate(`(() => { const c=document.querySelector('#stats-econ-chart'); return {
  title: c.querySelector('h3')?.textContent.trim(), value: c.querySelector('.trend-select')?.value,
  ticks: [...c.querySelectorAll('.trend-ytick')].map((t) => t.textContent.trim()) }; })()`);
check('经济下拉换成「相对队内均值」→ 标题 / 选项 / Y 轴（可能出现负值）一起变',
  econDelta.title === '相对队内均值' && econDelta.value === 'delta_avg'
  && econDelta.ticks.some((v) => v.startsWith('-') || v.startsWith('−') || v.startsWith('$-') || v.startsWith('−$')),
  JSON.stringify(econDelta));

// 点经济时间线的一列 = 与折线命中区同一个「跳回放」动作。
const econJump = nRounds > 2 ? 2 : 0;
await click(`#stats-body .econ-round[data-round-col="${econJump}"]`);
const econJumped = await waitFor(`document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round === '${econJump}'`);
await sleep(250);
check('点经济柱状图的一列 → 跳回放 + 弹窗不关 + 高亮换到那一列',
  econJumped && await evaluate(`!document.getElementById('stats-modal').classList.contains('hidden')
    && Number(document.querySelector('.econ-round.active')?.dataset.roundCol) === ${econJump}
    && document.querySelector('.stats-subtab.active')?.dataset.statsView === 'economy'`));

// ── 对位：行选手击杀 : 列选手击杀（全部 / 首杀 / AWP）────────────────────────
const matchupRosters = stats.teams.map((team) => [...team.players]
  .map((i) => byIdx.get(Number(i)))
  .filter(Boolean)
  .sort((a, b) => Number(b.kills) - Number(a.kills)
    || Number(b.adr) - Number(a.adr) || Number(a.idx) - Number(b.idx)));
const expectedMatchup = (mode) => {
  const grid = stats.matchups[mode];
  return matchupRosters[0].flatMap((r) => matchupRosters[1].map((c) => ({
    row: Number(r.idx), col: Number(c.idx),
    kill: Number(grid[r.idx]?.[c.idx]) || 0,
    death: Number(grid[c.idx]?.[r.idx]) || 0,
  })));
};
const readMatchupUi = () => evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const table = body.querySelector('.stats-matchup-table');
  if (!table) return null;
  const norm = (s) => String(s || '').replace(/\\s+/g, ' ').trim();
  return {
    activeTab: norm(document.querySelector('.stats-subtab.active')?.textContent),
    title: norm(body.querySelector('.stats-matchups-block .section-title')?.textContent),
    modes: [...body.querySelectorAll('.matchup-mode')].map((b) => ({
      text: norm(b.textContent), pressed: b.getAttribute('aria-pressed'),
      active: b.classList.contains('active'),
    })),
    rowIds: [...table.querySelectorAll('tbody th.matchup-player-row')]
      .map((th) => Number(th.dataset.matchupRow)),
    colIds: [...table.querySelectorAll('thead th.matchup-player-col')]
      .map((th) => Number(th.dataset.matchupCol)),
    rowNames: [...table.querySelectorAll('tbody th.matchup-player-row .matchup-player-name')]
      .map((el) => norm(el.textContent)),
    colNames: [...table.querySelectorAll('thead th.matchup-player-col .matchup-player-name')]
      .map((el) => norm(el.textContent)),
    cells: [...table.querySelectorAll('tbody td.matchup-cell')].map((td) => {
      return {
        row: Number(td.dataset.matchupRow), col: Number(td.dataset.matchupCol),
        kill: Number(td.querySelector('.matchup-kill')?.textContent),
        death: Number(td.querySelector('.matchup-death')?.textContent),
        title: norm(td.title), aria: norm(td.getAttribute('aria-label')),
      };
    }),
    modeGroupLabel: body.querySelector('.matchup-modes')?.getAttribute('aria-label') || '',
    axis: [...body.querySelectorAll('.matchup-axis-team .matchup-axis-name')]
      .map((el) => norm(el.textContent)),
    legend: [...body.querySelectorAll('.matchup-legend-item')].map((el) => norm(el.textContent)),
    caption: norm(table.querySelector('caption')?.textContent),
    note: norm(body.querySelector('.stats-matchup-note')?.textContent),
    tables: body.querySelectorAll('table').length,
    avatars: table.querySelectorAll('.stats-matchup-avatar').length,
    rowClasses: [...table.querySelectorAll('tbody th.matchup-player-row')]
      .map((th) => th.className),
  };
})()`);

await click('.stats-subtab[data-stats-view="matchups"]');
const matchupsShown = await waitFor(`!!document.querySelector('#stats-body .stats-matchup-table')`);
check('切到「对位」渲染出 5×5 击杀矩阵', matchupsShown);
await sleep(250);
await evaluate(`document.getElementById('stats-body').scrollTop = 0`);
await screenshot(shotFor('_matchups_all'));
const matchupAllUi = await readMatchupUi();
const allCells = expectedMatchup('all');
check('对位表按分数排序：行为队 A、列为队 B，5×5 共 25 格，都有头像和可访问名称',
  matchupAllUi?.activeTab === '对位'
  && matchupAllUi.tables === 1 && matchupAllUi.modeGroupLabel === '对位类型'
  && JSON.stringify(matchupAllUi.rowIds) === JSON.stringify(matchupRosters[0].map((p) => Number(p.idx)))
  && JSON.stringify(matchupAllUi.colIds) === JSON.stringify(matchupRosters[1].map((p) => Number(p.idx)))
  && JSON.stringify(matchupAllUi.rowNames) === JSON.stringify(matchupRosters[0].map((p) => p.name))
  && JSON.stringify(matchupAllUi.colNames) === JSON.stringify(matchupRosters[1].map((p) => p.name))
  && matchupAllUi.cells.length === 25 && matchupAllUi.avatars === nPlayers
  && matchupAllUi.cells.every((c) => c.title && c.aria === c.title && c.title.includes(' 对 ')),
  JSON.stringify({ ui: matchupAllUi, rosterIds: matchupRosters.map((r) => r.map((p) => p.idx)) }));
check('对位页的标题、视角、图例和两列表头一眼能读：行方击杀 / 列方击杀',
  matchupAllUi?.title.startsWith('击杀对位') && matchupAllUi.title.includes('全场所有对枪击杀')
  && JSON.stringify(matchupAllUi.axis) === JSON.stringify(libraryTeamNames)
  && JSON.stringify(matchupAllUi.legend) === JSON.stringify(['行方击杀', '列方击杀'])
  && matchupAllUi.caption.includes('每格为行方击杀 : 列方击杀')
  && matchupAllUi.note.includes('只统计敌人在回合内的对枪击杀'),
  JSON.stringify({ title: matchupAllUi?.title, legend: matchupAllUi?.legend, note: matchupAllUi?.note }));
check('默认「全部击杀」：25 格的 击杀 : 死亡 与 API 的 matchups.all 逐格一致',
  JSON.stringify(matchupAllUi?.modes) === JSON.stringify([
    { text: '全部击杀', pressed: 'true', active: true },
    { text: '首杀', pressed: 'false', active: false },
    { text: 'AWP 击杀', pressed: 'false', active: false },
  ])
  && JSON.stringify(matchupAllUi.cells.map(({ row, col, kill, death }) => ({ row, col, kill, death })))
    === JSON.stringify(allCells),
  JSON.stringify({ modes: matchupAllUi?.modes, cells: matchupAllUi?.cells?.slice(0, 2), expected: allCells.slice(0, 2) }));

await click('.matchup-mode[data-matchup-mode="first"]');
const firstModeOn = await waitFor(`document.querySelector('.matchup-mode[data-matchup-mode="first"]')?.getAttribute('aria-pressed') === 'true'`);
await sleep(150);
const matchupFirstUi = await readMatchupUi();
check('切到「首杀」：不请求新接口，25 格换成每个回合第一场对枪的计数',
  firstModeOn && matchupFirstUi?.modes.find((m) => m.text === '首杀')?.active
  && JSON.stringify(matchupFirstUi?.cells.map(({ row, col, kill, death }) => ({ row, col, kill, death })))
    === JSON.stringify(expectedMatchup('first'))
  && matchupFirstUi.note.includes('每回合第一个对枪击杀')
  && matchupFirstUi.note.includes('每回合最多记一次')
  && matchupFirstUi.title.includes('每回合第一场对枪'),
  JSON.stringify({ modes: matchupFirstUi?.modes, note: matchupFirstUi?.note }));
await screenshot(shotFor('_matchups_first'));

await click('.matchup-mode[data-matchup-mode="awp"]');
const awpModeOn = await waitFor(`document.querySelector('.matchup-mode[data-matchup-mode="awp"]')?.getAttribute('aria-pressed') === 'true'`);
await sleep(150);
const matchupAwpUi = await readMatchupUi();
check('切到「AWP 击杀」：按击杀者武器筛出的 25 格和 API 的 matchups.awp 一致',
  awpModeOn && stats.matchups.awp_ok === true
  && matchupAwpUi?.modes.find((m) => m.text === 'AWP 击杀')?.active
  && JSON.stringify(matchupAwpUi?.cells.map(({ row, col, kill, death }) => ({ row, col, kill, death })))
    === JSON.stringify(expectedMatchup('awp'))
  && matchupAwpUi.title.includes('击杀武器为 AWP 的对枪')
  && matchupAwpUi.note.includes('按击杀者的武器识别 AWP')
  && matchupAwpUi.note.includes('不要求受害者持狙'),
  JSON.stringify({ modes: matchupAwpUi?.modes, note: matchupAwpUi?.note }));
await screenshot(shotFor('_matchups_awp'));
await click('.matchup-mode[data-matchup-mode="all"]');
await waitFor(`document.querySelector('.matchup-mode[data-matchup-mode="all"]')?.getAttribute('aria-pressed') === 'true'`);

// ── 整场汇总 ───────────────────────────────────────────────────────────────
await click('.stats-subtab[data-stats-view="duels"]');
await waitFor(`!!document.querySelector('#stats-body .stats-summary-full')`);
await sleep(200);
await evaluate(`document.getElementById('stats-body').scrollTop = 0`);
await screenshot(shotFor('_summary'));
const summaryUi = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const table = body.querySelector('.stats-summary-full');
  const row = table.querySelector('tbody tr:not(.team-row)');
  return {
    active: document.querySelector('.stats-subtab.active')?.textContent.trim(),
    tables: body.querySelectorAll('table').length,
    heads: [...table.querySelectorAll('thead th')].map((th) => th.textContent.replace('?', '').trim()),
    rows: table.querySelectorAll('tbody tr:not(.team-row)').length,
    cells: row ? row.querySelectorAll('td').length : 0,
    firstName: row?.querySelector('.pname')?.textContent.trim() || '',
    expanded: body.querySelector('[data-stats-summary-toggle]')?.getAttribute('aria-expanded'),
    hasTip: table.querySelectorAll('th.has-tip').length,
    hasTeamHeaders: table.querySelectorAll('tbody tr.team-row').length,
  };
})()`);
check('「整场汇总」只有一张表；核心 13 列、每队一行组头、每名选手一行',
  summaryUi.active === '整场汇总' && summaryUi.tables === 1
  && JSON.stringify(summaryUi.heads) === JSON.stringify(
    ['选手', 'K', 'D', 'A', '+/-', 'K/D', 'ADR', 'KPR', 'KAST%', '评分', '爆头率', '伤害', '承伤'])
  && summaryUi.rows === nPlayers && summaryUi.cells === 13 && summaryUi.hasTeamHeaders === 2,
  JSON.stringify(summaryUi));
check('汇总表头保留口径解释标记', summaryUi.hasTip >= 2, String(summaryUi.hasTip));

const tipHit = await evaluate(`(() => {
  const th = document.querySelector('#stats-body .stats-summary-full th.has-tip');
  const r = th.getBoundingClientRect();
  th.dispatchEvent(new MouseEvent('mouseover', { bubbles: true, clientX: r.left + 3, clientY: r.top + 3 }));
  const box = document.querySelector('.stat-tip');
  return box ? { show: box.classList.contains('show'), len: box.textContent.length } : null;
})()`);
check('悬停汇总表头弹出口径浮层', !!tipHit && tipHit.show === true && tipHit.len > 20,
  JSON.stringify(tipHit));
await evaluate(`document.dispatchEvent(new MouseEvent('click', { bubbles: true }))`);

await click('[data-stats-summary-toggle]');
await waitFor(`document.querySelectorAll('.stats-summary-full thead th').length === 22`);
await sleep(150);
await evaluate(`document.getElementById('stats-body').scrollTop = 0`);
await screenshot(shotFor('_summary_expanded'));
const expanded = await evaluate(`(() => {
  const body = document.getElementById('stats-body');
  const table = body.querySelector('.stats-summary-full');
  const row = table.querySelector('tbody tr:not(.team-row)');
  return {
    heads: [...table.querySelectorAll('thead th')].map((th) => th.textContent.replace('?', '').trim()),
    cells: row?.querySelectorAll('td').length,
    expanded: body.querySelector('[data-stats-summary-toggle]')?.getAttribute('aria-expanded'),
    rows: table.querySelectorAll('tbody tr:not(.team-row)').length,
    scrollable: table.parentElement.scrollWidth >= table.parentElement.clientWidth,
  };
})()`);
check('点「展开进阶指标」→ 22 列 / 每行 22 格，九列对枪细节补齐',
  expanded.expanded === 'true' && expanded.heads.length === 22 && expanded.cells === 22
  && expanded.rows === nPlayers
  && expanded.heads.slice(-9).join(',') === '首杀,首死,先手开枪,侧背身击杀,侧背身被击杀,穿烟击杀,多杀,残局胜率,补枪率',
  JSON.stringify(expanded.heads));
check('展开后的宽表在自己的容器里横向滚动，不把弹窗撑破', expanded.scrollable === true);
await click('[data-stats-summary-toggle]');
await waitFor(`document.querySelectorAll('.stats-summary-full thead th').length === 13`);
check('收起进阶指标后回到 13 列', await evaluate(
  `document.querySelectorAll('.stats-summary-full thead th').length`) === 13);

// ── AI 页签 ─────────────────────────────────────────────────────────────────
await evaluate(`document.querySelector('.stats-tab[data-tab="ai"]').click()`);
let aiState = null;
for (let i = 0; i < 80 && !aiState; i++) {
  await sleep(250);
  aiState = await evaluate(`(() => {
    const tab = document.querySelector('.stats-tab[data-tab="ai"]');
    if (!tab || !tab.classList.contains('active')) return null;
    return {
      hidden: document.getElementById('stats-subtabs').hidden,
      progress: !!document.getElementById('stats-progress-fill'),
      loaded: !!document.querySelector('#stats-body .stats-ai') && !!document.querySelector('#stats-ai-chart .trend-chart'),
    };
  })()`).catch(() => null);
}
check('点 AI 页签 → 有进度条，或者直接出图 + 汇总', !!aiState && (aiState.progress || aiState.loaded));
check('AI 页签下隐藏传统数据的二级视图导航', aiState?.hidden === true);

if (aiState?.loaded) {
  await sleep(300);
  await screenshot(shotFor('_ai'));
  const aiStats = await (await fetch(`${BASE}/api/ai/stats`)).json();
  const aiByIdx = new Map((aiStats.players || []).map((p) => [Number(p.idx), p]));
  const aiUi = await evaluate(`(() => {
    const body = document.getElementById('stats-body');
    const c = document.getElementById('stats-ai-chart');
    const tables = [...body.querySelectorAll('table')];
    return {
      tables: tables.length,
      summaryTable: tables.filter((t) => t.classList.contains('stats-ai')).length,
      groups: [...c.querySelectorAll('.trend-group')].map((b) => b.textContent.trim()),
      title: c.querySelector('h3')?.textContent.trim(),
      options: [...c.querySelectorAll('.trend-select option')].map((o) => o.textContent.trim()),
      lines: c.querySelectorAll('.trend-line').length,
      players: c.querySelectorAll('.trend-player').length,
      ticks: [...c.querySelectorAll('.trend-ytick')].map((t) => t.textContent.trim()),
      context: document.querySelector('.ai-kills-context')?.textContent.replace(/\\s+/g, ' ').trim() || '',
      cards: body.querySelectorAll('.ai-kill-card').length,
      killTable: !!body.querySelector('.stats-kills'),
      killTitle: (() => {
        const el = document.querySelector('.stats-ai-kills-block .section-title');
        return el ? el.textContent.replace(/\\s+/g, ' ').trim() : '';
      })(),
      contribRows: body.querySelectorAll('.ai-kill-contrib-row').length,
      contribAvatars: body.querySelectorAll('.ai-kill-contrib-row .stats-avatar').length,
      contribIds: [...body.querySelectorAll('.ai-kill-contrib-id')].map((el) => el.textContent.trim()),
      contribValues: [...body.querySelectorAll('.ai-kill-contrib-value')].map((el) => el.textContent.trim()),
      difficulties: [...body.querySelectorAll('.ai-kill-difficulty b')].map((el) => el.textContent.trim()),
      victimRowsLast: [...body.querySelectorAll('.ai-kill-card')].every((card) => {
        const rows = [...card.querySelectorAll('.ai-kill-contrib-row')];
        return rows.length > 0 && rows[rows.length - 1].classList.contains('is-victim');
      }),
      killerRoles: [...body.querySelectorAll('.ai-kill-contrib-role')].filter((el) => el.textContent.trim() === '击杀者').length,
      victimRoles: [...body.querySelectorAll('.ai-kill-contrib-role')].filter((el) => el.textContent.trim() === '受害者').length,
    };
  })()`);
  check('AI 回合走势：影响力 / 站位判断两组，五项指标，沿用选手状态，Y 轴用百分数',
    JSON.stringify(aiUi.groups) === JSON.stringify(['影响力', '站位判断'])
    && aiUi.options.length === 3 && aiUi.lines === 2 && aiUi.players === nPlayers
    && aiUi.ticks.every((v) => v.includes('%')), JSON.stringify(aiUi));
  check('AI 只保留一张整场汇总表；逐回合 kills 用非表格卡片，跟着当前回放回合',
    aiUi.tables === 1 && aiUi.summaryTable === 1 && aiUi.killTable === false
    && aiUi.context.includes(`第 ${econJump + 1} 回合`)
    && (aiUi.cards > 0 || await evaluate(`!!document.querySelector('#stats-ai-round-kills .stats-empty')`) === true),
    JSON.stringify({ tables: aiUi.tables, context: aiUi.context, cards: aiUi.cards }));

  const aiRoundKills = (aiStats.kills || [])[econJump] || [];
  const aiRoundContribs = aiRoundKills.flatMap((k) => k.contributions || []);
  const aiExpectedValues = aiRoundContribs.map((c) => fmtContribution(Number(c.contribution))).sort();
  const aiExpectedDifficulty = aiRoundKills.map((k) => {
    const v = Number(k.p);
    if (k.p == null || !Number.isFinite(v)) return '—';
    const pct = v * 100;
    return pct > 0 && pct < 1 ? '<1%' : `${Math.round(pct)}%`;
  });
  const aiKillsHaveContribs = aiRoundKills.length > 0 && aiRoundKills.every((k) => {
    const cs = k.contributions;
    const victim = Array.isArray(cs) ? cs.find((c) => c.role === 'victim') : null;
    const damagers = Array.isArray(cs) ? cs.filter((c) => c.role === 'damager') : [];
    return Array.isArray(cs) && cs.length >= 2 && victim && damagers.length >= 1
      && Number.isFinite(Number(k.win_swing)) && Number.isFinite(Number(k.damage_total))
      && Math.abs(cs.reduce((sum, c) => sum + Number(c.contribution), 0)) < 2e-5
      && Math.abs(Number(victim.contribution) + Number(k.win_swing)) < 2e-5
      && (Number(k.damage_total) <= 0 || damagers.every((c) =>
        Math.abs(Number(c.contribution) - Number(k.win_swing) * Number(c.damage) / Number(k.damage_total)) < 2e-4));
  });
  const aiAnyUncappedDamage = (aiStats.kills || []).some((ks) =>
    Array.isArray(ks) && ks.some((k) => Number(k.damage_total) > 100));
  check('AI「本回合击杀」：载荷里每次击杀都有难度、胜率变化 d 和逐人贡献',
    aiKillsHaveContribs, JSON.stringify({ round: econJump, kills: aiRoundKills.slice(0, 1) }));
  check('回合影响力的逐击杀贡献保持零和，并按原始伤害分摊（样本里有 x > 100）',
    aiKillsHaveContribs && aiAnyUncappedDamage,
    JSON.stringify({ checkZero: aiKillsHaveContribs, sampleHasOver100: aiAnyUncappedDamage }));
  check('AI「本回合击杀」：标题已改，卡片数 / 难度 / 贡献行和载荷一致',
    aiUi.killTitle.startsWith('本回合击杀') && aiUi.killTitle.includes('只统计 CT 与 T 之间的击杀')
    && aiUi.cards === aiRoundKills.length
    && JSON.stringify(aiUi.difficulties) === JSON.stringify(aiExpectedDifficulty)
    && aiUi.contribRows === aiRoundContribs.length
    && aiUi.victimRowsLast === true,
    JSON.stringify({ title: aiUi.killTitle, cards: aiUi.cards, kills: aiRoundKills.length, contribRows: aiUi.contribRows, expected: aiRoundContribs.length }));
  check('AI「本回合击杀」：每条贡献都显示头像、ID 和两位小数的带符号贡献',
    aiUi.contribAvatars === aiRoundContribs.length
    && aiUi.contribIds.length === aiRoundContribs.length
    && aiUi.contribIds.every((s) => s.length > 0)
    && JSON.stringify(aiUi.contribValues.slice().sort()) === JSON.stringify(aiExpectedValues)
    && aiUi.killerRoles === aiRoundKills.length && aiUi.victimRoles === aiRoundKills.length,
    JSON.stringify({ rows: aiUi.contribRows, avatars: aiUi.contribAvatars, ids: aiUi.contribIds, values: aiUi.contribValues }));

  if (aiUi.cards > 0) {
    await evaluate(`document.querySelector('.stats-ai-kills-block').scrollIntoView({ block: 'start' })`);
    await sleep(250);
    await screenshot(shotFor('_ai_round_kills'));
    await evaluate(`document.getElementById('stats-body').scrollTop = 0`);
    await sleep(150);
  }

  const aiWinSwings = (aiStats.kills || []).flatMap((ks) =>
    (ks || []).map((k) => Number(k.win_swing)));
  let aiClampRound = -1;
  let aiClampKills = 0;
  for (const [ri, ks] of (aiStats.kills || []).entries()) {
    if (!Array.isArray(ks) || !ks.some((k) => Number(k.win_swing) === 0)) continue;
    if (ks.length > aiClampKills) { aiClampRound = ri; aiClampKills = ks.length; }
  }
  check('AI 回合影响力：d = max(0, Δ) 后整个载荷没有负的 win_swing，且留有截断到 0 的样本',
    aiWinSwings.length > 0 && aiWinSwings.every((v) => Number.isFinite(v) && v >= 0)
    && aiWinSwings.some((v) => v === 0),
    JSON.stringify({ count: aiWinSwings.length, negative: aiWinSwings.filter((v) => v < 0).length }));
  if (aiClampRound >= 0) {
    const clamped = aiStats.kills[aiClampRound]
      .map((k, i) => ({ i, k }))
      .filter(({ k }) => Number(k.win_swing) === 0);
    await click(`#stats-ai-chart .trend-hit[data-round-col="${aiClampRound}"]`);
    const clampJumped = await waitFor(`document.querySelector('.ai-kills-context')?.textContent.includes('第 ${aiClampRound + 1} 回合')`);
    await sleep(200);
    const clampUi = await evaluate(`(() => {
      const want = ${JSON.stringify(clamped.map(({ i }) => i))};
      const cards = [...document.querySelectorAll('.ai-kill-card')];
      return want.map((i) => {
        const card = cards[i];
        if (!card) return null;
        return {
          winSwing: card.querySelector('.ai-kill-facts span:last-child b')?.textContent.trim() || '',
          values: [...card.querySelectorAll('.ai-kill-contrib-value')].map((el) => el.textContent.trim()),
        };
      });
    })()`);
    const clampOk = clampJumped && clamped.every(({ k }, j) => {
      const got = clampUi[j];
      return got && got.winSwing === '0.00%'
        && got.values.length === (k.contributions || []).length
        && got.values.every((v) => v === '0.00%');
    });
    check('d 与 0 取 max 后，截断击杀的卡片显示胜率变化 0.00%、所有人贡献 0.00%（不再出现负值）',
      clampOk, JSON.stringify({ round: aiClampRound + 1, clamped: clamped.map(({ i }) => i), got: clampUi }));
    if (clampJumped) {
      await evaluate(`document.querySelectorAll('.ai-kill-card')[${clamped[0].i}].scrollIntoView({ block: 'center' })`);
      await sleep(200);
      await screenshot(shotFor('_ai_round_kills_clamped'));
      await evaluate(`document.getElementById('stats-body').scrollTop = 0`);
      await sleep(100);
    }
  }

  // AI 的“平均值”在分母为 0 的回合没有统计意义：平均击杀影响力（无击杀）、
  // 对枪评分（无击杀 / 被击杀）在这张图上明确按 0% 落点，不能缺一段或显示 —。
  const aiSelected = await evaluate(`[...document.querySelectorAll('#stats-ai-chart .trend-player.selected')]
    .map((b) => Number(b.dataset.chartPlayer))`);
  const switchAiMetric = async (id, title) => {
    await evaluate(`(() => { const s = document.querySelector('#stats-ai-chart .trend-select');
      s.value = ${JSON.stringify(id)}; s.dispatchEvent(new Event('change', { bubbles: true })); })()`);
    return waitFor(`document.querySelector('#stats-ai-chart h3')?.textContent.trim() === ${JSON.stringify(title)}`);
  };
  const aiDots = () => evaluate(`document.querySelectorAll('#stats-ai-chart .trend-dot').length`);
  const aiDotsExpected = (metricId, countKey) => aiSelected.reduce((n, idx) => {
    const rows = (aiByIdx.get(Number(idx))?.per_round || []).slice(0, nRounds);
    return n + rows.filter((r) => r && (Number.isFinite(r[metricId]) || Number(r[countKey]) === 0)).length;
  }, 0);
  const aiDotsFinite = (metricId) => aiSelected.reduce((n, idx) => {
    const rows = (aiByIdx.get(Number(idx))?.per_round || []).slice(0, nRounds);
    return n + rows.filter((r) => r && Number.isFinite(r[metricId])).length;
  }, 0);
  const aiZeroProbe = (metricId, countKey) => {
    for (const idx of aiSelected) {
      const row = aiByIdx.get(Number(idx));
      const ri = (row?.per_round || []).findIndex((r) => r && Number(r[countKey]) === 0);
      if (ri >= 0) {
        return { idx, ri, name: byIdx.get(Number(idx))?.name || row.name || `P${Number(idx) + 1}` };
      }
    }
    return null;
  };
  const aiTipAt = (ri) => evaluate(`(() => {
    const c = document.querySelector('#stats-ai-chart');
    const hit = c.querySelector('.trend-hit[data-round-col="${ri}"]');
    if (!hit) return null;
    const r = hit.getBoundingClientRect();
    hit.dispatchEvent(new PointerEvent('pointermove', {
      bubbles: true, clientX: r.left + r.width / 2, clientY: r.top + Math.min(60, r.height / 2),
    }));
    const tip = c.querySelector('.trend-tooltip');
    return {
      hidden: tip.hidden,
      names: [...tip.querySelectorAll('.trend-tip-name')].map((el) => el.textContent.trim()),
      values: [...tip.querySelectorAll('.trend-tip-row strong')].map((el) => el.textContent.trim()),
    };
  })()`);
  const aiTipValue = (tip, name) => {
    const i = tip ? tip.names.indexOf(name) : -1;
    return i >= 0 ? tip.values[i] : null;
  };

  const killProbe = aiZeroProbe('kill_impact', 'kill_n');
  const killSwitched = await switchAiMetric('kill_impact', '平均击杀影响力');
  const killDots = await aiDots();
  const killDotsExpected = aiDotsExpected('kill_impact', 'kill_n');
  const killDotsFinite = aiDotsFinite('kill_impact');
  const killTip = killProbe ? await aiTipAt(killProbe.ri) : null;
  check('AI 平均击杀影响力：无击杀回合按 0% 落点，不再断线或显示 —',
    killSwitched && !!killProbe && killDots === killDotsExpected
    && killDots > killDotsFinite && killDots === aiSelected.length * nRounds,
    JSON.stringify({ selected: aiSelected, probe: killProbe, dots: killDots, expected: killDotsExpected, before: killDotsFinite }));
  check('AI 平均击杀影响力悬浮：无击杀回合该选手是 0.0%',
    !!killProbe && killTip?.hidden === false
    && aiTipValue(killTip, killProbe.name) === '0.0%',
    JSON.stringify({ probe: killProbe, tip: killTip }));
  await screenshot(shotFor('_ai_zero_kill'));

  const duelProbe = aiZeroProbe('duel_score', 'duel_n');
  const duelSwitched = await switchAiMetric('duel_score', '对枪评分');
  const duelDots = await aiDots();
  const duelDotsExpected = aiDotsExpected('duel_score', 'duel_n');
  const duelDotsFinite = aiDotsFinite('duel_score');
  const duelTip = duelProbe ? await aiTipAt(duelProbe.ri) : null;
  check('AI 对枪评分：无击杀 / 被击杀回合按 0% 落点，不再断线或显示 —',
    duelSwitched && !!duelProbe && duelDots === duelDotsExpected
    && duelDots > duelDotsFinite && duelDots === aiSelected.length * nRounds,
    JSON.stringify({ selected: aiSelected, probe: duelProbe, dots: duelDots, expected: duelDotsExpected, before: duelDotsFinite }));
  check('AI 对枪评分悬浮：无击杀 / 被击杀回合该选手是 0.0%',
    !!duelProbe && duelTip?.hidden === false
    && aiTipValue(duelTip, duelProbe.name) === '0.0%',
    JSON.stringify({ probe: duelProbe, tip: duelTip }));
  await screenshot(shotFor('_ai_zero_duel'));

  // 在 AI 折线图上再点一个回合：折线和下方逐击杀卡一起换。
  const aiTarget = (econJump + 1) % nRounds;
  await click(`#stats-ai-chart .trend-hit[data-round-col="${aiTarget}"]`);
  // 回合按钮在 setRound 一开始就变 true，但 AI 逐击杀卡片要等异步换回合完成；
  // 这里等两者都到，才不会被慢一点点的缓存读取闪一下（曾在本机偶发 FAIL）。
  const aiJumped = await waitFor(`document.querySelector('#round-grid .round-btn[aria-pressed="true"]')?.dataset.round === '${aiTarget}'
    && (document.querySelector('.ai-kills-context')?.textContent || '').includes('第 ${aiTarget + 1} 回合')`);
  check('点 AI 折线图的回合 → 跳回放 + 当前回放逐击杀卡片同步换回合',
    aiJumped && await evaluate(`document.getElementById('stats-modal').classList.contains('hidden') === false`));
}

await click('.stats-tab[data-tab="trad"]');
await waitFor(`document.getElementById('stats-subtabs').hidden === false`);
const backTrad = await evaluate(`(() => ({
  active: document.querySelector('.stats-subtab.active')?.textContent.trim(),
  hidden: document.getElementById('stats-subtabs').hidden,
  tables: document.querySelectorAll('#stats-body table').length,
  expanded: document.querySelector('[data-stats-summary-toggle]')?.getAttribute('aria-expanded'),
}))()`);
check('切回传统页签，仍停在刚才的「整场汇总」子视图（展开状态也保留）',
  backTrad.hidden === false && backTrad.active === '整场汇总'
  && backTrad.tables === 1 && backTrad.expanded === 'false',
  JSON.stringify(backTrad));

// ── 关闭路径 ────────────────────────────────────────────────────────────────
await evaluate(`document.getElementById('btn-stats-close').click()`);
await sleep(150);
check('✕ 能关掉', await evaluate(
  `document.getElementById('stats-modal').classList.contains('hidden')`) === true);
await evaluate(`document.getElementById('btn-stats').click()`);
await sleep(250);
await evaluate(`document.getElementById('stats-modal').click()`);
await sleep(150);
check('点遮罩能关掉', await evaluate(
  `document.getElementById('stats-modal').classList.contains('hidden')`) === true);
await evaluate(`document.getElementById('btn-stats').click()`);
await sleep(250);
for (const type of ['keyDown', 'keyUp']) {
  await send('Input.dispatchKeyEvent',
    { type, key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
}
await sleep(200);
check('Esc 能关掉', await evaluate(
  `document.getElementById('stats-modal').classList.contains('hidden')`) === true);

check('全程没有 JS 异常', consoleErrors.length === 0, consoleErrors.join(' | '));

ws.close();
chrome.kill();
console.log(failed ? `\n${passed} passed, ${failed} FAILED`
  : `\nstats modal render: ${passed} passed, 0 failed`);
process.exit(failed ? 1 : 0);
