/**
 * cs-net — 玩家档案。
 *
 * SteamID 从 <body data-steamid> 读，页面本身是空壳，数据全部来自
 * /api/library/players/<steamid> 和 /api/library/list?steamid=...。
 *
 * 比赛列表就是库列表换了个筛选条件，所以库那边的排序、搜索在这里一样能用。
 */

// 中英文案（四个页面共用 visualizer/static 下的那一份）。
import { t } from '/static/js/i18n/index.js';
// 悬停解释（和回放页的统计表共用一份）
import { mountTips, tipTh } from '/static/js/tips.js';
// NDJSON 流（统计端点边走边报进度）
import { streamJson } from '/static/js/ndjson.js';
// 分享图（canvas 画一张 PNG）。和回放页共用同一份实现：它放在 visualizer
// 的 static 下面，因为 `/static` 是四个页面都挂着的那个目录（玩家页自己的
// `/lib-static` 只有 app 的资源）。
import { downloadCard } from '/static/js/share-card.js';

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: options.body ? { 'Content-Type': 'application/json' } : {},
    ...options,
  });
  let data = null;
  try { data = await res.json(); } catch { /* 空响应 */ }
  if (!res.ok) throw new Error((data && data.error) || `${res.status} ${res.statusText}`);
  return data;
}

const post = (p, body) => api(p, { method: 'POST', body: JSON.stringify(body || {}) });
const patch = (p, body) => api(p, { method: 'PATCH', body: JSON.stringify(body || {}) });

function toast(msg, kind = '') {
  const el = $('toast');
  el.textContent = msg;
  el.className = `toast ${kind}`;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add('hidden'), kind === 'error' ? 8000 : 4000);
}

function fmtSize(bytes) {
  if (!bytes) return '—';
  const u = ['B', 'KB', 'MB', 'GB'];
  let n = bytes, i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}

function fmtDuration(mins) {
  if (mins == null) return '—';
  const m = Math.round(mins);
  return m >= 60
    ? `${Math.floor(m / 60)}h${m % 60}m`
    : t('player.common.minutes', { n: m });
}

const SID = document.body.dataset.steamid || '';
const S = {
  q: '', limit: 25, offset: 0, total: 0, items: [],
  detail: null, avatar: null, watched: false, jobPoll: null, nameHistory: [],
};

// ── 头部 ──────────────────────────────────────────────────────────────────

/** 标题：Steam 昵称优先，没有就退回游戏内名字。 */
function displayName(p) {
  return p.persona || p.name || t('player.common.unknown');
}

/** 游戏里用过的名字（最近的在最前面），去掉和标题重复的那个。 */
function otherNames(p) {
  const title = displayName(p).toLowerCase();
  return (p.names || []).filter((n) => n && n.toLowerCase() !== title);
}

function avatarHTML(cls, label) {
  const av = S.avatar;
  if (av && av.url) {
    return `<img class="avatar ${cls}" src="${esc(av.url)}" alt="">`;
  }
  const ch = String(label || (S.detail && S.detail.name) || '?').trim().charAt(0) || '?';
  return `<span class="avatar-fallback ${cls}">${esc(ch)}</span>`;
}

function renderHead() {
  const p = S.detail || {};
  // Steam 昵称是这个人的账号名，游戏内名字是他在 demo 里用的；标题用前者，
  // 后者列在下面。没有缓存过 Steam 昵称时退回游戏内名字。
  const title = displayName(p);
  const av = S.avatar || {};
  const others = otherNames(p);

  $('profile-head').innerHTML = `
    ${avatarHTML('av-96', title)}
    <div class="phead-main">
      <div class="phead-name">
        <span>${esc(title)}</span>
        ${S.watched ? '<span class="star">★</span>' : ''}
      </div>
      ${others.length ? `<div class="phead-persona">${t('player.common.inGameName')} ${esc(others.join(t('player.common.nameSep')))}</div>` : ''}
      <div class="phead-id">SteamID ${esc(SID)}</div>
      ${av.error ? `<div class="phead-persona">${t('player.profile.avatarError', { msg: esc(av.error) })}</div>` : ''}
    </div>`;

  $('btn-watch').textContent = S.watched
    ? t('player.common.watch.remove')
    : t('player.common.watch.add');
}

function renderStats() {
  const p = S.detail || {};
  const win = p.win_pct == null ? 0 : p.win_pct;
  const kd = p.kd == null ? 0 : p.kd;
  const tiles = [
    [t('player.common.matches'), p.matches, ''],
    [t('player.common.winRate'), `${win}%`, win >= 50 ? 'good' : 'bad'],
    ['K/D', kd, kd >= 1 ? 'good' : 'bad'],
    ['KPR', p.kpr, ''],
    ['ADR', p.adr, ''],
    [t('player.profile.stats.headshot'), `${p.hs_pct}%`, ''],
    [t('player.profile.stats.maps'), p.map_count, ''],
    [t('player.profile.stats.last'), (p.last_seen || '').slice(0, 10) || '—', ''],
  ];
  $('profile-stats').innerHTML = tiles.map(([label, value, cls]) =>
    `<div class="tile ${cls}"><div class="v">${esc(value)}</div><div class="l">${label}</div></div>`
  ).join('');
}

function renderNames() {
  const rows = S.nameHistory || [];
  if (!rows.length) {
    $('name-table').innerHTML =
      `<div class="dim" style="font-size:12.5px">${t('player.common.noData')}</div>`;
    return;
  }
  $('name-table').innerHTML = `
  <table class="mtable">
    <thead><tr><th>${t('player.profile.names.col.name')}</th><th>${t('player.common.matches')}</th><th>${t('player.common.lastSeen')}</th></tr></thead>
    <tbody>${rows.map((n) => `
      <tr>
        <td class="name">${esc(n.name)}</td>
        <td>${n.matches}</td>
        <td>${esc((n.last_seen || '').slice(0, 10) || '—')}</td>
      </tr>`).join('')}
    </tbody>
  </table>`;
}

function renderMaps() {
  const maps = S.detail && S.detail.maps ? S.detail.maps : [];
  if (!maps.length) {
    $('map-table').innerHTML =
      `<div class="dim" style="font-size:12.5px">${t('player.common.noData')}</div>`;
    return;
  }
  $('map-table').innerHTML = `
  <table class="mtable">
    <thead><tr>
      <th>${t('player.profile.maps.col.map')}</th><th>${t('player.common.matches')}</th><th>${t('player.common.winRate')}</th><th>K</th><th>D</th><th>A</th><th>K/D</th><th>ADR</th>
    </tr></thead>
    <tbody>${maps.map((m) => `
      <tr>
        <td class="name">${esc(m.map_name || t('player.common.unknownMap'))}</td>
        <td>${m.matches}</td>
        <td>${m.win_pct}%</td>
        <td>${m.kills}</td>
        <td>${m.deaths}</td>
        <td>${m.assists}</td>
        <td>${m.kd}</td>
        <td>${m.adr}</td>
      </tr>`).join('')}
    </tbody>
  </table>`;
}

// ── 比赛列表 ──────────────────────────────────────────────────────────────

function statFor(d) {
  const rows = d.scoreboard || [];
  return rows.find((r) => String(r.steamid) === SID) || null;
}

function matchHTML(d) {
  const st = statFor(d);
  const title = d.display_name || d.filename;
  const a = d.team_a_score, b = d.team_b_score;
  const score = a == null ? 'vs' : `${a} : ${b}`;
  const thumb = d.thumb_path
    ? `<img src="/api/library/thumb/${d.id}" alt="" loading="lazy">` : '';
  const line = st
    ? `${st.kills} / ${st.deaths} / ${st.assists}`
    : t('player.profile.match.noStats');
  const adr = st && d.total_rounds ? (st.adr_damage / d.total_rounds).toFixed(1) : null;

  return `
  <div class="mrow" data-id="${d.id}">
    <div class="mrow-thumb">${thumb}</div>
    <div class="mrow-main">
      <div class="mrow-name" title="${esc(title)}">${esc(title)}</div>
      <div class="mrow-sub">
        ${esc(d.team_a_name || 'Team A')} ${score} ${esc(d.team_b_name || 'Team B')}
        · ${esc(d.map_name || '—')} · ${fmtDuration(d.duration_mins)} · ${fmtSize(d.file_size)}
      </div>
    </div>
    <div class="mrow-stat">
      <span class="k">${line}</span>
      ${adr ? `<span class="adr">ADR ${adr}</span>` : ''}
    </div>
    <div class="mrow-actions">
      <button class="btn-mini" data-act="open" data-id="${d.id}">▶ ${t('player.profile.analysis')}</button>
    </div>
  </div>`;
}

/**
 * 「全部载入分析」跟着列表走：没有可载入的场次时禁用，并说明是筛选造成的。
 * 载入用的是当前搜索条件，所以按钮的可用状态必须以列表的 `total` 为准。
 */
function syncLoadAllButton() {
  const btn = $('btn-load-all');
  if (!btn) return;
  const none = S.total === 0;
  btn.disabled = none;
  btn.title = t(none
    ? 'player.profile.loadAll.empty'
    : 'player.profile.loadAll.title');
}

function renderDemos() {
  $('demo-count').textContent = S.total
    ? t('player.common.matchCount', { n: S.total })
    : '';
  syncLoadAllButton();
  if (!S.items.length) {
    $('demo-list').innerHTML =
      `<div class="dim" style="font-size:12.5px">${t('player.profile.demos.empty')}</div>`;
  } else {
    $('demo-list').innerHTML = S.items.map(matchHTML).join('');
  }
  renderPager();
}

function renderPager() {
  const pager = $('pager');
  if (S.total <= S.limit) { pager.innerHTML = ''; return; }
  const page = Math.floor(S.offset / S.limit) + 1;
  const pages = Math.ceil(S.total / S.limit);
  pager.innerHTML = `
    <button ${S.offset <= 0 ? 'disabled' : ''} data-page="first">« ${t('player.common.pager.first')}</button>
    <button ${S.offset <= 0 ? 'disabled' : ''} data-page="prev">‹ ${t('player.common.pager.prev')}</button>
    <span class="page-n">${page} / ${pages}</span>
    <button ${page >= pages ? 'disabled' : ''} data-page="next">${t('player.common.pager.next')} ›</button>
    <button ${page >= pages ? 'disabled' : ''} data-page="last">${t('player.common.pager.last')} »</button>`;
}

/** 比赛列表的查询串。`loadAll()` 复用同一套筛选（尤其 `q`），只换分页。 */
function demoQuery({ limit = S.limit, offset = S.offset } = {}) {
  const p = new URLSearchParams();
  p.set('steamid', SID);
  if (S.q) p.set('q', S.q);
  p.set('sort', 'date');
  p.set('limit', limit);
  p.set('offset', offset);
  return p.toString();
}

async function loadDemos() {
  try {
    const r = await api(`/api/library/list?${demoQuery()}`);
    S.items = r.items || [];
    S.total = r.total || 0;
    renderDemos();
  } catch (err) {
    toast(t('player.profile.toast.demosFail', { msg: err.message }), 'error');
  }
}

async function loadPlayer() {
  try {
    const r = await api(`/api/library/players/${SID}`);
    S.detail = { ...r.player, maps: r.maps };
    S.nameHistory = r.name_history || [];
    S.avatar = r.avatar;
    S.watched = !!r.player.watched;
    $('btn-share').disabled = false;
    renderHead();
    renderStats();
    renderNames();
    renderMaps();
  } catch (err) {
    $('profile-head').innerHTML =
      `<div class="phead-main"><div class="phead-name">${t('player.profile.notFound')}</div>
       <div class="phead-persona">${esc(err.message)}</div></div>`;
    $('profile-stats').innerHTML = '';
    $('name-table').innerHTML = '';
    $('map-table').innerHTML = '';
    $('btn-watch').disabled = true;
    $('btn-share').disabled = true;
    $('btn-refresh-avatar').disabled = true;
  }
}

// ── 操作 ──────────────────────────────────────────────────────────────────

async function openInReplay(ids) {
  if (!ids.length) return;
  try {
    const r = await post('/api/library/open', { ids });
    if (r.queued) toast(t('player.profile.toast.queued', { n: r.queued }), 'ok');
    window.location.href = r.replay_url;
  } catch (err) {
    toast(t('player.common.toast.openFail', { msg: err.message }), 'error');
  }
}

async function loadAll() {
  const btn = $('btn-load-all');
  btn.disabled = true;
  try {
    // 和列表用同一套筛选：屏幕上显示几场就载入几场。回放批次最多收 100 个，
    // 所以这里按同样上限从头取一遍 id，顺序和列表一致。
    const r = await api(`/api/library/list?${demoQuery({ limit: 100, offset: 0 })}`);
    const ids = (r.items || []).map((d) => d.id);
    if (!ids.length) return toast(t('player.profile.toast.noDemos'), 'error');
    if (r.total > ids.length) {
      toast(t('player.profile.toast.loadAllTotal', { n: r.total })
        + t('player.profile.toast.loadAllFirst', { n: ids.length }));
    }
    await openInReplay(ids);
  } catch (err) {
    toast(t('player.profile.toast.readFail', { msg: err.message }), 'error');
  } finally {
    syncLoadAllButton();
  }
}

async function toggleWatch() {
  try {
    const r = await patch(`/api/library/players/${SID}`, { watched: !S.watched });
    S.watched = !!r.watched;
    renderHead();
    // 服务端同时重算了每条记录的 watched，库里的卡片高亮立刻跟着变。
    const changed = ((r.watched_resynced || {}).changed) || 0;
    const head = S.watched
      ? t('player.common.watch.added')
      : t('player.common.watch.removed');
    toast(changed
      ? head + t('player.common.watch.highlights', { n: changed })
      : head, 'ok');
  } catch (err) {
    toast(t('player.common.toast.submitFail', { msg: err.message }), 'error');
  }
}

function pollAvatarJob(jobId) {
  clearInterval(S.jobPoll);
  S.jobPoll = setInterval(async () => {
    try {
      const job = await api(`/api/library/jobs/${jobId}`);
      $('avatar-stat').textContent = job.state === 'running' ? job.step : '';
      if (!['done', 'error', 'cancelled'].includes(job.state)) return;
      clearInterval(S.jobPoll);
      S.jobPoll = null;
      $('avatar-stat').textContent = '';
      if (job.state === 'error') {
        return toast(t('player.profile.toast.avatarFail', { msg: job.error }), 'error');
      }
      const res = job.result || {};
      if (res.ok) toast(t('player.profile.toast.avatarUpdated'), 'ok');
      else toast((res.errors && res.errors[0]) || t('player.profile.toast.avatarMissing'), 'error');
      loadPlayer();
    } catch {
      clearInterval(S.jobPoll);
      S.jobPoll = null;
    }
  }, 1000);
}

async function refreshAvatar() {
  const btn = $('btn-refresh-avatar');
  btn.disabled = true;
  try {
    const r = await post('/api/library/avatars/sync', { steamids: [SID], force: true });
    if (r.job_id) pollAvatarJob(r.job_id);
    else toast(r.note || t('player.common.toast.syncRunning'));
  } catch (err) {
    toast(t('player.common.toast.submitFail', { msg: err.message }), 'error');
  } finally {
    btn.disabled = false;
  }
}

// ── 分享图 ────────────────────────────────────────────────────────────────
//
// 一张卡片带三块数据：档案头（头像 / Steam 昵称 / 用过的名字）、跨场传统统计、
// 跨场 AI 统计（点了 AI 页签、跑过模型才有）、最近几场的明细。
//
// 传统统计还没算完时退回**库里那份聚合**（`S.detail`，SQL 算的），所以点了按钮
// 立刻就有图，不用等统计跑完。两份口径本来就一致（见 db.py 的 _PLAYER_VIEW）。

/** 库里的一行 → 卡片上的一行（ADR 同样是 伤害 / 回合数）。 */
function shareMatchRow(d) {
  const st = statFor(d);
  const rounds = d.total_rounds || 0;
  return {
    map: d.map_name || '',
    rounds,
    kills: st ? st.kills : null,
    deaths: st ? st.deaths : null,
    assists: st ? st.assists : null,
    kd: st ? st.kd : null,
    adr: st && rounds ? (st.adr_damage / rounds).toFixed(1) : null,
  };
}

/** 一份「每场统计」行 → 分享图最近比赛表的一行。 */
function shareStatsRow(m) {
  const s = m.stats || {};
  return {
    map: m.map || '',
    rounds: m.rounds || s.rounds || 0,
    kills: s.kills ?? null,
    deaths: s.deaths ?? null,
    assists: s.assists ?? null,
    kd: s.kd ?? null,
    adr: s.adr ?? null,
    rating: s.rating ?? null,
    kast: s.kast_pct ?? null,
  };
}

function shareSpec() {
  const p = S.detail || {};
  const trad = PS.trad && PS.trad.ok ? PS.trad : null;
  // 传统统计已经算过的话，整份合计直接拿来用（评分 / KAST / Impact 都在里面）；
  // 没算过就退回库里的聚合 ， 那几个数只能来自记分板。
  // 胜率只有库里的聚合有（`sum_trad` 不算胜负，它只汇总选手自己的数），所以
  // 无论哪条路都用 `p.win_pct`：两份数据的比赛范围本来就是同一个。
  const totals = trad ? {
    ...trad.totals,
    win_pct: p.win_pct,
    matches: trad.totals.matches ?? p.matches,
  } : {
    matches: p.matches,
    win_pct: p.win_pct,
    kd: p.kd,
    kpr: p.kpr,
    adr: p.adr,
    hs_pct: p.hs_pct,
  };
  const ai = PS.ai && PS.ai.ok && PS.ai.totals ? PS.ai.totals : null;
  // 页头标题已经是 Steam 昵称或最新游戏内名字，名字那一行不要重复它
  const shown = new Set([String(p.persona || ''), String(p.name || '')].filter(Boolean));
  return {
    kind: 'player',
    name: displayName(p),
    names: (p.names || []).filter((n) => n && !shown.has(n)),
    steamid: SID,
    avatarUrl: (S.avatar && S.avatar.url) || '',
    lastSeen: (p.last_seen || '').slice(0, 10),
    totals,
    aiTotals: ai,
    // 最近比赛也优先用统计那一份：只有它带评分 / KAST。没算过就退回库列表。
    recent: trad
      ? (trad.matches || []).slice(0, 8).map(shareStatsRow)
      : S.items.slice(0, 8).map(shareMatchRow),
    filename: displayName(p),
  };
}

async function shareImage() {
  const btn = $('btn-share');
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('common.share.saving');
  try {
    const out = await downloadCard(shareSpec(), t);
    toast(t('common.share.done', { name: out.filename }), 'ok');
  } catch (err) {
    toast(t('common.share.fail', { msg: err.message }), 'error');
  } finally {
    btn.textContent = label;
    btn.disabled = false;
  }
}

// 数据统计：传统在页面加载后自动拉，AI 点了页签才拉（要跑模型）。
// 两条都走 NDJSON 流报进度；列名和解释文案复用 `replay.stats.*`。

const PS = {
  tab: 'trad',
  // 地图筛选：空字符串 = 全部地图。切换地图会把两份结果都作废（它们是**这张
  // 地图**的统计），当前页签立刻重拉，另一个页签在切回去时才重拉。
  map: '',
  // 传统统计和 AI 统计是两条独立的流：切页签时会同时跑着，所以结果、错误、
  // 进度和「最新一次请求」的序号都各存一份，互不覆盖。
  trad: null, tradErr: null, tradLoading: false, tradPct: 0, tradStage: '', tradSeq: 0,
  ai: null, aiErr: null, aiLoading: false, aiPct: 0, aiStage: '', aiSeq: 0,
};

/** 比例 → 百分比文本（1 位小数，和 AI 那一栏一致）；没有样本时给 —。 */
function pctText(num, den) {
  if (!den) return '—';
  return `${(Math.round((num * 1000) / den) / 10).toFixed(1)}%`;
}

/** 比例单元格：百分比 + 悬停样本数（和 AI 那一栏一样）。 */
function rateCell(num, den) {
  return `<span data-tip="${esc(t('replay.stats.ai.samples', { n: den || 0 }))}">`
    + `${pctText(num, den)}</span>`;
}

function psProgress(label, pct, stage) {
  return `<div class="pstats-loading">
    <div class="pstats-progress"><div class="pstats-progress-fill" style="width:${(pct * 100).toFixed(1)}%"></div></div>
    <div class="pstats-progress-text"><span>${esc(label)}</span><span class="dim">${Math.round(pct * 100)}%</span></div>
    <div class="pstats-progress-text dim">${esc(stage || '')}</div>
  </div>`;
}

function psError(msg, retryTab) {
  return `<div class="pstats-error">${esc(msg)}
    <button class="btn-glass" data-ps-retry="${retryTab}">${t('player.stats.retry')}</button></div>`;
}

/**
 * 一块「大数字 + 小标题」的卡片；`tip` 是悬停解释的 i18n 键，`samples` 是样本数。
 *
 * `opts` 只影响样式，不影响结构：`cls` 加变体类（hero / mini / good / bad），
 * `meter`（0~1）在主数字下面画一条量程条。`.v` / `.l` 两个节点必须原样保留，
 * 渲染测试靠它们取数值和标签。
 */
function psTile(value, label, tip, samples, opts = {}) {
  const text = tip
    ? [t(tip), samples == null ? '' : t('replay.stats.ai.samples', { n: samples })]
      .filter(Boolean).join(' · ')
    : '';
  const cls = ['tile', opts.cls || '', text ? 'has-tip' : ''].filter(Boolean).join(' ');
  const meter = opts.meter == null ? '' : `<div class="meter" aria-hidden="true">
      <i style="width:${Math.round(Math.max(0, Math.min(1, opts.meter)) * 100)}%"></i>
      <span class="meter-tick"></span>
    </div>
    <div class="meter-scale" aria-hidden="true"><span>0</span><span>1.00</span><span>2</span></div>
    <span class="hero-tag">HLTV 2.0</span>`;
  return `<div class="${cls}"${text ? ` data-tip="${esc(text)}"` : ''}>
    <div class="v">${esc(value)}</div>
    <div class="l">${esc(label)}</div>${meter}
  </div>`;
}

/** 地图下拉：接口每次都带回**全部**地图（`maps`），这样选了某张图之后还能切回别的。 */
function renderMapOptions(payload) {
  const sel = document.getElementById('pstats-map');
  if (!sel) return;
  const maps = (payload && payload.maps) || [];
  const sig = maps.map((m) => `${m.map}:${m.matches}`).join(',');
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    sel.innerHTML = `<option value="">${esc(t('player.stats.map.all'))}</option>` +
      maps.map((m) => `<option value="${esc(m.map)}">${esc(m.map)} (${m.matches})</option>`).join('');
  }
  sel.value = PS.map;
}

/**
 * 双边影响力：CT / T / 手枪局三张卡片。它们讲的是「换边之后我变了没有」，所以三张
 * 并排、同一套读数，不做成分页或下拉。
 */
function sidesHTML(tot) {
  const card = (kind, label, block) => {
    const b = block || {};
    const rounds = b.rounds || 0;
    const wins = b.wins || 0;
    const deaths = b.deaths || 0;
    const win = rounds ? wins / rounds : 0;
    const pct = rounds ? `${(Math.round(win * 1000) / 10).toFixed(1)}%` : '—';
    const meta = rounds
      ? [
          `<span>${rounds} ${esc(t('player.stats.sides.rounds'))}</span>`,
          `<span>ADR ${b.adr == null ? '—' : b.adr}</span>`,
          `<span>K/D ${b.kd == null ? '—' : b.kd}</span>`,
          `<span>${esc(t('player.stats.sides.survival'))} ${pctText(rounds - deaths, rounds)}</span>`,
        ].join('')
      : `<span class="dim">${esc(t('player.stats.noData'))}</span>`;
    return `<div class="side-card ${kind}">
      <div class="side-top">
        <span class="side-name">${esc(label)}</span>
        <span class="side-pct">${pct}<em>${esc(t('player.stats.sides.winRate'))}</em></span>
      </div>
      <div class="side-bar"><i style="width:${Math.round(win * 100)}%"></i></div>
      <div class="side-meta">${meta}</div>
    </div>`;
  };
  return `<div class="pstats-sides">
    <div class="pstats-sides-head">
      <span class="t">${esc(t('player.stats.sides.title'))}</span>
      <span class="q" data-tip="${esc(t('player.stats.sides.tip'))}">?</span>
      <span class="rule"></span>
    </div>
    <div class="side-cards">
      ${card('ct', t('player.stats.sides.ct'), (tot.sides || {}).CT)}
      ${card('t', t('player.stats.sides.t'), (tot.sides || {}).T)}
      ${card('pistol', t('player.stats.sides.pistol'), tot.pistol)}
    </div>
  </div>`;
}

/**
 * 成功算出几场 / 一共几场。
 *
 * 合计（`totals`）只累加有数据的那些行，所以提示里的场数也必须用同一个
 * 口径；否则 2 场里 1 场失败时，数字是 1 场的、文案写「2 场比赛的合计」。
 */
function statsCounts(d) {
  const ms = (d && d.matches) || [];
  return { ok: ms.filter((m) => m && m.stats).length, n: ms.length };
}

function tradHTML(d) {
  const tot = d.totals || {};
  const noSmoke = d.smoke_ok === false;
  const rating = Number(tot.rating) || 0;
  const ms = d.matches || [];
  const { ok: okN } = statsCounts(d);

  // 版式上分三层：头条（评分 + 量程条）、整体（KAST / Impact）、行为（对枪、
  // 关键局面）。数字小的指标不再和评分一样大，一眼能看出主次。
  const hero = psTile(String(tot.rating ?? '—'), t('replay.stats.col.rating'),
    'replay.stats.tip.rating', tot.rounds,
    { cls: `hero${rating >= 1.05 ? ' up' : rating < 0.9 ? ' down' : ''}`, meter: rating / 2 });
  const heroSide = [
    psTile(pctText(tot.kast_num, tot.kast_rounds), t('replay.stats.col.kast'),
      'replay.stats.tip.kast', tot.kast_rounds, { cls: 'mini' }),
    psTile(String(tot.impact ?? '—'), t('replay.stats.col.impact'),
      'replay.stats.tip.impact', tot.rounds, { cls: 'mini' }),
  ].join('');

  const aimTiles = [
    psTile(pctText(tot.first_kills, tot.rounds), t('player.stats.col.firstKillRate'),
      'player.stats.tip.firstKillRate', tot.rounds),
    psTile(pctText(tot.first_deaths, tot.rounds), t('player.stats.col.firstDeathRate'),
      'player.stats.tip.firstDeathRate', tot.rounds),
    psTile(pctText(tot.openers, tot.duels), t('replay.stats.col.opener'),
      'replay.stats.tip.opener', tot.duels),
    psTile(pctText(tot.side_kills, tot.enemy_kills), t('replay.stats.col.sideKill'),
      'replay.stats.tip.sideKill', tot.enemy_kills),
    psTile(pctText(tot.side_deaths, tot.enemy_deaths), t('replay.stats.col.sideDeath'),
      'replay.stats.tip.sideDeath', tot.enemy_deaths),
    noSmoke ? psTile('—', t('replay.stats.col.smokeKill'), null)
      : psTile(pctText(tot.smoke_kills, tot.enemy_kills), t('replay.stats.col.smokeKill'),
        'replay.stats.tip.smokeKill', tot.enemy_kills),
  ].join('');

  const clutchTiles = [
    // 多杀是"回合数"不是比例，悬停里给的是同一份定义的说明
    psTile(String(tot.multi_kills ?? 0), t('replay.stats.col.multi'),
      'replay.stats.tip.multi', null),
    psTile(pctText(tot.clutch_wins, tot.clutch_tries), t('replay.stats.col.clutch'),
      'replay.stats.tip.clutch', tot.clutch_tries),
    psTile(pctText(tot.trades, tot.deaths), t('replay.stats.col.trade'),
      'replay.stats.tip.trade', tot.deaths),
  ].join('');

  // 两列关键指标：表头带 `?`，数值加色，和旁边那些"参考列"分开。
  const keyTh = (label, tipKey) =>
    `<th class="has-tip key" data-tip="${esc(t(tipKey))}">${esc(label)}`
    + `<span class="tip-q">?</span></th>`;

  const head = [
    `<th>${esc(t('player.stats.col.match'))}</th>`,
    `<th>${esc(t('player.profile.maps.col.map'))}</th>`,
    `<th>${esc(t('player.stats.col.rounds'))}</th>`,
    '<th>K</th>', '<th>D</th>', '<th>A</th>', '<th>K/D</th>', '<th>ADR</th>',
    keyTh(t('replay.stats.col.rating'), 'replay.stats.tip.rating'),
    keyTh(t('replay.stats.col.kast'), 'replay.stats.tip.kast'),
    tipTh(t('player.stats.col.firstKillRate'), 'player.stats.tip.firstKillRate'),
    tipTh(t('player.stats.col.firstDeathRate'), 'player.stats.tip.firstDeathRate'),
    tipTh(t('replay.stats.col.opener'), 'replay.stats.tip.opener'),
    tipTh(t('replay.stats.col.sideKill'), 'replay.stats.tip.sideKill'),
    tipTh(t('replay.stats.col.sideDeath'), 'replay.stats.tip.sideDeath'),
    tipTh(t('replay.stats.col.smokeKill'), 'replay.stats.tip.smokeKill'),
  ].join('');

  // 表格一共 16 列；出错的那些行只写前 3 列，剩下的必须一次跨完，否则列会错位。
  const REST_COLS = 13;

  const rows = ms.map((m) => {
    const s = m.stats;
    const rounds = m.rounds || (s && s.rounds) || 0;
    if (!s) {
      return `<tr><td class="name">${esc(m.label)}</td><td>${esc(m.map || '—')}</td>
        <td>${rounds}</td><td colspan="${REST_COLS}" class="dim err">${esc(m.error || t('player.stats.noData'))}</td></tr>`;
    }
    // 评分和回放页一样按好坏上色，KAST 用"关键指标"的青色。
    const rcls = s.rating >= 1.05 ? ' good' : s.rating < 0.9 ? ' bad' : '';
    return `<tr>
      <td class="name">${esc(m.label)}</td>
      <td>${esc(m.map || '—')}</td>
      <td>${rounds}</td>
      <td>${s.kills}</td><td>${s.deaths}</td><td>${s.assists}</td>
      <td>${s.kd}</td><td>${s.adr}</td>
      <td class="rating${rcls}">${s.rating}</td>
      <td class="key">${rateCell(s.kast_num, s.kast_rounds)}</td>
      <td>${rateCell(s.first_kills, rounds)}</td>
      <td>${rateCell(s.first_deaths, rounds)}</td>
      <td>${rateCell(s.openers, s.duels)}</td>
      <td>${rateCell(s.side_kills, s.enemy_kills)}</td>
      <td>${rateCell(s.side_deaths, s.enemy_deaths)}</td>
      <td>${noSmoke ? '—' : rateCell(s.smoke_kills, s.enemy_kills)}</td>
    </tr>`;
  }).join('');

  // 平台把热身录进 demo 时，服务端已经把热身击杀剔掉了；这里说一声，
  // 免得用户拿这里的 K/D 去和对战平台对、对不上还以为算错了。
  const warm = d.warmup_kills
    ? `<div class="pstats-note">${t('replay.stats.warmupNote', { n: d.warmup_kills })}</div>`
    : '';

  return `
    <div class="pstats-hero">
      ${hero}
      <div class="pstats-hero-side">${heroSide}</div>
    </div>
    <div class="pstats-group">
      <div class="pstats-group-head">
        <span class="t">${esc(t('player.stats.group.aim'))}</span><span class="rule"></span>
      </div>
      <div class="stat-grid pstats-tiles">${aimTiles}</div>
    </div>
    <div class="pstats-group">
      <div class="pstats-group-head">
        <span class="t">${esc(t('player.stats.group.clutch'))}</span><span class="rule"></span>
      </div>
      <div class="stat-grid pstats-tiles cols-3">${clutchTiles}</div>
    </div>
    ${sidesHTML(tot)}
    <div class="pstats-table-head">
      <span class="t">${esc(t('player.stats.perMatch'))}</span><span class="rule"></span>
    </div>
    <div class="pstats-scroll">
      <table class="mtable pstats-table">
        <thead><tr>${head}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    ${warm}
    <div class="pstats-note">${t('player.stats.tradNote', {
      ok: okN, n: ms.length, s: (d.elapsed || 0).toFixed(1),
    })}</div>`;
}

function aiHTML(d) {
  const tot = d.totals || {};
  const ms = d.matches || [];
  const { ok: okN } = statsCounts(d);
  // 影响力 / 对枪评分是 -1~1 的相对量，和概率一样按百分比显示。
  const pct = (x, sign, n) => {
    if (x == null || n === 0) return '—';
    // 先按 0.1% 取整再拼，免得 -0.0004 显示成 "-0.0%"
    const v = (Math.round(x * 1000) / 10).toFixed(1);
    return `${sign && x > 0 ? '+' : ''}${v}%`;
  };
  const cell = (x, sign, n) => (n == null ? pct(x, sign)
    : `<span data-tip="${esc(t('replay.stats.ai.samples', { n }))}">${pct(x, sign, n)}</span>`);
  const tiles = [
    psTile(pct(tot.kill_impact, true, tot.kill_n), t('replay.stats.ai.killImpact'),
      'replay.stats.tip.killImpact', tot.kill_n),
    psTile(pct(tot.round_impact, true, tot.rounds), t('replay.stats.ai.roundImpact'),
      'replay.stats.tip.roundImpact', tot.rounds),
    psTile(pct(tot.death_risk, false, tot.risk_n), t('replay.stats.ai.deathRisk'),
      'replay.stats.tip.deathRisk', tot.risk_n),
    psTile(pct(tot.kill_rate, false, tot.kr_n), t('replay.stats.ai.killRate'),
      'replay.stats.tip.killRate', tot.kr_n),
    psTile(pct(tot.duel_score, true, tot.duel_n), t('replay.stats.ai.duelScore'),
      'replay.stats.tip.duelScore', tot.duel_n),
  ];
  const head = [
    `<th>${t('player.stats.col.match')}</th>`,
    `<th>${t('player.profile.maps.col.map')}</th>`,
    `<th>${t('player.stats.col.rounds')}</th>`,
    tipTh(t('replay.stats.ai.killImpact'), 'replay.stats.tip.killImpact'),
    tipTh(t('replay.stats.ai.roundImpact'), 'replay.stats.tip.roundImpact'),
    tipTh(t('replay.stats.ai.deathRisk'), 'replay.stats.tip.deathRisk'),
    tipTh(t('replay.stats.ai.killRate'), 'replay.stats.tip.killRate'),
    tipTh(t('replay.stats.ai.duelScore'), 'replay.stats.tip.duelScore'),
  ].join('');

  const rows = ms.map((m) => {
    const s = m.stats;
    if (!s) {
      return `<tr><td class="name">${esc(m.label)}</td><td>${esc(m.map || '—')}</td>
        <td>${m.rounds || 0}</td><td colspan="5" class="dim err">${esc(m.error || t('player.stats.noData'))}</td></tr>`;
    }
    const dcls = (v) => (v > 0.0005 ? 'good' : v < -0.0005 ? 'bad' : '');
    return `<tr>
      <td class="name">${esc(m.label)}</td>
      <td>${esc(m.map || '—')}</td>
      <td>${m.rounds || 0}</td>
      <td class="${dcls(s.kill_impact)}">${cell(s.kill_impact, true, s.kill_n)}</td>
      <td class="${dcls(s.round_impact)}">${cell(s.round_impact, true, m.rounds || s.rounds)}</td>
      <td>${cell(s.death_risk, false, s.risk_n)}</td>
      <td>${cell(s.kill_rate, false, s.kr_n)}</td>
      <td class="${dcls(s.duel_score)}">${cell(s.duel_score, true, s.duel_n)}</td>
    </tr>`;
  }).join('');

  return `
    <div class="stat-grid pstats-tiles">${tiles.join('')}</div>
    <div class="pstats-scroll">
      <table class="mtable pstats-table">
        <thead><tr>${head}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <div class="pstats-note">${t('player.stats.aiNote', {
      ok: okN, n: ms.length, rounds: tot.rounds || 0,
    })}</div>`;
}

function renderStatsSection() {
  const host = $('player-stats');
  if (!host) return;
  const note = $('pstats-note');
  if (PS.tab === 'trad') {
    if (PS.tradLoading) {
      host.innerHTML = psProgress(t('player.stats.loading'), PS.tradPct, PS.tradStage);
      if (note) note.textContent = '';
      return;
    }
    if (PS.tradErr) {
      host.innerHTML = psError(t('player.stats.fail', { msg: PS.tradErr.message }), 'trad');
      return;
    }
    if (!PS.trad) { host.innerHTML = `<div class="dim">${t('player.stats.idle')}</div>`; return; }
    host.innerHTML = tradHTML(PS.trad);
    if (note) {
      const c = statsCounts(PS.trad);
      note.textContent = t('player.stats.note', {
        ok: c.ok, n: c.n, s: (PS.trad.elapsed || 0).toFixed(1),
      });
    }
  } else {
    if (PS.aiLoading) {
      host.innerHTML = psProgress(t('player.stats.aiLoading'), PS.aiPct, PS.aiStage);
      if (note) note.textContent = t('player.stats.aiSlow');
      return;
    }
    if (PS.aiErr) {
      host.innerHTML = psError(t('player.stats.fail', { msg: PS.aiErr.message }), 'ai');
      return;
    }
    if (!PS.ai) { host.innerHTML = `<div class="dim">${t('player.stats.idle')}</div>`; return; }
    host.innerHTML = aiHTML(PS.ai);
    if (note) {
      const c = statsCounts(PS.ai);
      note.textContent = t('player.stats.note', {
        ok: c.ok, n: c.n, s: (PS.ai.elapsed || 0).toFixed(1),
      });
    }
  }
  mountTips();
}

function switchStatsTab(tab) {
  if (tab !== 'trad' && tab !== 'ai') return;
  PS.tab = tab;
  for (const btn of document.querySelectorAll('.pstats-tab')) {
    const on = btn.dataset.tab === tab;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-selected', String(on));
  }
  renderStatsSection();
  if (tab === 'ai' && !PS.ai && !PS.aiLoading && !PS.aiErr) loadAiStats();
  // 传统数据平时是页面加载就拉好的；只有换了地图（结果被作废）之后才需要
  // 在切回来时重拉，否则切页签会白白再算一遍整库。
  if (tab === 'trad' && !PS.trad && !PS.tradLoading && !PS.tradErr) loadTradStats();
}

/** 两条统计请求共用的跑法（NDJSON 流 + 进度）。 */
async function runStats(kind) {
  // 两种统计各自独立：传统统计还在跑时切到 AI 页签，会再开一条流。共用一个
  // 序号的话，后发起的那条会把先发起的响应整条判成过期：请求明明成功返回
  // 了，PS 里却没有结果，loading 也永远不清，界面就停在「加载中」。
  const seqKey = kind === 'trad' ? 'tradSeq' : 'aiSeq';
  const seq = ++PS[seqKey];
  const stale = () => seq !== PS[seqKey];
  const loadingKey = kind === 'trad' ? 'tradLoading' : 'aiLoading';
  const pctKey = kind === 'trad' ? 'tradPct' : 'aiPct';
  const stageKey = kind === 'trad' ? 'tradStage' : 'aiStage';
  const errKey = kind === 'trad' ? 'tradErr' : 'aiErr';
  const labelKey = kind === 'trad' ? 'player.stats.loading' : 'player.stats.aiLoading';
  PS[loadingKey] = true;
  PS[errKey] = null;
  PS[pctKey] = 0;
  PS[stageKey] = '';
  renderStatsSection();
  try {
    const url = `/api/library/players/${encodeURIComponent(SID)}`
      + `/${kind === 'trad' ? 'stats' : 'ai'}?progress=1`
      + (PS.map ? `&map=${encodeURIComponent(PS.map)}` : '');
    const payload = await streamJson(
      url,
      (ev) => {
        if (stale()) return;
        if (typeof ev.pct === 'number') PS[pctKey] = Math.max(PS[pctKey], Math.min(1, ev.pct));
        if (typeof ev.stage === 'string' && ev.stage) PS[stageKey] = ev.stage;
        // 两条流可能同时在跑，而屏幕上只有一块进度条：后台那条只更新自己的
        // 状态，不往当前页签的画面上写；切回去时由 renderStatsSection 重画。
        if (PS.tab !== kind) return;
        // 进度条只改宽度和文字，不重建整块（每 80 ms 一个事件，重建会闪）
        const fill = document.querySelector('.pstats-progress-fill');
        const txt = document.querySelectorAll('.pstats-progress-text');
        if (fill) fill.style.width = `${(PS[pctKey] * 100).toFixed(1)}%`;
        if (txt[0]) txt[0].innerHTML = `<span>${esc(t(labelKey))}</span>
          <span class="dim">${Math.round(PS[pctKey] * 100)}%</span>`;
        if (txt[1]) txt[1].textContent = PS[stageKey];
      },
      { brokenText: t('player.stats.streamBroken') },
    );
    if (stale()) return;
    PS[kind] = payload;
    renderMapOptions(payload);
  } catch (err) {
    if (stale()) return;
    PS[errKey] = err;
  } finally {
    if (!stale()) {
      PS[loadingKey] = false;
      renderStatsSection();
    }
  }
}

function loadTradStats() { return runStats('trad'); }
function loadAiStats() { return runStats('ai'); }

function bindStatsTabs() {
  document.querySelectorAll('.pstats-tab').forEach((btn) => {
    btn.addEventListener('click', () => switchStatsTab(btn.dataset.tab));
  });
  const mapSel = document.getElementById('pstats-map');
  if (mapSel) {
    mapSel.onchange = (e) => {
      PS.map = e.target.value || '';
      // 两份结果都是「这张地图」的，换图即作废。序号 +1 让还在跑的那条流
      // 迟到的响应被 stale() 丢掉；loading 由这里手动清掉，界面不会卡在转圈。
      PS.trad = null; PS.tradErr = null;
      PS.ai = null; PS.aiErr = null;
      PS.tradSeq += 1; PS.aiSeq += 1;
      PS.tradLoading = false; PS.aiLoading = false;
      renderStatsSection();
      if (PS.tab === 'ai') loadAiStats(); else loadTradStats();
    };
  }
  $('player-stats').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ps-retry]');
    if (!btn) return;
    if (btn.dataset.psRetry === 'trad') { PS.tradErr = null; loadTradStats(); }
    else { PS.aiErr = null; loadAiStats(); }
  });
  mountTips();
}

// ── 事件 ──────────────────────────────────────────────────────────────────

/**
 * 打开这份档案的是不是本应用里的另一个页面。
 *
 * 是的话「← 返回」应该走 `history.back()`：从 Demo 库进来就回库，从玩家列表
 * 进来就回带搜索 / 筛选 / 页码的列表。来源页的状态由来源页自己保存，这里
 * 只负责回上一层，不替它拼 URL。地址栏直接打开、或者从新标签页里点进来
 * （历史里只有这一条）时返回 false，让链接走 `href="/players"`。
 */
function hasLocalSource() {
  if (window.history.length <= 1) return false;
  let from;
  try {
    from = new URL(document.referrer);
  } catch {
    return false;                    // 没有来路，或者来路不是合法 URL
  }
  return from.origin === window.location.origin
    && from.pathname !== window.location.pathname;
}

function bindEvents() {
  let searchTimer = null;
  $('demo-search').oninput = (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      S.q = e.target.value.trim();
      S.offset = 0;
      loadDemos();
    }, 250);
  };

  $('demo-list').addEventListener('click', (ev) => {
    const act = ev.target.closest('[data-act]');
    if (act) openInReplay([Number(act.dataset.id)]);
  });

  $('pager').addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-page]');
    if (!btn || btn.disabled) return;
    const pages = Math.ceil(S.total / S.limit);
    const page = Math.floor(S.offset / S.limit);
    const target = { first: 0, prev: page - 1, next: page + 1, last: pages - 1 }[btn.dataset.page];
    S.offset = Math.max(0, Math.min(target, pages - 1)) * S.limit;
    loadDemos();
  });

  // 「← 返回」：有来路就原路回去，没有（直接打开 / 新标签页）就交给
  // href="/players"，档案页总得能去玩家列表。
  $('btn-back').addEventListener('click', (ev) => {
    if (!hasLocalSource()) return;
    ev.preventDefault();
    window.history.back();
  });

  $('btn-load-all').onclick = loadAll;
  $('btn-share').onclick = shareImage;
  $('btn-watch').onclick = toggleWatch;
  $('btn-refresh-avatar').onclick = refreshAvatar;
}

bindEvents();
bindStatsTabs();
loadPlayer();
loadDemos();
// 传统统计自动拉（它就是这位选手的主页数据）；AI 那一栏点了页签才拉
loadTradStats();
