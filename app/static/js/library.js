/**
 * cs-net — Demo 库前端。
 *
 * 无构建步骤、无框架，和 visualizer 那边的做法一致：一个模块、原生 DOM、
 * 模板字符串渲染。所有状态都在 `S` 里，`render()` 是唯一的出口。
 *
 * 后端接口见 app/api.py，前缀统一是 /api/library。
 */

// 中英文案。四个页面共用 visualizer/static 下的那份（两边服务器都会挂
// /static），顶栏的语言开关也是它插进去的。
import { t } from '/static/js/i18n/index.js';
import { chipHTML, mountTagEditor, seedTagColors } from './tags.js';

// ── 小工具 ────────────────────────────────────────────────────────────────

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/** 地图名旁边的小徽章；没有图就不占位，左右两边都回到纯文字。 */
function mapIconHTML(map) {
  const name = String(map || '').trim();
  if (!name) return '';
  return `<img class="map-inline-icon" src="/static/assets/maps/${encodeURIComponent(name)}.png"
    alt="" loading="lazy" onerror="this.remove()">`;
}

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
const put = (p, body) => api(p, { method: 'PUT', body: JSON.stringify(body || {}) });
const patch = (p, body) => api(p, { method: 'PATCH', body: JSON.stringify(body || {}) });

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
  return m >= 60 ? `${Math.floor(m / 60)}h${m % 60}m` : t('lib.card.durationMin', { n: m });
}

function toast(msg, kind = '') {
  const el = $('toast');
  el.textContent = msg;
  el.className = `toast ${kind}`;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add('hidden'), kind === 'error' ? 8000 : 4000);
}

// ── 状态 ──────────────────────────────────────────────────────────────────

// 状态表：值是接口里的状态码（筛选直接用它），第二项是当前语言的标签。
const STATUSES = [
  ['discovered', t('lib.status.discovered')], ['extracting', t('lib.status.extracting')],
  ['ready', t('lib.status.ready')], ['error', t('lib.status.error')],
  ['missing', t('lib.status.missing')],
];

/**
 * 卡片 / 列表行上的状态标签：和「全部状态」筛选用同一份文案，认不出的状态退回
 * 后端给的 status_label。
 */
const statusText = (d) =>
  (STATUSES.find(([value]) => value === d.status) || [])[1] || d.status_label || d.status;

// 平台名和存储目录名是**数据**（`SOURCE_ORDER` / `storage.py` 里的键），不是
// 模板里的字。这里按 key 翻一层显示名：英文界面看到 "Local" 而不是「本地」，
// 但写进筛选参数、配置和 `src-*` class 的仍然是原始值，翻译只影响显示。
const SOURCE_LABELS = {
  '本地': 'lib.source.local',
  '5E': 'lib.source.5e',
  '完美': 'lib.source.perfect',
  '官匹': 'lib.source.official',
};
const sourceText = (s) => (SOURCE_LABELS[s] ? t(SOURCE_LABELS[s]) : (s || ''));

// 每一个 storage.py 会返回的 key 都要在这里有一条：漏一个就只是英文界面里
// 露出后端的中文标签，不会报错，所以测试盯着这张表。
const STORAGE_LABELS = {
  csz: ['lib.storage.label.csz', 'lib.storage.note.csz'],
  thumbs: ['lib.storage.label.thumbs', 'lib.storage.note.thumbs'],
  avatars: ['lib.storage.label.avatars', 'lib.storage.note.avatars'],
  ai: ['lib.storage.label.ai', 'lib.storage.note.ai'],
  stats: ['lib.storage.label.stats', 'lib.storage.note.stats'],
  imports: ['lib.storage.label.imports', 'lib.storage.note.imports'],
  demos: ['lib.storage.label.demos', 'lib.storage.note.demos'],
  db: ['lib.storage.label.db', 'lib.storage.note.db'],
};
const storageLabel = (e) => (STORAGE_LABELS[e.key] ? t(STORAGE_LABELS[e.key][0]) : e.label);
const storageNote = (e) => (STORAGE_LABELS[e.key] ? t(STORAGE_LABELS[e.key][1]) : e.note);

const S = {
  view: localStorage.getItem('csnet.view') || 'list',
  q: '', sort: 'library', status: '', source: '', map: '', tag: '',
  watchedOnly: false,
  limit: 60, offset: 0, total: 0,
  items: [],
  avatars: {},
  selected: new Set(),
  // 右侧检查器当前看的是哪一场；null = 收起来。
  inspect: null,
  sources: [], sourceLabels: {},
  jobPoll: null, lastJobSig: '',
  jobs: [], jobBusy: new Set(),
  analysisJob: null,
};

// ── 数据加载 ──────────────────────────────────────────────────────────────

function queryString() {
  const p = new URLSearchParams();
  if (S.q) p.set('q', S.q);
  if (S.status) p.set('status', S.status);
  if (S.source) p.set('source', S.source);
  if (S.map) p.set('map', S.map);
  if (S.tag) p.set('tag', S.tag);
  if (S.watchedOnly) p.set('watched', '1');
  p.set('sort', S.sort);
  p.set('limit', S.limit);
  p.set('offset', S.offset);
  return p.toString();
}

async function load({ keepSelection = false } = {}) {
  try {
    const [list, stats] = await Promise.all([
      api(`/api/library/list?${queryString()}`),
      api('/api/library/stats'),
    ]);
    S.items = list.items || [];
    S.total = list.total || 0;
    // 头像由列表接口一起带回来（只含已经缓存过的），卡片就不用再逐个去问。
    S.avatars = list.avatars || {};
    if (!keepSelection) {
      // 选中项在翻页/筛选后可能已经不在结果里，清掉避免误操作。
      const visible = new Set(S.items.map((d) => d.id));
      for (const id of [...S.selected]) if (!visible.has(id)) S.selected.delete(id);
    }
    renderStats(stats);
    renderFilterOptions(stats);
    render();
  } catch (err) {
    toast(t('lib.toast.loadFail', { msg: err.message }), 'error');
  }
}

async function loadConfig() {
  const cfg = await api('/api/library/config');
  S.sources = cfg.sources || [];
  S.sourceLabels = cfg.source_labels || {};
  // 顶栏的库名：点一下就能换库（/choose 在选择状态下也能打开）。
  if (cfg.library) {
    $('lib-chip-name').textContent = cfg.library.name;
    $('lib-chip').title = t('lib.topbar.switchTitle') + '：' + cfg.library.root;
  }
  return cfg;
}

// ── 渲染：统计条 ──────────────────────────────────────────────────────────

function renderStats(stats) {
  const by = stats.by_status || {};
  const parts = [
    `<div class="stat"><span class="n">${stats.total || 0}</span><span class="l">${t('lib.stats.demos')}</span></div>`,
    `<div class="stat"><span class="n">${fmtSize(stats.bytes)}</span><span class="l">${t('lib.stats.rawSize')}</span></div>`,
    `<div class="stat ok"><span class="n">${by.ready || 0}</span><span class="l">${t('lib.status.ready')}</span></div>`,
  ];
  if (by.discovered) parts.push(`<div class="stat warn"><span class="n">${by.discovered}</span><span class="l">${t('lib.status.discovered')}</span></div>`);
  if (by.extracting) parts.push(`<div class="stat"><span class="n">${by.extracting}</span><span class="l">${t('lib.status.extracting')}</span></div>`);
  if (by.error) parts.push(`<div class="stat err"><span class="n">${by.error}</span><span class="l">${t('lib.status.error')}</span></div>`);
  if (by.missing) parts.push(`<div class="stat warn"><span class="n">${by.missing}</span><span class="l">${t('lib.status.missing')}</span></div>`);

  const src = Object.entries(stats.by_source || {})
    .sort((a, b) => b[1] - a[1]).slice(0, 5)
    .map(([k, v]) => `${esc(sourceText(k))} ${v}`).join(' · ');
  if (src) parts.push(`<div class="stat"><span class="l">${t('lib.stats.source')}</span><span class="n" style="font-size:13px">${src}</span></div>`);

  $('stats-strip').innerHTML = parts.join('');
}

function renderFilterOptions(stats) {
  // 先把库里所有标签的颜色排定（按字母序，和这次渲染出哪几张卡无关），
  // 再画卡片：这样筛选 / 刷新都不会让同一个标签换颜色。
  seedTagColors((stats.tags || []).map((entry) => entry.tag));
  const st = $('filter-status');
  if (st.options.length <= 1) {
    st.innerHTML = `<option value="">${t('lib.filter.allStatus')}</option>` +
      STATUSES.map(([v, l]) => `<option value="${v}">${l}</option>`).join('');
  }
  const sc = $('filter-source');
  const counts = stats.by_source || {};
  sc.innerHTML = `<option value="">${t('lib.filter.allSource')}</option>` +
    S.sources.map((s) => `<option value="${esc(s)}">${esc(sourceText(s))}${counts[s] ? ` (${counts[s]})` : ''}</option>`).join('');
  sc.value = S.source;

  const mp = $('filter-map');
  const maps = stats.maps || [];
  if (mp.dataset.sig !== maps.join(',')) {
    mp.dataset.sig = maps.join(',');
    mp.innerHTML = `<option value="">${t('lib.filter.allMap')}</option>` +
      maps.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
    mp.value = S.map;
  }

  // 标签是用户自己写的，所以下拉里只有库里真实出现过的那些，带场次。
  // 签名里带上场次：同一个标签在多入库一场之后计数会变，下拉要跟着重建。
  const tp = $('filter-tag');
  const tags = stats.tags || [];
  const sig = tags.map((x) => `${x.tag}:${x.count}`).join(',');
  if (tp.dataset.sig !== sig) {
    tp.dataset.sig = sig;
    tp.innerHTML = `<option value="">${t('lib.filter.allTags')}</option>` +
      tags.map((x) => `<option value="${esc(x.tag)}">${esc(x.tag)} (${x.count})</option>`).join('');
    tp.value = S.tag;
  }
}

// ── 渲染：列表 ────────────────────────────────────────────────────────────

function rosterOf(d) {
  const players = d.players || [];
  const entries = d.watched || [];
  // 关注名单里两种条目：SteamID（跟账号）和名字（老用法）。
  // SteamID 优先，同一个人在不同平台用的是不同的游戏内名字。
  const watchedIds = new Set(entries.map((w) => String(w.steamid || '')).filter(Boolean));
  const watchedNames = new Set(entries.map((w) => w.name).filter(Boolean));
  const sb = new Map((d.scoreboard || []).map((r) => [r.name, r]));
  return players.map((p) => {
    const stat = sb.get(p.name);
    const av = S.avatars[p.steamid] || {};
    const sid = String(p.steamid || '');
    return {
      steamid: sid,
      name: p.name, team: p.team || 0,
      watched: watchedNames.has(p.name) || (sid ? watchedIds.has(sid) : false),
      kd: stat ? `${stat.kills}/${stat.deaths}` : '',
      avatar: av.url || '',
    };
  });
}

/**
 * 一个可能缺失的文本字段。
 *
 * 老库里队名落过字符串 "nan"（解析器把"没有这个值"写成了 nan），直接渲染
 * 就是 `nan 3 : 13 nan`。空值和解析器噪声都当成"没有"，让调用方去挑占位文案。
 */
function cleanText(value) {
  if (value == null) return '';
  const text = String(value).trim();
  if (!text) return '';
  return ['nan', 'none', 'null', 'undefined'].includes(text.toLowerCase()) ? '' : text;
}

/**
 * 头像优先，没有就退回原来那个队色小圆点。
 *
 * 这里只出现游戏内名字：一场比赛记的就是当场用的名字，Steam 昵称属于账号，
 * 放在玩家页。有 SteamID 的话整条做成链接，直接跳到玩家档案。
 */
function playerChipHTML(p, cls) {
  const mark = p.avatar
    ? `<img class="pav" src="${esc(p.avatar)}" alt="" loading="lazy">`
    : '<span class="dot"></span>';
  const inner = `${mark}<span>${esc(p.name)}</span>${p.kd ? `<span class="kd">${p.kd}</span>` : ''}`;
  if (!p.steamid) {
    return `<div class="${cls}" title="${esc(p.name)}">${inner}</div>`;
  }
  return `<a class="${cls}" href="/players/${esc(p.steamid)}" title="${esc(p.name)}">${inner}</a>`;
}

function scoreHTML(d) {
  const a = d.team_a_score, b = d.team_b_score;
  // `|| 'Team A'` 会把落库的历史脏值 "nan" 一起放过去，所以先过 cleanText。
  const an = cleanText(d.team_a_name) || t('lib.insp.teamA');
  const bn = cleanText(d.team_b_name) || t('lib.insp.teamB');
  if (a == null || b == null) {
    return `<div class="score-line"><span class="tn">${esc(an)}</span>
      <span class="sc" style="font-size:12px;color:#8fa3c4">vs</span>
      <span class="tn">${esc(bn)}</span></div>`;
  }
  const aWin = a > b, bWin = b > a;
  return `<div class="score-line">
    <span class="tn ${aWin ? 'win' : ''}" title="${esc(an)}">${esc(an)}</span>
    <span class="sc">${a} : ${b}</span>
    <span class="tn ${bWin ? 'win' : ''}" title="${esc(bn)}">${esc(bn)}</span>
  </div>`;
}

function thumbHTML(d, cls) {
  return d.thumb_path
    ? `<img src="/api/library/thumb/${d.id}" alt="" loading="lazy"
            onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'no-thumb',textContent:'NO RADAR'}))">`
    : `<div class="no-thumb">NO RADAR</div>`;
}

/**
 * 卡片上那一行日期。没改过时它确实是下载时间（「文件时间」），用户填过之后
 * 才是真正的比赛日期。混成一句话就会让人以为 demo 自带日期。
 */
function dateHTML(d) {
  const date = d.match_date || (d.added_at || '').slice(0, 10);
  const source = d.match_date_source || 'file';
  const label = source === 'file' ? 'lib.card.fileTime' : 'lib.card.matchDate';
  const title = source === 'file' ? 'lib.card.fileTimeTitle' : 'lib.card.matchDateTitle';
  return `<span class="editable" data-edit="match_date" data-id="${d.id}"
    title="${esc(t(title))}">${t(label, { time: esc(date) })}</span>`;
}

/** 卡片上的标签行：每个标签是一颗 chip，点一下就是按它筛选。 */
function tagsHTML(d) {
  const tags = d.tags || [];
  const chips = tags.map((tag) =>
    chipHTML(tag, false, t('lib.filter.byTag', { tag }))).join('');
  return `<div class="tag-row">
    <span class="tag-edit" data-edit="tags" data-id="${d.id}"
          title="${esc(t('lib.card.tagsTitle'))}">
      ${chips || `<span class="tag-empty">${esc(t('lib.card.tagsEmpty'))}</span>`}
      <span class="tag-plus" aria-hidden="true">＋</span>
    </span>
  </div>`;
}

function cardHTML(d) {
  const title = d.display_name || d.filename;
  const roster = rosterOf(d);
  const team0 = roster.filter((p) => p.team === 0);
  const team1 = roster.filter((p) => p.team !== 0);
  const sel = S.selected.has(d.id);

  const rosterHTML = roster.length
    ? `<div class="roster">${[...team0, ...team1].map((p) =>
        playerChipHTML(p, `p team${p.team} ${p.watched ? 'watched' : ''}`)).join('')}</div>`
    : `<div class="dim" style="font-size:12px">${t('lib.card.noRoster')}</div>`;

  return `
  <article class="card ${sel ? 'selected' : ''}" data-id="${d.id}">
    <div class="card-hero">
      ${thumbHTML(d)}
      <div class="hero-top">
        <input type="checkbox" class="card-check" data-check="${d.id}" ${sel ? 'checked' : ''}>
        <span class="src-badge src-${esc(d.source || '本地')}">${esc(sourceText(d.source || '本地'))}</span>
        ${d.map_name ? `<span class="map-chip">${mapIconHTML(d.map_name)}${esc(d.map_name)}</span>` : ''}
      </div>
      <div class="hero-bottom">${scoreHTML(d)}</div>
    </div>

    <div class="card-body">
      <div class="title-row">
        <div class="card-title editable" data-edit="display_name" data-id="${d.id}"
             title="${t('lib.card.renameTitle')}">${esc(title)}</div>
      </div>
      ${d.display_name ? `<div class="filename">${esc(d.filename)}</div>` : ''}

      ${rosterHTML}

      <div class="meta-row">
        <span>${fmtDuration(d.duration_mins)}</span>
        <span>${t('lib.card.rounds', { n: d.total_rounds ?? '—' })}</span>
        <span>${fmtSize(d.file_size)}</span>
        ${dateHTML(d)}
      </div>

      ${tagsHTML(d)}

      <div class="remark ${d.remark ? '' : 'is-empty'}" data-edit="remark" data-id="${d.id}"
           title="${t('lib.card.remarkTitle')}">${d.remark ? esc(d.remark) : t('lib.card.remarkEmpty')}</div>

      <div class="card-foot">
        <span class="status-dot st-${d.status}">${esc(statusText(d))}</span>
        ${(d.watched || []).length ? `<span class="watched-chip">★ ${t('lib.card.watched', { n: (d.watched || []).length })}</span>` : ''}
        <span class="spacer"></span>
        <button class="btn-mini" data-act="open" data-id="${d.id}">▶ ${t('lib.card.analyze')}</button>
        <button class="btn-mini" data-act="extract" data-id="${d.id}">${d.status === 'ready' ? t('lib.card.refresh') : t('lib.card.extract')}</button>
        <button class="btn-mini" data-act="delete" data-id="${d.id}" title="${t('lib.card.deleteTitle')}">${t('common.action.delete')}</button>
      </div>
    </div>
  </article>`;
}

/**
 * 一场比赛 = 一行。
 *
 * 五列的顺序是**读的顺序**：地图 → 比赛（谁打谁、多少比多少）→ 选手 →
 * 时间体积 → 状态与操作。前四列都是"看"，第五列才是"点"，所以操作收进 ⋯。
 *
 * 选手两列不是随手排的：左列是 a 队、右列是 b 队，第 i 行就是两队的第 i 个人。
 * 这样 K/D 落在同一列上，扫一眼就能比出谁打得好 ；卡片布局做不到这件事，
 * 因为每张卡宽度不同、列位置也对不齐。
 */
function rowHTML(d) {
  const sel = S.selected.has(d.id);
  const active = S.inspect === d.id;
  const roster = rosterOf(d);
  const teamA = roster.filter((p) => p.team === 0);
  const teamB = roster.filter((p) => p.team !== 0);
  const a = d.team_a_score, b = d.team_b_score;
  const nameA = cleanText(d.team_a_name);
  const nameB = cleanText(d.team_b_name);
  const map = cleanText(d.map_name);
  const hasScore = a != null && b != null;

  const scoreHTML2 = hasScore
    ? `<span class="sc"><span class="${a > b ? '' : 'l'}">${a}</span><span class="l">:</span><span class="${b > a ? '' : 'l'}">${b}</span></span>`
    : '';
  const namesHTML = (nameA || nameB)
    ? `<span class="tn ${hasScore && a > b ? 'win' : ''}">${esc(nameA || t('lib.insp.teamA'))}</span>
       <span class="tn ${hasScore && b > a ? 'win' : ''}">${esc(nameB || t('lib.insp.teamB'))}</span>`
    : `<span class="tn none">${t('lib.insp.noTeams')}</span>`;

  // 两列配对：第 i 行左边是 A 队第 i 人，右边是 B 队第 i 人。
  const pairs = Math.max(teamA.length, teamB.length);
  let playersHTML = '';
  for (let i = 0; i < pairs; i += 1) {
    playersHTML += playerSlotHTML(teamA[i], 't');
    playersHTML += playerSlotHTML(teamB[i], 'ct');
  }
  if (!playersHTML) playersHTML = `<span class="none-players">${t('lib.card.noRoster')}</span>`;

  return `
  <div class="row ${sel ? 'selected' : ''} ${active ? 'active' : ''}" data-id="${d.id}">
    <input type="checkbox" class="card-check" data-check="${d.id}" ${sel ? 'checked' : ''}
           aria-label="${esc(d.display_name || d.filename)}">
    <div class="row-thumb">${thumbHTML(d)}</div>
    <div class="row-main">
      <div class="line1">
        <span class="map">${map ? `${mapIconHTML(map)}${esc(map)}` : '—'}</span>
        ${scoreHTML2}
      </div>
      <div class="line2">${namesHTML}</div>
      <div class="row-sub">${esc(d.filename)}</div>
    </div>
    <div class="row-players">${playersHTML}</div>
    <div class="row-meta">
      <span class="num">${fmtDuration(d.duration_mins)}</span> · ${t('lib.card.rounds', { n: d.total_rounds ?? '—' })}<br>
      <span class="num">${fmtSize(d.file_size)}</span>
    </div>
    <div class="row-actions">
      <span class="status-dot st-${d.status}">${esc(statusText(d))}</span>
      <button class="row-more" data-menu="${d.id}"
              aria-label="${t('lib.row.more')}" title="${t('lib.row.more')}">⋯</button>
    </div>
  </div>`;
}

/** 一名选手在行里的那一格。左列（t）与右列（ct）只是两支队伍，不是 T/CT 阵营。 */
function playerSlotHTML(p, side) {
  if (!p) return '<span class="pl"></span>';
  const mark = p.avatar
    ? `<img class="pav" src="${esc(p.avatar)}" alt="" loading="lazy">`
    : `<i class="dot ${side}"></i>`;
  const cls = `pl ${side} ${p.watched ? 'watched' : ''} ${p.kd ? kdClass(p.kd) : ''}`;
  const inner = `${mark}<span class="n">${esc(p.name)}</span>${p.kd ? `<span class="kda">${esc(p.kd)}</span>` : ''}`;
  if (!p.steamid) return `<div class="${cls}" title="${esc(p.name)}">${inner}</div>`;
  return `<a class="${cls}" href="/players/${esc(p.steamid)}" title="${esc(p.name)}">${inner}</a>`;
}

/** 击杀不少于死亡就当成"这场打得还行"，只影响 K/D 的深浅，不加颜色。 */
function kdClass(kd) {
  const [k, d] = String(kd).split('/').map(Number);
  return (Number.isFinite(k) && Number.isFinite(d) && k >= d) ? 'hi' : '';
}

function render() {
  const content = $('content');
  content.className = `content ${S.view === 'grid' ? 'grid-view' : 'list-view'}`;
  $('view-grid').classList.toggle('active', S.view === 'grid');
  $('view-list').classList.toggle('active', S.view === 'list');

  if (!S.items.length) {
    const anyFilter = S.q || S.status || S.source || S.map || S.watchedOnly;
    // 有筛选时这一句接在「没有匹配的 Demo。清空筛选，或者」后面，没有筛选时它
    // 自己起头。中文两句一样，英文的首字母大小写不同，所以各留一份文案。
    content.innerHTML = `<div class="empty">
      ${anyFilter ? t('lib.empty.noMatch') : ''}
      ${t(anyFilter ? 'lib.empty.orOpenSettings' : 'lib.empty.openSettings')}<br>
      <span class="dim">${t('lib.empty.dropHint')}</span>
    </div>`;
  } else {
    // 列表视图有一行列头：五列的含义不靠猜。卡片视图不需要，每张卡自带标题。
    const head = S.view === 'list'
      ? `<div class="list-head">
           <span>${t('lib.row.colMap')}</span>
           <span>${t('lib.row.colMatch')}</span>
           <span>${t('lib.row.colPlayers')}</span>
           <span style="text-align:right">${t('lib.row.colMeta')}</span>
           <span style="text-align:right">${t('lib.row.colState')}</span>
         </div>`
      : '';
    content.innerHTML = head + S.items.map(S.view === 'grid' ? cardHTML : rowHTML).join('');
  }

  renderSelectionBar();
  renderPager();
  renderInspector();
}

function renderSelectionBar() {
  const n = S.selected.size;
  $('selection-bar').classList.toggle('hidden', n === 0);
  $('sel-count').textContent = n;
}

function renderPager() {
  const pager = $('pager');
  if (S.total <= S.limit) { pager.innerHTML = S.total ? `<span class="dim">${t('lib.pager.total', { n: S.total })}</span>` : ''; return; }
  const page = Math.floor(S.offset / S.limit) + 1;
  const pages = Math.ceil(S.total / S.limit);
  pager.innerHTML = `
    <button ${S.offset <= 0 ? 'disabled' : ''} data-page="first">« ${t('lib.pager.first')}</button>
    <button ${S.offset <= 0 ? 'disabled' : ''} data-page="prev">‹ ${t('lib.pager.prev')}</button>
    <span class="page-n">${page} / ${pages}</span>
    <button ${page >= pages ? 'disabled' : ''} data-page="next">${t('lib.pager.next')} ›</button>
    <button ${page >= pages ? 'disabled' : ''} data-page="last">${t('lib.pager.last')} »</button>
    <span class="dim">${t('lib.pager.total', { n: S.total })}</span>`;
}

// ── 右侧检查器 ────────────────────────────────────────────────────────────

/**
 * 检查器：一行的"详情"。
 *
 * 行里只放能横向比较的东西（比分、选手、时长），放不下的（备注、标签、
 * 全名单、逐项元数据）收进这里。它和列表面板是**两个节点**：编辑备注不
 * 会触发列表重绘，列表重绘也不会把正在输入的框冲掉 ：两条渲染各自成立。
 */
function inspectorHTML(d) {
  const roster = rosterOf(d);
  const teamA = roster.filter((p) => p.team === 0);
  const teamB = roster.filter((p) => p.team !== 0);
  const a = d.team_a_score, b = d.team_b_score;
  const nameA = cleanText(d.team_a_name);
  const nameB = cleanText(d.team_b_name);
  const map = cleanText(d.map_name);

  const rosterBlock = (label, list, side) => {
    if (!list.length) return '';
    const rows = list.map((p) => {
      const inner = `<i class="dot ${side}"></i><span class="n">${esc(p.name)}</span>${p.kd ? `<span class="kda">${esc(p.kd)}</span>` : ''}`;
      return p.steamid
        ? `<a class="tp" href="/players/${esc(p.steamid)}">${inner}</a>`
        : `<div class="tp">${inner}</div>`;
    }).join('');
    return `<div class="team-label">${esc(label)}</div>${rows}`;
  };

  return `
  <div class="insp-head">
    <div class="insp-title editable" data-edit="display_name" data-id="${d.id}"
         title="${t('lib.card.renameTitle')}">${esc(d.display_name || d.filename)}</div>
    <button class="insp-close" data-insp-close aria-label="${t('lib.insp.close')}">✕</button>
  </div>
  <div class="insp-file">${esc(d.filename)}</div>
  <div class="insp-thumb">${thumbHTML(d)}</div>

  <div class="meta-grid">
    <span class="k">${t('lib.row.colMap')}</span>
    <span class="v">${map ? esc(map) : '—'}</span>
    <span class="k">${t('lib.insp.score')}</span>
    <span class="v">${(a != null && b != null) ? `<span class="num">${a} : ${b}</span>` : t('lib.insp.noTeams')}</span>
    <span class="k">${t('lib.insp.duration')}</span>
    <span class="v"><span class="num">${fmtDuration(d.duration_mins)}</span> · <span class="num">${d.total_rounds ?? '—'}</span> ${t('lib.insp.roundsUnit')}</span>
    <span class="k">${t('lib.insp.size')}</span>
    <span class="v"><span class="num">${fmtSize(d.file_size)}</span></span>
    <span class="k">${t('lib.insp.date')}</span>
    <span class="v">${dateHTML(d)}</span>
    <span class="k">${t('lib.insp.source')}</span>
    <span class="v">${esc(sourceText(d.source || '')) || '—'}</span>
    <span class="k">${t('lib.insp.status')}</span>
    <span class="v"><span class="status-dot st-${d.status}">${esc(statusText(d))}</span></span>
  </div>

  <div class="insp-sect">
    <h3>${t('lib.insp.remark')}</h3>
    <div class="insp-remark ${d.remark ? '' : 'is-empty'}" data-edit="remark" data-id="${d.id}"
         title="${t('lib.card.remarkTitle')}">${d.remark ? esc(d.remark) : t('lib.card.remarkEmpty')}</div>
  </div>

  <div class="insp-sect">
    <h3>${t('lib.insp.tags')}</h3>
    ${tagsHTML(d)}
  </div>

  ${roster.length ? `<div class="insp-sect">
    <h3>${t('lib.insp.roster')}</h3>
    <div class="insp-players">
      ${rosterBlock(nameA || t('lib.insp.teamA'), teamA, 't')}
      ${rosterBlock(nameB || t('lib.insp.teamB'), teamB, 'ct')}
    </div>
  </div>` : ''}

  <div class="insp-actions">
    <button class="btn-primary" data-act="open" data-id="${d.id}">▶ ${t('lib.card.analyze')}</button>
    <button class="btn-glass" data-act="extract" data-id="${d.id}">${t('lib.card.refresh')}</button>
    <button class="btn-danger" data-act="delete" data-id="${d.id}">${t('common.action.delete')}</button>
  </div>`;
}

function renderInspector() {
  const box = $('inspector');
  if (!box) return;
  const d = S.inspect == null ? null : S.items.find((x) => x.id === S.inspect);
  if (!d) {
    box.classList.add('hidden');
    box.innerHTML = '';
    return;
  }
  box.classList.remove('hidden');
  box.innerHTML = inspectorHTML(d);
}

function openInspector(id) {
  S.inspect = id;
  render();
}

function closeInspector() {
  if (S.inspect == null) return;
  S.inspect = null;
  render();
}

// ── 行内 ⋯ 菜单 ───────────────────────────────────────────────────────────

let _menuEl = null;

function closeRowMenu() {
  if (_menuEl && _menuEl.parentNode) _menuEl.parentNode.removeChild(_menuEl);
  _menuEl = null;
}

/**
 * 把一行能做的操作收进一个菜单。
 *
 * 以前三个图标按钮（▶ ↻ ✕）平铺在每行右侧，一屏七行就是二十来个图标，
 * 而且和"状态"挤在同一块。收进 ⋯ 之后，行里只剩信息，操作是主动动作。
 */
function openRowMenu(btn, id) {
  closeRowMenu();
  const menu = document.createElement('div');
  menu.className = 'row-menu';
  menu.innerHTML = `
    <button data-act="inspect" data-id="${id}">${t('lib.insp.open')}</button>
    <button data-act="open" data-id="${id}">▶ ${t('lib.card.analyze')}</button>
    <button data-act="extract" data-id="${id}">${t('lib.card.refresh')}</button>
    <button data-act="reparse" data-id="${id}">${t('lib.card.extract')}</button>
    <div class="sep"></div>
    <button class="danger" data-act="delete" data-id="${id}">${t('common.action.delete')}</button>`;
  document.body.appendChild(menu);
  const rect = btn.getBoundingClientRect();
  const width = menu.offsetWidth;
  menu.style.top = `${Math.round(rect.bottom + 4)}px`;
  menu.style.left = `${Math.round(Math.max(8, Math.min(rect.right - width, window.innerWidth - width - 8)))}px`;
  menu.addEventListener('click', (ev) => {
    const item = ev.target.closest('[data-act]');
    if (!item) return;
    closeRowMenu();
    runAction(item.dataset.act, Number(item.dataset.id));
  });
  _menuEl = menu;
}

document.addEventListener('click', (ev) => {
  if (!_menuEl) return;
  if (_menuEl.contains(ev.target)) return;
  if (ev.target.closest('[data-menu]')) return;
  closeRowMenu();
}, true);
window.addEventListener('resize', closeRowMenu);
window.addEventListener('scroll', closeRowMenu, true);

// ── 交互：选择 / 行内编辑 / 操作 ──────────────────────────────────────────

/**
 * 双击卡片时**不该**当成「打开分析」的元素。
 *
 * 卡片里这些都有自己的点击语义：复选框选中、按钮执行动作、选手标签跳档案、
 * 重命名框进编辑。它们都吃点击，双击自然也该归它们，否则在复选框上双击会
 * 顺手把整个 demo 打开。
 */
const SKIP_DBLCLICK = 'button, a, input, select, textarea, [data-act], [data-check], [data-edit], .tag-editor';

/**
 * 这一次双击要不要放行。
 *
 * 三个事实叠在一起，决定了只能这么判：
 *   1. 双击时浏览器在**第二下按下之后**才选中光标下的词，所以到 mouseup 和
 *      dblclick 一定看得见非空选区；拿"有没有选区"当门槛会把双击全禁掉
 *      （列表视图双击行名一开始就是这么失效的）。
 *   2. 那一下按下时选区还是空的，所以"按下瞬间有没有选区"也判不出拖拽。
 *   3. 双击的指针不动，拖拽的指针一定动。
 *
 * 所以状态机是：第一下按下时按"指针有没有动过"给这次交互定性（动过且手里有
 * 选区 = 上一轮拖选留下的，这一轮整个挡掉；否则先放行），第二下按下时不再改
 * 结论，而这一条正是把「拖选一段字、紧接着双击」挡在外面的关键。
 */
let pressState = 'clean';
/** 按下之后指针有没有真的移动过（区分拖拽和双击自带的选词）。 */
let pointerMoved = false;
let pressX = 0;
let pressY = 0;

document.addEventListener('mousedown', (ev) => {
  if (ev.button !== 0) return;
  if (ev.detail > 1) return;               // 第二下：沿用第一下的结论
  const sel = window.getSelection();
  const hasRange = !!(sel && !sel.isCollapsed);
  pressState = (pointerMoved && hasRange) ? 'dragged' : 'clean';
  // 下一段拖拽从这里算起
  pointerMoved = false;
  pressX = ev.clientX;
  pressY = ev.clientY;
  // 落在空白处按下会清掉选区，这是浏览器本来的行为，保持它。
  if (hasRange) sel.removeAllRanges();
}, true);

document.addEventListener('mousemove', (ev) => {
  if (ev.buttons & 1 && (Math.abs(ev.clientX - pressX) > 3 || Math.abs(ev.clientY - pressY) > 3)) {
    pointerMoved = true;
  }
}, true);

/** 一个动作 -> 一个入口。行内 ⋯ 菜单和检查器里的按钮都走这里。 */
function runAction(act, id) {
  if (!Number.isFinite(id)) return;
  if (act === 'open') return openInReplay([id]);
  if (act === 'extract') return extractMany([id]);
  if (act === 'reparse') return extractMany([id], true);
  if (act === 'delete') return deleteOne(id);
  if (act === 'inspect') return openInspector(id);
}

/**
 * 列表与检查器共用的点击处理。
 *
 * 两处都要：检查器是 #content 的兄弟节点，如果只绑 #content，检查器里的
 * 备注/标签/日期就成了点不动的死文本。
 */
function onPanelClick(ev) {
  const check = ev.target.closest('[data-check]');
  if (check) {
    const id = Number(check.dataset.check);
    check.checked ? S.selected.add(id) : S.selected.delete(id);
    check.closest('.card, .row')?.classList.toggle('selected', check.checked);
    renderSelectionBar();
    return;
  }

  // ⋯ 菜单：位置要贴着按钮算，所以交给 openRowMenu。
  const more = ev.target.closest('[data-menu]');
  if (more) {
    openRowMenu(more, Number(more.dataset.menu));
    return;
  }

  if (ev.target.closest('[data-insp-close]')) {
    closeInspector();
    return;
  }

  const act = ev.target.closest('[data-act]');
  if (act) {
    runAction(act.dataset.act, Number(act.dataset.id));
    return;
  }

  // 点列表里的标签 = 按这个标签筛选。编辑器里的 chip 不算：那时它是"删掉
  // 这一个"的按钮，交给 mountTagEditor 自己的监听器处理。
  const chip = ev.target.closest('.tag-chip');
  if (chip && !chip.closest('.tag-editor')) {
    S.tag = chip.dataset.tag || '';
    S.offset = 0;
    const sel = $('filter-tag');
    if (sel) sel.value = S.tag;
    load();
    return;
  }

  const edit = ev.target.closest('[data-edit]');
  if (edit) {
    if (edit.dataset.edit === 'tags') return openTagEditor(edit);
    return startEdit(edit);
  }

  // 单点一行 = 在右侧打开它的详情。双击仍然直接进回放（见下面的 dblclick）。
  const row = ev.target.closest('.row[data-id]');
  if (row && !ev.target.closest('a')) openInspector(Number(row.dataset.id));
}

function bindContent() {
  const content = $('content');
  const inspector = $('inspector');

  content.addEventListener('click', onPanelClick);
  if (inspector) inspector.addEventListener('click', onPanelClick);

  // 双击卡片 / 行直接进分析模式，省掉「先选中、再点 ▶ 分析」两步。
  //
  // 卡片里有一堆自己吃点击的东西，所以这里认的是**被点的元素**而不是卡片：
  // 点在复选框、按钮、选手链接、重命名框上时这次双击不算数，交给它们自己处理。
  //
  // 只开双击的那一张，不是当前选中集：选中是「批量操作」用的，双击是「就看
  // 这个」，把一个 20 个 demo 的选区甩进回放页不符合双击的直觉。批量走顶部那条。
  content.addEventListener('dblclick', (ev) => {
    if (ev.target.closest(SKIP_DBLCLICK)) return;
    // 刚拖选过文字就不当成「打开」，那样双击会把用户正在选的词吃掉，转而去
    // 跳页。判定放在 mousedown 里做（见 pressState 那段注释），这里只看结论。
    if (pressState === 'dragged') return;
    const el = ev.target.closest('.card[data-id], .row[data-id]');
    if (!el) return;
    const id = Number(el.dataset.id);
    // 和「▶ 分析」按钮同一个入口：取批次、必要时排队提取、然后跳转。
    // openInReplay 内部自己 catch，失败会出 toast，不用在这里再接一层。
    if (Number.isFinite(id)) openInReplay([id]);
  });

  $('pager').addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-page]');
    if (!btn || btn.disabled) return;
    const pages = Math.ceil(S.total / S.limit);
    const page = Math.floor(S.offset / S.limit);
    const target = {
      first: 0, prev: page - 1, next: page + 1, last: pages - 1,
    }[btn.dataset.page];
    S.offset = Math.max(0, Math.min(target, pages - 1)) * S.limit;
    load();
  });
}

/**
 * 打开标签编辑器（回车加一个、退格删一个，见 `tags.js`）。
 *
 * 提交走和显示名 / 备注同一套 PATCH：服务端是唯一口径（去重、截断、大小写
 * 合并），所以成功之后直接把它回来的整行抄进本地，卡片和筛选不会各说一套。
 */
function openTagEditor(el) {
  const id = Number(el.dataset.id);
  const item = S.items.find((d) => d.id === id);
  if (!item) return;
  const original = (item.tags || []).slice();

  mountTagEditor(el, {
    tags: original,
    placeholder: t('lib.card.tagsPlaceholder'),
    emptyText: t('lib.card.tagsEmpty'),
    onDone: async ({ tags, cancelled }) => {
      const same = tags.length === original.length
        && tags.every((tag, i) => tag === original[i]);
      if (!cancelled && !same) {
        try {
          const fresh = await patch(`/api/library/demo/${id}`, { tags });
          if (fresh && typeof fresh === 'object') Object.assign(item, fresh);
        } catch (err) {
          toast(t('lib.toast.saveFail', { msg: err.message }), 'error');
        }
      }
      render();
    },
  });
}

/**
 * 行内编辑显示名 / 备注 / 日期。回车或失焦提交，Esc 取消。
 *
 * 标签不走这里：它是一组 chip，用 `openTagEditor`（回车加、退格删）。
 * 日期是原生 date 控件（值就是 YYYY-MM-DD，和后端列里的格式一致）。
 */
function startEdit(el) {
  const id = Number(el.dataset.id);
  const field = el.dataset.edit;
  const item = S.items.find((d) => d.id === id);
  if (!item) return;

  const isRemark = field === 'remark';
  const isDate = field === 'match_date';
  const current = isDate ? (item.match_date || '')
    : field === 'display_name' ? (item.display_name || '')
    : (item.remark || '');

  const input = document.createElement(isRemark ? 'textarea' : 'input');
  input.className = isRemark ? 'remark-input' : (isDate ? 'input date-input' : 'input');
  if (isRemark) input.rows = 3;
  if (isDate) input.type = 'date';
  input.value = current;
  if (!isRemark && !isDate) input.placeholder = item.filename;
  el.replaceWith(input);
  input.focus();
  if (!isRemark && !isDate) input.select();

  let done = false;
  const commit = async (save) => {
    if (done) return;
    done = true;
    if (save && input.value.trim() !== current.trim()) {
      const body = isDate ? { match_date: input.value || null }
        : { [field]: input.value };
      try {
        const fresh = await patch(`/api/library/demo/${id}`, body);
        // 服务端是唯一的口径（去重 / 截断 / 日期来源），所以别自己拼一份
        // 乐观结果：直接把它的那一行抄回来，卡片和列表不会各说一套。
        if (fresh && typeof fresh === 'object') Object.assign(item, fresh);
      } catch (err) {
        toast(t('lib.toast.saveFail', { msg: err.message }), 'error');
      }
    }
    render();
  };

  input.addEventListener('blur', () => commit(true));
  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') { ev.preventDefault(); commit(false); }
    if (ev.key === 'Enter' && (!isRemark || ev.ctrlKey || ev.metaKey)) {
      ev.preventDefault();
      commit(true);
    }
  });
}

// ── 操作 ──────────────────────────────────────────────────────────────────

/**
 * 排队提取。`force` 为真时忽略已有的 .csz 重新解析 demo。
 *
 * 不传 force 的话，已经有 .csz 的记录只会从那个文件重算元数据，便宜但完全不看
 * 采样设置。所以改了采样方式之后必须用 force，否则会「成功」地什么也没变。
 */
async function extractMany(ids, force = false) {
  if (!ids.length) return;
  try {
    const r = await post('/api/library/extract', { ids, force });
    // 后端会跳过已经有任务在跑的 demo（扫描的补漏和按钮点重复都会撞上），
    // 这时候说「已排队 0 个」会让人以为按钮坏了。
    if (!r.queued && r.already_queued) {
      toast(t('lib.toast.alreadyQueued', { n: r.already_queued }), 'ok');
    } else {
      toast(t(force ? 'lib.toast.queuedReparse' : 'lib.toast.queued', { n: r.queued }), 'ok');
    }
    openDrawer();
    startJobPolling();
    load();
  } catch (err) {
    toast(t('lib.toast.submitFail', { msg: err.message }), 'error');
  }
}

async function openInReplay(ids) {
  if (!ids.length) return;
  try {
    const r = await post('/api/library/open', { ids });
    if (r.queued) toast(t('lib.toast.notExtracted', { n: r.queued }), 'ok');
    window.location.href = r.replay_url;
  } catch (err) {
    toast(t('lib.toast.openFail', { msg: err.message }), 'error');
  }
}

// ── 删除 ─────────────────────────────────────────────────────────────────
//
// 单个删除和批量删除走同一个对话框：库记录一定删，原始 .dem 默认保留，
// 勾上「同时移走原始 .dem」才连文件一起处理。默认值必须是不动文件，
// 库记录扫描一次就回来了，删掉的 400 MB 录像不一定还能再下到。
//
// 删除是一条记录的事：库里自己的文件（.csz / 缩略图 / AI 缓存 / demos 副本）
// 跟着走，库文件夹之外的文件一律不碰。以前页脚还有个「同时移走原始 .dem」的
// 勾选，现在连这个选项一起没了：库不管理用户自己的 demo。

/** 删除对话框当前等待的 resolve；关闭对话框时一定要调用它，否则 Promise 悬空。 */
let _deleteResolve = null;

function closeDeleteModal(value) {
  $('delete-modal').classList.add('hidden');
  $('btn-del-confirm').onclick = null;
  const resolve = _deleteResolve;
  _deleteResolve = null;
  if (resolve) resolve(value);
}

/** 弹出删除确认。用户确认时 resolve(true)，取消或直接关掉是 null / false。 */
function askDelete(ids) {
  // 选择可以跨页（切换分页/筛选都不清空 S.selected），而 S.items 只有当前页，
  // 所以找得到的和找不到的必须分开算，否则体积和「已提取」数量会静默偏小；
  // 不在当前页的那几条按 id 单独列出，体积只按已知的估算。
  const known = ids.map((id) => S.items.find((d) => d.id === id)).filter(Boolean);
  const offPage = ids.filter((id) => !S.items.some((d) => d.id === id));
  const bytes = known.reduce((n, d) => n + (d.file_size || 0), 0);
  const ready = known.filter((d) => d.status === 'ready').length;

  $('delete-title').textContent =
    ids.length === 1 ? t('lib.delete.titleOne') : t('lib.delete.titleMany', { n: ids.length });

  $('delete-body').innerHTML = `
    <div class="del-lead">${t('lib.delete.lead')}</div>
    <div class="del-list">
      <div class="del-row"><span class="k">${t('lib.delete.rawFile')}</span>
        <span class="v">${offPage.length ? '≥ ' : ''}${fmtSize(bytes)}</span></div>
    </div>
    ${ready ? `<div class="del-note warn">${t('lib.delete.noteReady', { n: ready })}</div>` : ''}
    ${offPage.length ? `<div class="del-note">${t('lib.delete.noteOffPage', { n: offPage.length })}</div>` : ''}
    <div class="del-names">${[
      ...known.map((d) => esc(d.display_name || d.filename)),
      ...offPage.map((id) => t('lib.delete.offPageItem', { id })),
    ].map((n) => `<div>${n}</div>`).join('')}</div>`;

  const confirm = $('btn-del-confirm');
  confirm.textContent = t('lib.delete.confirm');

  $('delete-modal').classList.remove('hidden');
  confirm.focus();

  return new Promise((resolve) => {
    _deleteResolve = resolve;
    confirm.onclick = () => closeDeleteModal(true);
  });
}

async function doDelete(ids) {
  let ok = 0, fail = 0, busy = 0;
  for (const id of ids) {
    try {
      await api(`/api/library/demo/${id}`, { method: 'DELETE' });
      S.selected.delete(id);
      ok++;
    } catch (err) {
      fail++;
      if (/占用/.test(err.message)) busy++;
    }
  }
  const bits = [t('lib.delete.done', { n: ok })];
  if (fail) bits.push(t(busy ? 'lib.toast.failedBusy' : 'lib.toast.failed', { n: fail }));
  toast(bits.join(t('lib.toast.sep')), fail ? 'error' : 'ok');
  load();
}

async function deleteOne(id) {
  const ok = await askDelete([id]);
  if (!ok) return;
  await doDelete([id]);
}

async function deleteSelected() {
  const ids = [...S.selected];
  if (!ids.length) return;
  const ok = await askDelete(ids);
  if (!ok) return;
  await doDelete(ids);
}

// ── 存储管理 ─────────────────────────────────────────────────────────────
//
// 设置里的「存储管理」列出当前库里每个缓存目录占了多少，并允许整类清掉。
// 清 .csz / 缩略图 / 头像都要连库里的路径一起清，那半边在 app/storage.py，
// 这里只管显示和确认。
//
// 原始 .dem 不在这些缓存里：库只记录它指向哪儿，删一场录像是一次针对单个
// demo 的决定，在库里做，不是清缓存。

let STORAGE = null;

function sizeText(bytes) {
  return bytes > 0 ? fmtSize(bytes) : '0 B';
}

function storageRowHTML(e) {
  const action = e.removable
    ? `<button class="btn-mini" data-clean="${esc(e.key)}">${t('lib.clean.action')}</button>`
    : '';
  return `
  <div class="storage-row">
    <div class="storage-main">
      <div class="storage-label">${esc(storageLabel(e))}</div>
      <div class="storage-note">${esc(storageNote(e))}</div>
    </div>
    <div class="storage-size">
      <span class="n">${sizeText(e.bytes)}</span>
      <span class="l">${e.files ? t('lib.storage.files', { n: e.files }) : t('lib.storage.empty')}</span>
    </div>
    ${action}
  </div>`;
}

function renderStorage(data) {
  STORAGE = data;
  $('storage-note').textContent = t('lib.storage.total', {
    size: sizeText(data.total_bytes), dir: data.data_dir,
  });
  const demos = data.demos || { count: 0, bytes: 0 };
  $('storage-list').innerHTML =
    (data.entries || []).map(storageRowHTML).join('') + `
  <div class="storage-row static">
    <div class="storage-main">
      <div class="storage-label">${t('lib.storage.rawDemos')}</div>
      <div class="storage-note">${t('lib.storage.rawDemosNote')}</div>
    </div>
    <div class="storage-size">
      <span class="n">${sizeText(demos.bytes)}</span>
      <span class="l">${t('lib.storage.count', { n: demos.count })}</span>
    </div>
  </div>`;
}

async function loadStorage() {
  try {
    renderStorage(await api('/api/library/storage'));
  } catch (err) {
    $('storage-note').textContent = t('lib.storage.statFail', { msg: err.message });
    $('storage-list').innerHTML = '';
  }
}

/** 清理确认；resolve true 表示确认，取消或直接关掉是 null。 */
let _cleanResolve = null;

function closeCleanModal(value) {
  $('clean-modal').classList.add('hidden');
  $('btn-clean-confirm').onclick = null;
  const resolve = _cleanResolve;
  _cleanResolve = null;
  if (resolve) resolve(value);
}

function askClean(key) {
  const entry = ((STORAGE && STORAGE.entries) || []).find((e) => e.key === key);
  if (!entry) return Promise.resolve(null);

  $('clean-title').textContent = t('lib.clean.titleWith', { name: storageLabel(entry) });
  $('clean-body').innerHTML = `
    <div class="del-lead">${t('lib.clean.lead', { n: entry.files, size: sizeText(entry.bytes) })}</div>
    <div class="del-list">
      <div class="del-row"><span class="k">${t('lib.clean.dir')}</span>
        <span class="v">${esc(entry.path)}</span></div>
      <div class="del-row"><span class="k">${t('lib.clean.after')}</span>
        <span class="v">${esc(storageNote(entry))}</span></div>
    </div>`;
  $('clean-modal').classList.remove('hidden');
  $('btn-clean-confirm').focus();

  return new Promise((resolve) => {
    _cleanResolve = resolve;
    $('btn-clean-confirm').onclick = () => closeCleanModal(true);
  });
}

async function cleanCache(key) {
  if (await askClean(key) !== true) return;
  try {
    const r = await post('/api/library/storage/clean', { targets: [key] });
    renderStorage(r.overview || {});
    const res = (r.cleaned || {})[key] || {};
    const failed = (res.errors || []).length;
    const tail = failed ? t('lib.toast.failedTail', { n: failed }) : '';
    toast(t('lib.clean.done', { n: res.files || 0, size: sizeText(res.bytes) }) + tail,
          failed ? 'error' : 'ok');
    // .csz 清掉后库里的状态变了，列表要跟着走。
    load();
  } catch (err) {
    toast(t('lib.toast.cleanFail', { msg: err.message }), 'error');
  }
}

async function scanNow() {
  const btn = $('btn-scan');
  btn.disabled = true;
  try {
    const r = await post('/api/library/watch/scan', { force: true });
    toast(t('lib.toast.scanStarted'));
    openDrawer();
    startJobPolling();
    pollJobUntilDone(r.job_id, (job) => {
      if (job.state === 'done') {
        const s = job.result || {};
        const found = t('lib.toast.scanFound', { scanned: s.scanned || 0, registered: s.registered || 0 });
        const extra = s.errors && s.errors.length ? t('lib.toast.failedTail', { n: s.errors.length }) : '';
        // 上次被中断、这次补上的
        const back = s.recovered ? t('lib.toast.scanRecovered', { n: s.recovered }) : '';
        // auto_extract 关掉时扫描只入库不提取，不说清楚用户会以为卡住了
        const tail = (s.new_ids && s.new_ids.length && !s.extracted)
          ? t('lib.toast.autoExtractOff')
          : '';
        toast(t('lib.toast.scanDone', { detail: `${found}${back}${extra}${tail}` }), 'ok');
        load();
      }
    });
  } catch (err) {
    toast(t('lib.toast.scanFail', { msg: err.message }), 'error');
  } finally {
    btn.disabled = false;
  }
}

// ── 上传 ──────────────────────────────────────────────────────────────────
//
// 拖进来或选中的文件走一次 XHR：fetch 没有上传进度，几百 MB 的 demo 没个
// 进度条看着就像卡死了。服务端边写边算 md5，所以响应回来的时候就已经知道
// 「这份内容之前入过库没有」：重复的不会再复制一份，也不会再解析一遍。

let UPLOADING = false;

/** 结果标签 [文案 key, class]，按接口给的 status 查。 */
const UPLOAD_TAGS = {
  imported: ['lib.upload.tagNew', 'ok'],
  duplicate: ['lib.upload.tagDup', 'dup'],
  partial: ['lib.upload.tagPartial', 'dup'],
  rejected: ['lib.upload.tagRejected', 'bad'],
  failed: ['lib.upload.tagFailed', 'bad'],
};

/** 一个文件的结果：名字 + 一行说明（体积 / 重复说明 / 出错原因）+ 标签。 */
function uploadRowHTML(item) {
  const [key, cls] = UPLOAD_TAGS[item.status] || UPLOAD_TAGS.failed;
  const demos = item.demos || [];
  const notes = [];
  if (item.size) notes.push(fmtSize(item.size));
  if (item.reason) notes.push(esc(item.reason));
  if (demos.length > 1) notes.push(t('lib.upload.members', { n: demos.length }));
  for (const d of demos) {
    if (d.status === 'duplicate') {
      const ex = d.existing || {};
      notes.push(t('lib.upload.existsAt', {
        name: esc(ex.name || d.name),
        status: esc(statusText({ status: ex.status, status_label: ex.status_label })),
      }));
    } else if (d.status === 'failed' && d.reason) {
      notes.push(esc(d.reason));
    }
  }
  return `<div class="upload-row">
    <div class="upload-main">
      <div class="upload-name">${esc(item.name)}</div>
      ${notes.length ? `<div class="upload-sub">${notes.join('<br>')}</div>` : ''}
    </div>
    <span class="u-tag ${cls}">${t(key)}</span>
  </div>`;
}

function uploadPendingHTML(file) {
  return `<div class="upload-row">
    <div class="upload-main">
      <div class="upload-name">${esc(file.name)}</div>
      <div class="upload-sub">${fmtSize(file.size)}</div>
    </div>
    <span class="u-tag wait">${t('lib.upload.tagWaiting')}</span>
  </div>`;
}

function setUploadBar(frac) {
  $('upload-bar').classList.remove('hidden');
  $('upload-bar-fill').style.width = `${Math.round(Math.min(1, Math.max(0, frac)) * 100)}%`;
}

function openUploadModal(files) {
  $('upload-list').innerHTML = files.map(uploadPendingHTML).join('');
  $('upload-msg').className = 'inline-msg';
  $('upload-msg').textContent = t('lib.upload.uploading', { n: files.length });
  setUploadBar(0);
  $('upload-modal').classList.remove('hidden');
}

/**
 * 一次请求传完这批文件。用 XHR 而不是 fetch，只为 upload.onprogress。
 * 服务端在响应里逐个文件报结果，所以这里只解析、不重试。
 */
function uploadRequest(body, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/library/upload');
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total) onProgress(ev.loaded / ev.total);
    };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* 非 JSON 的错误页 */ }
      if (xhr.status >= 200 && xhr.status < 300 && data) return resolve(data);
      reject(new Error((data && data.error) || `${xhr.status} ${xhr.statusText}`));
    };
    xhr.onerror = () => reject(new Error(t('lib.upload.netFail')));
    xhr.send(body);
  });
}

function renderUploadResult(data) {
  const items = data.items || [];
  $('upload-list').innerHTML = items.length
    ? items.map(uploadRowHTML).join('')
    : `<div class="dim" style="font-size:12px">${t('lib.upload.none')}</div>`;
  $('upload-bar').classList.add('hidden');

  const bad = (data.rejected || 0) + (data.failed || 0);
  const bits = [];
  if (data.imported) bits.push(t('lib.upload.doneNew', { n: data.imported }));
  if (data.duplicates) bits.push(t('lib.upload.doneDup', { n: data.duplicates }));
  if (bad) bits.push(t('lib.upload.doneBad', { n: bad }));
  toast(bits.join(t('lib.toast.sep')) || t('lib.upload.none'), bad ? 'error' : 'ok');

  const msg = $('upload-msg');
  msg.className = `inline-msg ${bad ? 'err' : 'ok'}`;
  let note = '';
  if (data.queued) note = t('lib.upload.queued', { n: data.queued });
  else if (data.imported && data.already_queued) {
    note = t('lib.toast.alreadyQueued', { n: data.already_queued });
  }
  if (data.truncated) {
    note = [note, t('lib.upload.truncated', { n: data.truncated })]
      .filter(Boolean).join(t('lib.toast.sep'));
  }
  msg.textContent = note;

  if (data.imported) load();
  // 不主动弹任务抽屉：抽屉从右边盖过来，正好压住这个弹窗的最后一行和结果标签，
  // 用户看到的是「上传完成了，但结果呢」。顶栏的角标已经在涨，要看得自己点开。
  if (data.queued) startJobPolling();
}

async function uploadFiles(list) {
  const files = [...(list || [])].filter(Boolean);
  if (!files.length) return;
  if (UPLOADING) return toast(t('lib.upload.busy'), 'error');

  UPLOADING = true;
  $('btn-upload').disabled = true;
  $('btn-upload-more').disabled = true;
  openUploadModal(files);
  const body = new FormData();
  files.forEach((f) => body.append('files', f, f.name));
  try {
    renderUploadResult(await uploadRequest(body, setUploadBar));
  } catch (err) {
    $('upload-bar').classList.add('hidden');
    $('upload-msg').className = 'inline-msg err';
    $('upload-msg').textContent = err.message;
    toast(t('lib.upload.failToast', { msg: err.message }), 'error');
  } finally {
    UPLOADING = false;
    $('btn-upload').disabled = false;
    $('btn-upload-more').disabled = false;
  }
}

/** 整页拖拽：只有真拖了文件才接管，拖一段文字不会弹出提示。 */
function bindDropZone() {
  const overlay = $('drop-overlay');
  let depth = 0;
  const hasFiles = (ev) => {
    const types = ev.dataTransfer && ev.dataTransfer.types;
    return !!types && [...types].includes('Files');
  };
  window.addEventListener('dragenter', (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    depth += 1;
    overlay.classList.remove('hidden');
  });
  window.addEventListener('dragover', (ev) => {
    if (hasFiles(ev)) ev.preventDefault();
  });
  window.addEventListener('dragleave', () => {
    if (!depth) return;
    depth -= 1;
    if (!depth) overlay.classList.add('hidden');
  });
  window.addEventListener('drop', (ev) => {
    if (!hasFiles(ev)) return;
    ev.preventDefault();
    depth = 0;
    overlay.classList.add('hidden');
    uploadFiles(ev.dataTransfer.files);
  });
}

// ── 任务抽屉 ──────────────────────────────────────────────────────────────

function openDrawer() {
  $('activity-drawer').classList.remove('hidden');
  // 「一键分析」和回放页/玩家页点出来的 AI 任务跑在**别的**队列里，所以抽屉
  // 打开时必须重新拉一次：只靠库页面自己的动作触发轮询，会看不到那些任务。
  startJobPolling();
}

//: 四条队列状态之外，另有 paused / cancelling 两个非终态。前端所有
//: “还在跑吗”的判断都走这里，别只认 queued/running。
const JOB_ACTIVE_STATES = new Set(['queued', 'running', 'paused', 'cancelling']);
const jobActive = (job) => Boolean(job && JOB_ACTIVE_STATES.has(job.state));

const JOB_QUEUE_ORDER = ['extract', 'ai', 'analysis'];
const JOB_QUEUE_LABEL = {
  extract: 'lib.job.queue.extract',
  ai: 'lib.job.queue.ai',
  analysis: 'lib.job.queue.analysis',
};
const jobQueueLabel = (queue) =>
  (JOB_QUEUE_LABEL[queue] ? t(JOB_QUEUE_LABEL[queue]) : (queue || t('lib.job.queue.unknown')));
const jobQueueIndex = (queue) => {
  const i = JOB_QUEUE_ORDER.indexOf(queue);
  return i < 0 ? JOB_QUEUE_ORDER.length : i;
};

const JOB_STATE_LABEL = {
  queued: 'lib.job.queued',
  running: 'lib.job.running',
  paused: 'lib.job.state.paused',
  pausing: 'lib.job.state.pausing',
  cancelling: 'lib.job.state.cancelling',
  done: 'lib.job.done',
  error: 'lib.job.error',
  cancelled: 'lib.job.cancelled',
};

/** The state we show: a pause request on a running job reads "pausing". */
function jobVisualState(job) {
  if (job.state === 'running' && job.pause_requested) return 'pausing';
  return job.state;
}

function jobStateLabel(job) {
  const key = JOB_STATE_LABEL[jobVisualState(job)];
  return key ? t(key) : (job.step || job.state || '');
}

function jobControlButton(job, action, labelKey, opts = {}) {
  const label = t(labelKey);
  const disabled = S.jobBusy.has(job.id) || Boolean(opts.disabled);
  const cls = `job-act${opts.icon ? ' icon' : ''}${opts.danger ? ' danger' : ''}`;
  const inside = opts.icon
    ? `<span aria-hidden="true">${opts.glyph || ''}</span>`
    : esc(label);
  return `<button type="button" class="${cls}" data-job-act="${action}" data-job-id="${esc(job.id)}" title="${esc(label)}" aria-label="${esc(label)}"${disabled ? ' disabled' : ''}>${inside}</button>`;
}

function jobCardHTML(job, queuePos = null) {
  const visual = jobVisualState(job);
  const can = job.can || {};
  const queue = job.queue || 'unknown';
  const queueClass = JOB_QUEUE_LABEL[queue] ? queue : 'unknown';
  const pct = job.progress != null
    ? Math.max(0, Math.min(100, Math.round(Number(job.progress) * 100)))
    : null;
  const showBar = pct != null && ['running', 'paused', 'cancelling', 'pausing'].includes(visual);
  const actions = [];
  if (job.state === 'queued' && queuePos) {
    actions.push(jobControlButton(job, 'up', 'lib.job.action.up',
      { icon: true, glyph: '↑', disabled: queuePos.index <= 1 }));
    actions.push(jobControlButton(job, 'down', 'lib.job.action.down',
      { icon: true, glyph: '↓', disabled: queuePos.index >= queuePos.total }));
  }
  if (can.resume) actions.push(jobControlButton(job, 'resume', 'lib.job.action.resume'));
  if (can.pause) actions.push(jobControlButton(job, 'pause', 'lib.job.action.pause'));
  if (can.cancel) actions.push(jobControlButton(job, 'cancel', 'lib.job.action.cancel',
    { danger: true }));

  return `<article class="job-card state-${esc(visual)} q-${esc(queueClass)}" data-job-id="${esc(job.id)}">
    <div class="job-card-head">
      <span class="job-kind q-${esc(queueClass)}">${esc(jobQueueLabel(job.queue))}</span>
      <span class="job-label" title="${esc(job.label)}">${esc(job.label)}</span>
      <span class="job-state">${esc(jobStateLabel(job))}</span>
    </div>
    <div class="job-step">${esc(job.error || job.step || '')}</div>
    ${visual === 'paused'
      ? `<div class="job-paused-note">${esc(t('lib.job.pausedHint'))}</div>` : ''}
    ${showBar ? `<div class="job-bar"><i style="width:${pct}%"></i></div>` : ''}
    <div class="job-foot">
      ${queuePos
        ? `<span class="job-rank">${esc(t('lib.job.rank', { n: queuePos.index, total: queuePos.total }))}</span>`
        : ''}
      <span class="job-elapsed">${esc(t('lib.job.elapsed', { s: job.elapsed }))}</span>
      <span class="spacer"></span>
      <span class="job-actions">${actions.join('')}</span>
    </div>
  </article>`;
}

function jobSectionHTML(key, count, body, note = '') {
  const sectionLabels = {
    active: t('lib.job.section.active'),
    paused: t('lib.job.section.paused'),
    queued: t('lib.job.section.queued'),
    finished: t('lib.job.section.finished'),
  };
  return `<section class="job-section" data-job-section="${key}">
    <div class="job-section-head">
      <span>${esc(sectionLabels[key] || key)}</span>
      <span class="job-section-count">${count}</span>
      ${note ? `<span class="job-section-note">${esc(note)}</span>` : ''}
    </div>
    <div class="job-section-body">${body}</div>
  </section>`;
}

function renderJobs(jobs) {
  const list = $('job-list');
  if (!list) return;
  const all = jobs || [];
  const active = all.filter((j) => j.state === 'running' || j.state === 'cancelling');
  const paused = all.filter((j) => j.state === 'paused');
  const queued = all.filter((j) => j.state === 'queued');
  const finished = all.filter((j) => !jobActive(j));

  const live = $('job-live');
  if (live) live.classList.toggle('on', active.length > 0);
  const summary = $('job-summary');
  if (summary) {
    summary.textContent = (active.length + paused.length + queued.length) === 0
      ? t('lib.job.summaryIdle')
      : t('lib.job.summary', {
        running: active.length, paused: paused.length, queued: queued.length,
      });
  }

  if (!all.length) {
    list.innerHTML = `<div class="job-empty">
      <div class="job-empty-icon" aria-hidden="true">⚙</div>
      <div class="job-empty-title">${esc(t('lib.job.empty'))}</div>
      <div class="job-empty-sub">${esc(t('lib.job.emptyHint'))}</div>
    </div>`;
    return;
  }

  let html = '';
  if (active.length) {
    html += jobSectionHTML('active', active.length,
      active.map((j) => jobCardHTML(j)).join(''));
  }
  if (paused.length) {
    html += jobSectionHTML('paused', paused.length,
      paused.map((j) => jobCardHTML(j)).join(''));
  }
  if (queued.length) {
    // 队列顺序由后端给好：同一队列内 priority 越大越前，seq 做稳定次序。
    // 前端只在同队列里交换，不允许把 AI 任务“拖到”提取任务前面制造假象。
    const queues = [...new Set(queued.map((j) => j.queue || 'unknown'))]
      .sort((a, b) => jobQueueIndex(a) - jobQueueIndex(b));
    const lanes = queues.map((queue) => {
      const qjobs = queued.filter((j) => (j.queue || 'unknown') === queue);
      const cards = qjobs.map((j, i) => jobCardHTML(j, {
        index: i + 1, total: qjobs.length,
      })).join('');
      return `<div class="job-lane">
          <span class="job-lane-dot q-${esc(queue)}"></span>
          <span>${esc(jobQueueLabel(queue))}</span>
          <span class="job-lane-count">${qjobs.length}</span>
        </div>${cards}`;
    }).join('');
    html += jobSectionHTML('queued', queued.length, lanes, t('lib.job.reorderHint'));
  }
  if (finished.length) {
    html += jobSectionHTML('finished', finished.length,
      finished.map((j) => jobCardHTML(j)).join(''));
  }
  list.innerHTML = html;
}

async function handleJobAction(action, jobId) {
  if (S.jobBusy.has(jobId)) return;
  const job = (S.jobs || []).find((j) => j.id === jobId);
  if (!job) return;

  S.jobBusy.add(jobId);
  try {
    if (action === 'up' || action === 'down') {
      const queue = job.queue;
      const sameQueue = (S.jobs || []).filter(
        (j) => j.state === 'queued' && j.queue === queue,
      );
      const i = sameQueue.findIndex((j) => j.id === jobId);
      const swap = action === 'up' ? i - 1 : i + 1;
      if (i < 0 || swap < 0 || swap >= sameQueue.length) return;
      [sameQueue[i], sameQueue[swap]] = [sameQueue[swap], sameQueue[i]];
      renderJobs(S.jobs);
      await post('/api/library/jobs/reorder', {
        queue, ids: sameQueue.map((j) => j.id),
      });
    } else {
      renderJobs(S.jobs);
      if (action === 'cancel') {
        await post(`/api/library/jobs/${encodeURIComponent(jobId)}/cancel`);
      } else if (action === 'pause') {
        await post(`/api/library/jobs/${encodeURIComponent(jobId)}/pause`);
      } else if (action === 'resume') {
        await post(`/api/library/jobs/${encodeURIComponent(jobId)}/resume`);
      }
    }
    await refreshJobs();
  } catch (err) {
    toast(err.message || String(err), 'error');
    await refreshJobs();
  } finally {
    S.jobBusy.delete(jobId);
    renderJobs(S.jobs || []);
  }
}

async function refreshJobs() {
  try {
    const r = await api('/api/library/jobs');
    const jobs = r.jobs || [];
    S.jobs = jobs;
    renderJobs(jobs);
    const pending = r.pending || 0;
    const badge = $('job-badge');
    badge.textContent = pending;
    badge.classList.toggle('hidden', pending === 0);

    // 有任务完成时刷新列表（签名变化 = 状态变了）。AI 批量分析也是任务，
    // 所以「还有几场没缓存」的数字跟着一起刷新。取消也会改变库里的提取状态，
    // 所以要一起算进来（用户取消提取后卡片要回到“待入库”）。
    const sig = jobs.map((j) =>
      `${j.id}:${j.state}:${j.pause_requested ? 1 : 0}:${j.cancel_requested ? 1 : 0}`).join('|');
    if (S.lastJobSig && sig !== S.lastJobSig) {
      const finished = jobs.some((j) =>
        j.state === 'done' || j.state === 'error' || j.state === 'cancelled');
      if (finished) {
        load({ keepSelection: true });
        loadAnalysisStatus();
      }
    }
    S.lastJobSig = sig;

    if (pending === 0) stopJobPolling();
    return r;
  } catch { return { jobs: S.jobs || [], pending: 0 }; }
}

function startJobPolling() {
  if (S.jobPoll) return;
  S.jobPoll = setInterval(refreshJobs, 1500);
  refreshJobs();
}

function stopJobPolling() {
  clearInterval(S.jobPoll);
  S.jobPoll = null;
}

function pollJobUntilDone(jobId, onEach) {
  const timer = setInterval(async () => {
    try {
      const job = await api(`/api/library/jobs/${jobId}`);
      onEach && onEach(job);
      if (['done', 'error', 'cancelled'].includes(job.state)) clearInterval(timer);
    } catch { clearInterval(timer); }
  }, 1200);
}

// ── 仓库里缺的东西：AI 权重 / 地图几何 ───────────────────────────────────────
//
// 干净检出之后有两样东西一定不在：
//
//   models/                     两份 .pt 权重，665 MB，不进 git（要下载）
//   maps/optimized_obj_files/   仓库只带 .obj.zip，解压后 943 MB（要解压）
//
// 两件事的形状一模一样，所以只有一份实现：查本地状态，缺了就显形，按钮排一
// 个后台任务，轮询到结束，再查一遍。进度不另造接口：任务就在 jobs 队列里，
// 顶栏「任务」抽屉看到的是同一个。
//
//   GET  /api/ai/models             POST /api/ai/models/download      下载权重
//   GET  /api/library/maps          POST /api/library/maps/extract    解压地图
//
// "缺没缺"一律由后端判断（路径表 / zip 清单都在 Python 那边），这里不抄一份，
// 抄了换版本就会漂移。

/**
 * 一条"仓库里缺文件"的横幅。
 *
 * cfg:
 *   ids        五个元素的 id（横幅 / 说明 / 进度条 / 进度条填充 / 按钮）
 *   jobKey     状态对象里放最近那个任务的字段名（`download` / `extract`）
 *   loadState  () => Promise<状态>，状态里有 ok / missing
 *   submitJob  () => Promise<{job_id}>，排一个后台任务
 *   describe   状态 => 一句"缺什么"
 *   texts      { running, queued, preparing, done, failed } 五个 i18n 键
 */
function setupBanner(cfg) {
  const st = { state: null, job: null };
  const el = (key) => $(cfg.ids[key]);

  function render() {
    const box = el('box');
    if (!box) return;
    const state = st.state || { ok: true, missing: [] };
    const job = state[cfg.jobKey];
    const running = jobActive(job);
    const failed = Boolean(job && job.state === 'error' && !state.ok);
    const missing = state.missing || [];

    // 齐了、也没在跑、上次也没失败 → 整条横幅不出现
    box.classList.toggle('hidden', !missing.length && !running && !failed);

    let detail;
    if (running) {
      const pct = job.progress != null ? ` ${Math.round(job.progress * 100)}%` : '';
      // 后端 step 里已经带了"第几个文件 / 处理到多少字节"，直接显示，不重复翻译
      const stateText = job.state === 'paused'
        ? t('lib.job.state.paused')
        : job.state === 'cancelling'
          ? t('lib.job.state.cancelling')
          : job.pause_requested
            ? t('lib.job.state.pausing')
            : t(cfg.texts.running);
      detail = `${stateText}${pct} · ${job.step || t(cfg.texts.queued)}`;
    } else if (failed) {
      detail = t(cfg.texts.failed, { msg: job.error || job.step || '' });
    } else {
      detail = cfg.describe(state);
    }
    el('detail').textContent = detail;

    const bar = el('bar');
    const showBar = Boolean(running && job.progress != null);
    bar.classList.toggle('hidden', !showBar);
    if (showBar) el('fill').style.width = `${Math.round(job.progress * 100)}%`;

    el('btn').disabled = running;
  }

  async function load() {
    try {
      st.state = await cfg.loadState();
    } catch {
      return;   // 老版本后端 / 网络抖动：横幅不出现，页面照常用
    }
    render();
    const job = st.state && st.state[cfg.jobKey];
    if (job && jobActive(job)) watch(job.id);
  }

  function watch(jobId) {
    if (st.job === jobId) return;   // 已经有人在看这个任务了
    st.job = jobId;
    pollJobUntilDone(jobId, (job) => {
      if (st.state) st.state[cfg.jobKey] = job;
      render();
      if (!['done', 'error', 'cancelled'].includes(job.state)) return;
      st.job = null;
      if (job.state === 'done') toast(t(cfg.texts.done), 'ok');
      else if (job.state === 'error') {
        toast(t(cfg.texts.failed, { msg: job.error || job.step }), 'error');
      }
      load();   // 再查一遍本地状态：横幅该消失就消失，该留着报错就留着
    });
  }

  async function submit() {
    const btn = el('btn');
    btn.disabled = true;
    // 先给一个"已经在动"的反馈：排进队列到真正开始之间还有几秒
    if (st.state) {
      st.state[cfg.jobKey] = {
        state: 'queued', step: t(cfg.texts.preparing), progress: null,
      };
      render();
    }
    try {
      const r = await cfg.submitJob();
      if (r.job_id) {
        watch(r.job_id);
        startJobPolling();   // 顶栏的任务角标 / 抽屉同步动起来
      } else {
        await load();        // 其实已经齐了
      }
    } catch (err) {
      btn.disabled = false;
      toast(t(cfg.texts.failed, { msg: err.message }), 'error');
      load();
    }
  }

  function bind() {
    const btn = el('btn');
    if (btn) btn.onclick = submit;
  }

  return { load, render, watch, submit, bind };
}

//: 缺 AI 权重（`app/ai/models.py::PINNED_WEIGHTS` 里那两份 .pt）。
const MODEL_BANNER = setupBanner({
  ids: {
    box: 'model-banner', detail: 'model-detail', bar: 'model-bar',
    fill: 'model-bar-fill', btn: 'btn-download-models',
  },
  jobKey: 'download',
  loadState: () => api('/api/ai/models'),
  submitJob: () => post('/api/ai/models/download'),
  describe: (state) => t('lib.models.missing', { n: (state.missing || []).length }),
  texts: {
    running: 'lib.models.running',
    queued: 'lib.models.queued',
    preparing: 'lib.models.preparing',
    done: 'lib.models.done',
    failed: 'lib.models.failed',
  },
});

//: 缺地图几何（`maps/optimized_obj_files/*.obj.zip` 还没解压）。
const MAP_BANNER = setupBanner({
  ids: {
    box: 'map-banner', detail: 'map-detail', bar: 'map-bar',
    fill: 'map-bar-fill', btn: 'btn-extract-maps',
  },
  jobKey: 'extract',
  loadState: () => api('/api/library/maps'),
  submitJob: () => post('/api/library/maps/extract'),
  describe: (state) => t('lib.maps.missing', {
    n: (state.missing || []).length,
    // 只报"还没解压的那部分"，和上面"缺几个文件"是同一句话的口径
    size: sizeText(Math.max(0, (state.unpacked_bytes || 0) - (state.present_bytes || 0))),
  }),
  texts: {
    running: 'lib.maps.running',
    queued: 'lib.maps.queued',
    preparing: 'lib.maps.preparing',
    done: 'lib.maps.done',
    failed: 'lib.maps.failed',
  },
});

// ── 一键分析：传统 + AI 两份缓存一次补齐 ─────────────────────────────────────
//
// 回放页和两个统计页都是"点哪算哪"：一个回合冷分析十几秒，一整场几分钟。顶栏这个
// 按钮把库里还缺缓存的每一场排进后台（一场一场地算，中途点开回放最多等当前这一
// 场），算完就落盘。玩家索引页顶栏是**同一个按钮、同一批接口**：app/analysis.py
// 只有一份实现，两个入口不会一个补了传统、另一个没补。
//
// 状态来自 /api/library/analysis：它只碰文件系统，所以页面一打开就能问，不会为了
// 一个数字去加载模型。

async function loadAnalysisStatus() {
  let st = null;
  try {
    st = await api('/api/library/analysis');
  } catch {
    return null;   // 老后端 / 网络抖动：按钮留在默认态，页面照常用
  }
  renderAnalysisStatus(st);
  return st;
}

function renderAnalysisStatus(st) {
  const btn = $('btn-analyze-all');
  const badge = $('analysis-badge');
  if (!btn || !badge) return;
  const pending = Number(st.pending || 0);
  const job = st.job || null;
  const running = jobActive(job);

  badge.textContent = pending;
  badge.classList.toggle('hidden', pending <= 0);
  // 没有权重时也不禁掉按钮：点一下能补传统统计，AI 那半会写明跳过。
  btn.disabled = running || pending <= 0;
  if (running) {
    const pct = job.progress != null ? ` ${Math.round(job.progress * 100)}%` : '';
    const stateText = job.state === 'paused'
      ? t('lib.job.state.paused')
      : job.state === 'cancelling'
        ? t('lib.job.state.cancelling')
        : job.pause_requested
          ? t('lib.job.state.pausing')
          : t('common.analyze.running');
    btn.title = `${stateText}${pct} · ${job.step || ''}`;
    setAnalysisStat(job.progress, job.step);
    // 已经有一个在跑（比如上次打开页面时排的）：接着看它，不用再点一次。
    if (job.id) pollAnalysis(job.id);
  } else {
    btn.title = st.ai_ok === false
      ? t('common.analyze.noModels', { msg: st.reason || '' })
      : t('common.analyze.title');
    setAnalysisStat(null, '');
  }
}

function setAnalysisStat(pct, step) {
  const el = $('analysis-stat');
  if (!el) return;
  el.textContent = pct == null ? '' : t('common.analyze.pct', {
    n: Math.round(Number(pct) * 100),
  });
  el.title = step || '';
}

/** 跟着这个任务看到结束；同一个任务只挂一条轮询（页面加载和点击可能同时来）。 */
function pollAnalysis(jobId) {
  if (S.analysisJob === jobId) return;
  S.analysisJob = jobId;
  pollJobUntilDone(jobId, (job) => {
    if (jobActive(job)) {
      const pct = job.progress != null ? ` ${Math.round(job.progress * 100)}%` : '';
      const stateText = job.state === 'paused'
        ? t('lib.job.state.paused')
        : job.state === 'cancelling'
          ? t('lib.job.state.cancelling')
          : job.pause_requested
            ? t('lib.job.state.pausing')
            : t('common.analyze.running');
      $('btn-analyze-all').title = `${stateText}${pct} · ${job.step || ''}`;
      setAnalysisStat(job.progress, job.step);
      return;
    }
    S.analysisJob = null;
    setAnalysisStat(null, '');
    if (job.state === 'done') {
      const r = job.result || {};
      const failed = Number(r.failed || 0);
      const skipped = Number(r.ai_skipped || 0);
      let msg = t('common.analyze.done', { ok: r.ok || 0 })
        + t('common.analyze.parts', {
          trad: Number(r.trad_built || 0) + Number(r.trad_cached || 0),
          ai: Number(r.ai_built || 0) + Number(r.ai_cached || 0),
          ctrl: Number(r.map_control_built || 0) + Number(r.map_control_cached || 0),
        })
        + (failed ? t('common.analyze.failed', { n: failed }) : '')
        + (skipped ? t('common.analyze.skipped', { n: skipped }) : '');
      if (r.ai_off) msg += t('common.analyze.aiOff', { msg: r.ai_off });
      toast(msg, failed ? 'error' : 'ok');
      load({ keepSelection: true });
    } else if (job.state === 'error') {
      toast(t('common.analyze.fail', { msg: job.error || job.step }), 'error');
    }
    loadAnalysisStatus();
  });
}

async function analyzeAll() {
  const btn = $('btn-analyze-all');
  btn.disabled = true;
  try {
    const r = await post('/api/library/analysis/prewarm');
    if (!r.job_id) {
      toast(t('common.analyze.none'), 'ok');
      await loadAnalysisStatus();
      return;
    }
    toast(r.already
      ? t('common.analyze.already', { n: r.pending || 0 })
      : t('common.analyze.started', { n: r.queued || 0 }),
      r.already ? '' : 'ok');
    openDrawer();
    startJobPolling();
    pollAnalysis(r.job_id);
    loadAnalysisStatus();
  } catch (err) {
    toast(t('common.analyze.fail', { msg: err.message }), 'error');
    loadAnalysisStatus();
  }
}

// ── 设置弹窗 ──────────────────────────────────────────────────────────────

let CFG = null;

async function openSettings() {
  // Paint the modal first.  It used to await /api/library/config before the
  // first pixel, so a click made while an extraction was parsing looked like a
  // dead button.  The form fills in when the (now cheap) request comes back.
  $('settings-msg').textContent = t('lib.settings.loading');
  $('btn-save-settings').disabled = true;
  $('settings-modal').classList.remove('hidden');
  loadStorage();
  await fillSettings();
}

async function fillSettings() {
  try {
    CFG = await loadConfig();
  } catch (err) {
    $('settings-modal').classList.add('hidden');
    $('btn-save-settings').disabled = false;
    return toast(t('lib.toast.settingsFail', { msg: err.message }), 'error');
  }
  try {
    renderRoots();
    $('watched-players').value = (CFG.watched_players || []).join('\n');
    $('watch-enabled').checked = CFG.watch_enabled !== false;
    $('watch-interval').value = CFG.watch_interval_sec ?? 5;
    const s = CFG.sampling || {};
    $('sampling-mode').value = s.mode || 'tick';
    $('sampling-interval').value = s.interval ?? 0.25;
    $('sampling-stride').value = s.stride ?? 8;
    $('auto-extract').checked = CFG.auto_extract !== false;
    $('auto-ai').checked = CFG.auto_ai !== false;
    $('auto-map-control').checked = CFG.auto_map_control !== false;
    $('extract-workers').value = CFG.extract_workers ?? 1;
    $('copy-demo').checked = CFG.copy_demo === true;
    $('make-thumbnails').checked = CFG.make_thumbnails !== false;
    $('fetch-avatars').checked = CFG.fetch_avatars !== false;
    $('avatar-ttl').value = CFG.avatar_ttl_days ?? 7;
    renderAvatarStat(CFG.avatars || {});
    if (CFG.library) {
      $('library-hint').textContent = CFG.library.name;
      $('library-hint').title = CFG.library.root;
    }
    syncSamplingRows();
    $('settings-msg').textContent = '';
    loadSuggestions();
  } finally {
    $('btn-save-settings').disabled = false;
  }
}

function renderRoots() {
  const roots = CFG.watch_roots || [];
  $('watch-roots').innerHTML = roots.length ? roots.map((r, i) => `
    <div class="root-item ${r.enabled === false ? 'off' : ''}">
      <input type="checkbox" data-root-toggle="${i}" ${r.enabled === false ? '' : 'checked'}>
      <span class="rp">${esc(r.path)}</span>
      <span class="rd">${esc(sourceText(r.source || '本地'))} · ${t('lib.settings.depthSuffix', { n: r.depth ?? 2 })}</span>
      <button class="btn-mini" data-root-del="${i}">${t('common.action.remove')}</button>
    </div>`).join('')
    : `<div class="dim" style="font-size:12px">${t('lib.settings.noRoots')}</div>`;
}

async function loadSuggestions() {
  const box = $('suggest-list');
  try {
    const r = await api('/api/library/watch/suggest');
    const s = r.suggestions || [];
    const have = new Set((CFG.watch_roots || []).map((x) => x.path));
    const fresh = s.filter((x) => !have.has(x.path));
    box.innerHTML = fresh.length ? fresh.map((x) => `
      <div class="suggest-item">
        <span class="sc" style="color:var(--cyan-bright)">${esc(sourceText(x.source))}</span>
        <span class="sp">${esc(x.path)}</span>
        <span class="sc">${t('lib.settings.suggestCount', { n: x.demo_count })}${x.zip_count ? t('lib.settings.suggestZip', { n: x.zip_count }) : ''}</span>
        <button class="btn-mini" data-suggest-add="${esc(x.path)}" data-suggest-src="${esc(x.source)}">${t('common.action.add')}</button>
      </div>`).join('')
      : `<span class="dim" style="font-size:12px">${t('lib.settings.noSuggestions')}</span>`;
  } catch {
    box.innerHTML = `<span class="dim" style="font-size:12px">${t('lib.settings.suggestFail')}</span>`;
  }
}

function syncSamplingRows() {
  const mode = $('sampling-mode').value;
  $('row-interval').style.display = mode === 'interval' ? '' : 'none';
  $('row-stride').style.display = mode === 'stride' ? '' : 'none';
}

function renderAvatarStat(stats) {
  const known = stats.known || 0;
  if (!known) {
    $('avatar-cache-stat').textContent = t('lib.settings.noAvatarCache');
    return;
  }
  const failed = stats.error ? t('lib.settings.avatarFailTail', { n: stats.error }) : '';
  $('avatar-cache-stat').textContent =
    t('lib.settings.avatarCached', { ok: stats.ok || 0, total: known }) + failed;
}

async function addRoot(path, source, depth) {
  const msg = $('new-root-msg');
  msg.className = 'inline-msg';
  msg.textContent = t('lib.settings.checking');
  try {
    const info = await post('/api/library/watch/inspect', { path });
    if (!info.valid) {
      msg.className = 'inline-msg err';
      msg.textContent = info.error;
      return;
    }
    CFG.watch_roots = [...(CFG.watch_roots || []), {
      path: info.path, depth: depth ?? 2,
      source: source || '本地', enabled: true,
    }];
    msg.className = 'inline-msg ok';
    msg.textContent = t('lib.settings.rootAdded', { demos: info.demo_count, zips: info.zip_count });
    renderRoots();
    loadSuggestions();
  } catch (err) {
    msg.className = 'inline-msg err';
    msg.textContent = err.message;
  }
}

async function saveSettings() {
  const btn = $('btn-save-settings');
  btn.disabled = true;
  const msg = $('settings-msg');
  try {
    await put('/api/library/watch', {
      roots: CFG.watch_roots || [],
      enabled: $('watch-enabled').checked,
      interval: Number($('watch-interval').value) || 5,
    });
    const saved = await put('/api/library/config', {
      watched_players: $('watched-players').value
        .split(/[\n,]/).map((s) => s.trim()).filter(Boolean),
      sampling: {
        mode: $('sampling-mode').value,
        interval: Number($('sampling-interval').value) || 0.25,
        stride: Number($('sampling-stride').value) || 8,
      },
      auto_extract: $('auto-extract').checked,
      auto_ai: $('auto-ai').checked,
      auto_map_control: $('auto-map-control').checked,
      extract_workers: Number($('extract-workers').value),
      copy_demo: $('copy-demo').checked,
      make_thumbnails: $('make-thumbnails').checked,
      fetch_avatars: $('fetch-avatars').checked,
      avatar_ttl_days: Number($('avatar-ttl').value) || 7,
    });
    msg.className = 'inline-msg ok';
    msg.textContent = t('lib.settings.saved');
    $('settings-modal').classList.add('hidden');
    // 服务端已经按新名单重算了每条记录的 watched，卡片高亮立刻就是对的。
    const resynced = (saved && saved.watched_resynced) || {};
    toast(resynced.changed
      ? t('lib.settings.savedWatched', { n: resynced.changed })
      : t('lib.settings.savedToast'), 'ok');
    load();
  } catch (err) {
    msg.className = 'inline-msg err';
    msg.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

// ── 事件绑定 ──────────────────────────────────────────────────────────────

function bindEvents() {
  $('view-grid').onclick = () => { S.view = 'grid'; localStorage.setItem('csnet.view', 'grid'); render(); };
  $('view-list').onclick = () => { S.view = 'list'; localStorage.setItem('csnet.view', 'list'); render(); };

  let searchTimer = null;
  $('search').oninput = (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { S.q = e.target.value.trim(); S.offset = 0; load(); }, 250);
  };

  $('sort').onchange = (e) => { S.sort = e.target.value; S.offset = 0; load(); };
  $('filter-status').onchange = (e) => { S.status = e.target.value; S.offset = 0; load(); };
  $('filter-source').onchange = (e) => { S.source = e.target.value; S.offset = 0; load(); };
  $('filter-map').onchange = (e) => { S.map = e.target.value; S.offset = 0; load(); };
  $('filter-tag').onchange = (e) => { S.tag = e.target.value; S.offset = 0; load(); };
  $('filter-watched').onchange = (e) => { S.watchedOnly = e.target.checked; S.offset = 0; load(); };

  $('btn-clear-filters').onclick = () => {
    S.q = ''; S.status = ''; S.source = ''; S.map = ''; S.tag = '';
    S.watchedOnly = false; S.offset = 0;
    $('search').value = ''; $('filter-status').value = '';
    $('filter-source').value = ''; $('filter-map').value = '';
    $('filter-tag').value = '';
    $('filter-watched').checked = false;
    load();
  };

  $('btn-select-page').onclick = () => {
    const all = S.items.every((d) => S.selected.has(d.id));
    S.items.forEach((d) => all ? S.selected.delete(d.id) : S.selected.add(d.id));
    render();
  };
  $('btn-clear-selection').onclick = () => { S.selected.clear(); render(); };
  $('btn-extract-selected').onclick = () => extractMany([...S.selected]);
  $('btn-reextract-selected').onclick = () => extractMany([...S.selected], true);
  $('btn-load-analysis').onclick = () => openInReplay([...S.selected]);
  $('btn-delete-selected').onclick = deleteSelected;

  $('btn-scan').onclick = scanNow;
  $('btn-analyze-all').onclick = analyzeAll;
  $('btn-upload').onclick = () => $('file-input').click();
  $('btn-upload-more').onclick = () => $('file-input').click();
  $('file-input').onchange = (ev) => {
    const files = [...ev.target.files];
    // 清空 value，同一个文件再选一次也还会触发 change
    ev.target.value = '';
    uploadFiles(files);
  };
  bindDropZone();
  $('btn-settings').onclick = openSettings;
  MODEL_BANNER.bind();
  MAP_BANNER.bind();
  $('btn-activity').onclick = openDrawer;

  document.querySelectorAll('[data-close]').forEach((btn) => {
    btn.onclick = () => {
      const id = btn.dataset.close;
      // 两个确认框的关闭必须走各自的 close，否则等待中的 Promise 永远不 resolve。
      if (id === 'delete-modal') return closeDeleteModal(null);
      if (id === 'clean-modal') return closeCleanModal(null);
      $(id).classList.add('hidden');
    };
  });
  document.querySelectorAll('.modal').forEach((m) => {
    m.addEventListener('click', (ev) => {
      if (ev.target !== m) return;
      if (m.id === 'delete-modal') return closeDeleteModal(null);
      if (m.id === 'clean-modal') return closeCleanModal(null);
      m.classList.add('hidden');
    });
  });

  $('btn-save-settings').onclick = saveSettings;
  $('btn-add-root').onclick = () => {
    const path = $('new-root-path').value.trim();
    if (!path) return toast(t('lib.toast.pastePath'), 'error');
    addRoot(path, null, Number($('new-root-depth').value));
    $('new-root-path').value = '';
  };
  $('new-root-path').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') $('btn-add-root').click();
  });

  $('watch-roots').addEventListener('click', (ev) => {
    const del = ev.target.closest('[data-root-del]');
    if (del) {
      CFG.watch_roots.splice(Number(del.dataset.rootDel), 1);
      renderRoots();
      $('settings-msg').textContent = t('lib.settings.rememberSave');
      return;
    }
    const toggle = ev.target.closest('[data-root-toggle]');
    if (toggle) {
      CFG.watch_roots[Number(toggle.dataset.rootToggle)].enabled = toggle.checked;
      $('settings-msg').textContent = t('lib.settings.rememberSave');
    }
  });

  $('suggest-list').addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-suggest-add]');
    if (btn) addRoot(btn.dataset.suggestAdd, btn.dataset.suggestSrc, 2);
  });

  $('storage-list').addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-clean]');
    if (btn) cleanCache(btn.dataset.clean);
  });

  $('sampling-mode').onchange = syncSamplingRows;
  $('btn-clear-jobs').onclick = async () => {
    await post('/api/library/jobs/clear');
    refreshJobs();
  };
  $('job-list').addEventListener('click', (ev) => {
    const btn = ev.target.closest('button[data-job-act]');
    if (!btn || btn.disabled) return;
    handleJobAction(btn.dataset.jobAct, btn.dataset.jobId);
  });

  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      if (_menuEl) return closeRowMenu();
      closeDeleteModal(null);   // 没打开时是空操作
      closeCleanModal(null);
      document.querySelectorAll('.modal').forEach((m) => m.classList.add('hidden'));
      $('activity-drawer').classList.add('hidden');
      closeInspector();
    }
  });
}

// ── 启动 ──────────────────────────────────────────────────────────────────

async function init() {
  bindContent();
  bindEvents();
  $('sort').value = S.sort;
  await load();
  // 仓库里缺的东西（AI 权重 / 地图几何）各问一次本地状态，缺了就出横幅；
  // 顺手问一次"还有几场 Demo 没分析完"，顶栏那个按钮的角标就是它。
  await Promise.all([
    MODEL_BANNER.load(), MAP_BANNER.load(), loadAnalysisStatus(),
    // 顶栏的库名 / 换库入口：拿不到配置也不该拖住页面。
    loadConfig().catch(() => {}),
  ]);
  // 打开页面时后台可能还有任务在跑（比如上次的提取），把轮询接上
  const jobs = await refreshJobs();
  if (jobs.pending > 0) startJobPolling();
}

init();
