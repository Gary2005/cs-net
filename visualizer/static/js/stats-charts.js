/**
 * stats-charts.js — 比赛统计弹窗里的「按回合折线图」。
 *
 * 这里放展示层和指标分组定义；每个指标每个回合的值由 main.js 算好传进来。
 * 一个图里始终只有一条 Y 轴，范围取**当前已选选手**在当前指标上的 min/max（含 0）
 * 后取整到好看刻度；空选时用全员数据。这样换指标 / 换选手不会留下一根固定轴。
 *
 * 玩家颜色只跟选手下标走，不跟排序或队伍走：换指标、换视图（传统 / 经济 / AI）
 * 时同一个人始终保持同一条颜色，不会看一会儿就认错人。
 */

import { t } from './i18n/index.js';

/** 10 个在深色背景上互相分得开的折线色（不直接复用 CT / T 的语义色）。 */
export const TREND_PLAYER_COLORS = [
  '#6BAEFF', '#FF875F', '#47D2B0', '#F58BBE', '#B39DFF',
  '#F1D15F', '#55C9EA', '#FF6F7D', '#A6D75B', '#D3AD91',
];

export function trendPlayerColor(idx) {
  const n = Number(idx);
  if (Number.isInteger(n) && n >= 0 && n < TREND_PLAYER_COLORS.length) {
    return TREND_PLAYER_COLORS[n];
  }
  const hue = ((Number.isFinite(n) ? n : 0) * 137.5) % 360;
  return `hsl(${hue.toFixed(1)} 68% 66%)`;
}

/**
 * 指标定义。`kind` 决定格式：count → 整数，percent → 0..1 的比例显示成 %，
 * money → $。`signed` 只影响正数是否带 + 号；纵轴始终把 0 包进来，避免把
 * 小幅波动画成悬崖。
 *
 * 新 key 一律写进 i18n/replay.js；这里只存 key，不在展示层拼中文。
 */
export const TREND_GROUPS = {
  trad: [
    {
      id: 'combat', labelKey: 'replay.stats.chart.group.combat',
      metrics: [
        { id: 'kills', labelKey: 'replay.stats.metric.kills', descKey: 'replay.stats.chart.desc.kills', kind: 'count', integer: true },
        { id: 'deaths', labelKey: 'replay.stats.metric.deaths', descKey: 'replay.stats.chart.desc.deaths', kind: 'count', integer: true },
        { id: 'kill_diff', labelKey: 'replay.stats.chart.metric.killDiff', descKey: 'replay.stats.chart.desc.killDiff', kind: 'count', integer: true, signed: true },
        { id: 'enemy_kills', labelKey: 'replay.stats.chart.metric.enemyKills', descKey: 'replay.stats.chart.desc.enemyKills', kind: 'count', integer: true },
        { id: 'enemy_deaths', labelKey: 'replay.stats.chart.metric.enemyDeaths', descKey: 'replay.stats.chart.desc.enemyDeaths', kind: 'count', integer: true },
      ],
    },
    {
      id: 'damage', labelKey: 'replay.stats.chart.group.damage',
      metrics: [
        { id: 'damage', labelKey: 'replay.stats.metric.damage', descKey: 'replay.stats.chart.desc.damage', kind: 'count', integer: true },
        { id: 'damage_taken', labelKey: 'replay.stats.metric.damageTaken', descKey: 'replay.stats.chart.desc.damageTaken', kind: 'count', integer: true },
        { id: 'net_damage', labelKey: 'replay.stats.chart.metric.netDamage', descKey: 'replay.stats.chart.desc.netDamage', kind: 'count', integer: true, signed: true },
      ],
    },
    {
      id: 'opening', labelKey: 'replay.stats.chart.group.opening',
      metrics: [
        { id: 'first_kills', labelKey: 'replay.stats.col.firstKill', descKey: 'replay.stats.tip.firstKill', kind: 'count', integer: true },
        { id: 'first_deaths', labelKey: 'replay.stats.col.firstDeath', descKey: 'replay.stats.tip.firstDeath', kind: 'count', integer: true },
        { id: 'openers', labelKey: 'replay.stats.col.opener', descKey: 'replay.stats.chart.desc.openers', kind: 'count', integer: true },
        { id: 'side_kills', labelKey: 'replay.stats.col.sideKill', descKey: 'replay.stats.chart.desc.sideKills', kind: 'count', integer: true },
        { id: 'side_deaths', labelKey: 'replay.stats.col.sideDeath', descKey: 'replay.stats.chart.desc.sideDeaths', kind: 'count', integer: true },
        { id: 'smoke_kills', labelKey: 'replay.stats.col.smokeKill', descKey: 'replay.stats.chart.desc.smokeKills', kind: 'count', integer: true },
      ],
    },
  ],
  economy: [
    {
      id: 'loadout', labelKey: 'replay.stats.chart.group.economy',
      metrics: [
        { id: 'value', labelKey: 'replay.stats.chart.metric.playerValue', descKey: 'replay.stats.chart.desc.playerValue', kind: 'money', integer: false },
        { id: 'delta_avg', labelKey: 'replay.stats.chart.metric.deltaAvg', descKey: 'replay.stats.chart.desc.deltaAvg', kind: 'money', integer: false, signed: true },
      ],
    },
  ],
  ai: [
    {
      id: 'impact', labelKey: 'replay.stats.chart.group.aiImpact',
      metrics: [
        { id: 'round_impact', labelKey: 'replay.stats.ai.roundImpact', descKey: 'replay.stats.tip.roundImpact', kind: 'percent', signed: true },
        { id: 'kill_impact', labelKey: 'replay.stats.ai.killImpact', descKey: 'replay.stats.chart.desc.killImpact', kind: 'percent', signed: true, zeroWhenEmpty: 'kill_n' },
        { id: 'duel_score', labelKey: 'replay.stats.ai.duelScore', descKey: 'replay.stats.chart.desc.duelScore', kind: 'percent', signed: true, zeroWhenEmpty: 'duel_n' },
      ],
    },
    {
      id: 'position', labelKey: 'replay.stats.chart.group.aiPosition',
      metrics: [
        { id: 'death_risk', labelKey: 'replay.stats.ai.deathRisk', descKey: 'replay.stats.tip.deathRisk', kind: 'percent' },
        { id: 'kill_rate', labelKey: 'replay.stats.ai.killRate', descKey: 'replay.stats.tip.killRate', kind: 'percent' },
      ],
    },
  ],
};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function finite(v) {
  return v != null && Number.isFinite(Number(v));
}

function trimmedLabel(text, n = 7) {
  const chars = Array.from(String(text || ''));
  return chars.length > n ? chars.slice(0, n).join('') + '…' : chars.join('');
}

export function formatTrendValue(value, metric) {
  if (!finite(value)) return '—';
  const v = Number(value);
  if (metric.kind === 'percent') {
    // 先按 0.1% 取整，免得 0.0004 显示成 "+0.0%" / 负零。
    const pct = Math.round(v * 1000) / 10;
    const shown = Math.abs(pct) < 0.05 ? 0 : pct;
    return `${metric.signed && shown > 0 ? '+' : ''}${shown.toFixed(1)}%`;
  }
  const plus = metric.signed && v > 0 ? '+' : '';
  if (metric.kind === 'money') {
    const n = Math.round(Math.abs(v)).toLocaleString('en-US');
    return v < 0 ? `−$${n}` : `${plus}$${n}`;
  }
  return `${plus}${Math.round(v).toLocaleString('en-US')}`;
}

function formatTick(value, metric, step) {
  if (metric.kind === 'percent') {
    const shown = Math.abs(value * 100) < 1e-9 ? 0 : value * 100;
    const stepShown = step * 100;
    const digits = Math.abs(stepShown - Math.round(stepShown)) > 0.01 ? 1 : 0;
    return `${shown.toFixed(digits)}%`;
  }
  if (metric.kind === 'money') {
    if (Math.abs(value) >= 1000) {
      const k = value / 1000;
      const digits = Math.abs(k - Math.round(k)) > 0.01 ? 1 : 0;
      return `${value < 0 ? '−' : ''}$${Math.abs(k).toFixed(digits)}k`;
    }
    return `${value < 0 ? '−' : ''}$${Math.abs(Math.round(value))}`;
  }
  return String(Number.isInteger(value) ? value : Number(value).toFixed(1));
}

function niceStep(raw, integer) {
  if (!(raw > 0)) return integer ? 1 : 0.01;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  let nice = 10;
  if (norm <= 1) nice = 1;
  else if (norm <= 2) nice = 2;
  else if (norm <= 2.5) nice = 2.5;
  else if (norm <= 5) nice = 5;
  const step = nice * mag;
  return integer ? Math.max(1, Math.ceil(step)) : step;
}

/**
 * 「好看的」Y 轴：0 永远在范围内；非整数指标可以取 2.5 / 5 / 10 这种步长。
 * 输入为空或全是 null 时也给一个不丢人的默认范围，图上不会出现 0/0。
 */
export function trendScale(values, metric) {
  const numeric = values.map(Number).filter(Number.isFinite);
  const fallback = metric.kind === 'percent' ? (metric.signed ? 0.1 : 0.25)
    : metric.kind === 'money' ? (metric.signed ? 1000 : 4000) : 1;
  let lo = numeric.length ? Math.min(0, ...numeric) : 0;
  let hi = numeric.length ? Math.max(0, ...numeric) : fallback;
  if (hi === lo) {
    if (lo === 0) {
      if (metric.signed) lo = -fallback;
      hi = fallback;
    } else {
      hi = lo + fallback;
    }
  }
  const step = niceStep((hi - lo) / 4, !!metric.integer);
  const min = Math.floor((lo + step * 1e-9) / step) * step;
  const max = Math.ceil((hi - step * 1e-9) / step) * step;
  const count = Math.max(1, Math.round((max - min) / step));
  const ticks = Array.from({ length: count + 1 }, (_, i) => min + i * step);
  return { min, max, step, ticks };
}

function fmtDuration(sec) {
  const s = Number(sec);
  if (!Number.isFinite(s) || s <= 0) return '';
  const m = Math.floor(s / 60);
  const r = Math.round(s % 60);
  return `${m}:${String(r).padStart(2, '0')}`;
}

function playerInitial(p) {
  const chars = Array.from(String(p.name || `P${Number(p.idx) + 1}`).trim());
  return (chars[0] || '?').toUpperCase();
}

function avatarHtml(p, cls) {
  const url = p.avatarUrl || '';
  return `<span class="trend-avatar ${cls || ''}" style="--pc:${esc(p.color)}">
      <span class="trend-avatar-fallback" aria-hidden="true">${esc(playerInitial(p))}</span>
      ${url ? `<img class="trend-avatar-img" src="${esc(url)}" alt="" decoding="async">` : ''}
    </span>`;
}

function collectValues(data, roundIdxs, playerIdxs) {
  const out = [];
  for (const ri of roundIdxs) {
    for (const pi of playerIdxs) {
      const v = data[ri]?.[pi];
      if (finite(v)) out.push(Number(v));
    }
  }
  return out;
}

/**
 * 画一张按回合的选手折线图。
 *
 * @param {HTMLElement} host
 * @param {object} cfg
 *   chartKind: 'trad' | 'economy' | 'ai'
 *   groups / data / group / metric / players / rounds / selected / activeRoundIdx
 *   tips?: { [metricId]: { detail?: (roundIdx, playerIdx) => string } }
 */
export function renderTrendChart(host, cfg) {
  if (!host) return;
  const groups = cfg.groups || [];
  if (!groups.length) { host.innerHTML = ''; return; }
  const group = groups.find((g) => g.id === cfg.group) || groups[0];
  const metric = group.metrics.find((m) => m.id === cfg.metric) || group.metrics[0];
  const players = cfg.players || [];
  const rounds = cfg.rounds || [];
  const n = rounds.length;
  const data = (cfg.data && cfg.data[metric.id]) || [];
  const selectedSet = cfg.selected instanceof Set ? cfg.selected : new Set(cfg.selected || []);
  const selected = players.filter((p) => selectedSet.has(Number(p.idx)));
  const allIds = players.map((p) => Number(p.idx));
  const selectedIds = selected.map((p) => Number(p.idx));
  // 「当前展示的数值」= 已选选手。一个人都没选时用全员数据兜一个合理的坐标轴，
  // 这样空选状态仍然看得出量级，点第一张头像时也不会从 0~1 突然跳到真实范围。
  const displayIds = selectedIds.length ? selectedIds : allIds;
  let displayValues = collectValues(data, rounds.map((_, i) => i), displayIds);
  if (!displayValues.length) displayValues = collectValues(data, rounds.map((_, i) => i), allIds);
  const scale = trendScale(displayValues, metric);

  const W = 1120;
  const H = 312;
  const plot = { x: 48, y: 18, w: W - 48 - 16, h: H - 18 - 41 };
  const slot = n ? plot.w / n : plot.w;
  const cx = (i) => plot.x + (i + 0.5) * slot;
  const cy = (v) => plot.y + (1 - (Number(v) - scale.min) / (scale.max - scale.min)) * plot.h;
  const active = Number.isInteger(cfg.activeRoundIdx) ? cfg.activeRoundIdx : -1;
  const labelEvery = n <= 40 ? 1 : Math.ceil(n / 24);
  const title = t(metric.labelKey);
  const desc = t(metric.descKey);
  const aria = t('replay.stats.chart.aria', { metric: title });
  const uid = `trend-${cfg.chartKind || 'trad'}`;
  const jsonKind = esc(cfg.chartKind || 'trad');

  const grid = scale.ticks.map((v) => {
    const y = cy(v);
    const zero = Math.abs(v) < (scale.step * 1e-6);
    return `<line class="trend-gridline${zero ? ' is-zero' : ''}" x1="${plot.x}" x2="${plot.x + plot.w}" y1="${y}" y2="${y}"></line>
      <text class="trend-ytick" x="${plot.x - 10}" y="${y + 3.5}" text-anchor="end">${esc(formatTick(v, metric, scale.step))}</text>`;
  }).join('');

  const bands = Array.from({ length: n }, (_, i) => {
    const x = plot.x + i * slot + Math.min(3, slot * 0.1);
    const w = Math.max(2, slot - Math.min(6, slot * 0.2));
    return `<rect class="trend-round-bg${i === active ? ' active' : ''}" data-round-col="${i}" x="${x}" y="${plot.y}" width="${w}" height="${plot.h}" rx="4"></rect>`;
  }).join('');

  const xLabels = Array.from({ length: n }, (_, i) => {
    const r = rounds[i] || {};
    if (i % labelEvery !== 0 && i !== n - 1) return '';
    return `<g class="trend-x${i === active ? ' active' : ''}" data-round-col="${i}">
        <text x="${cx(i)}" y="${plot.y + plot.h + 20}" text-anchor="middle">${Number(r.idx ?? i) + 1}</text>
      </g>`;
  }).join('');

  const lines = [];
  const dots = [];
  for (const p of selected) {
    const pi = Number(p.idx);
    const col = p.color || trendPlayerColor(pi);
    let d = '';
    let open = false;
    for (let i = 0; i < n; i++) {
      const v = data[i]?.[pi];
      if (!finite(v)) { open = false; continue; }
      const cmd = open ? 'L' : 'M';
      d += `${cmd}${cx(i).toFixed(2)} ${cy(v).toFixed(2)} `;
      open = true;
    }
    if (d) {
      lines.push(`<path class="trend-line" data-player-idx="${pi}" d="${d.trim()}" style="stroke:${esc(col)}"></path>`);
    }
    for (let i = 0; i < n; i++) {
      const v = data[i]?.[pi];
      if (!finite(v)) continue;
      dots.push(`<circle class="trend-dot${i === active ? ' active' : ''}" data-round-col="${i}" data-player-idx="${pi}" cx="${cx(i).toFixed(2)}" cy="${cy(v).toFixed(2)}" r="2.6" style="fill:${esc(col)}"></circle>`);
    }
  }

  // 每个回合一整列的透明命中区，覆盖在折线之上。点它 = 跳回放那个回合。
  const hits = Array.from({ length: n }, (_, i) =>
    `<rect class="trend-hit" data-round-col="${i}" x="${plot.x + i * slot}" y="${plot.y}" width="${slot}" height="${plot.h + 10}" fill="transparent"></rect>`
  ).join('');

  const xAxisTitle = `<text class="trend-axis-title" x="${W - 16}" y="${H - 4}" text-anchor="end">${esc(t('replay.stats.chart.roundAxis'))}</text>`;

  const groupButtons = groups.length > 1
    ? `<div class="trend-groups" role="group" aria-label="${esc(t('replay.stats.chart.groupLabel'))}">
        ${groups.map((g) => `<button type="button" class="trend-group${g.id === group.id ? ' active' : ''}" data-stats-chart-group="${esc(g.id)}" aria-pressed="${g.id === group.id}">${esc(t(g.labelKey))}</button>`).join('')}
      </div>`
    : '';

  const options = group.metrics.map((m) =>
    `<option value="${esc(m.id)}"${m.id === metric.id ? ' selected' : ''}>${esc(t(m.labelKey))}</option>`
  ).join('');

  const teamBlocks = (cfg.teamGroups || []).map((team) => {
    const teamPlayers = players.filter((p) => String(p.teamId) === String(team.id));
    if (!teamPlayers.length) return '';
    return `<div class="trend-team-group">
        <div class="trend-team-label"><i class="${esc(team.cls || '')}" aria-hidden="true"></i>${esc(team.label)}</div>
        <div class="trend-player-row">
          ${teamPlayers.map((p) => {
            const on = selectedSet.has(Number(p.idx));
            const label = on
              ? t('replay.stats.chart.playerHide', { name: p.name })
              : t('replay.stats.chart.playerShow', { name: p.name });
            return `<button type="button" class="trend-player${on ? ' selected' : ''}" data-chart-player="${Number(p.idx)}" aria-pressed="${on}" aria-label="${esc(label)}" title="${esc(p.name)}" style="--pc:${esc(p.color)}">
                ${avatarHtml(p)}
                <span class="trend-player-name">${esc(trimmedLabel(p.name, 9))}</span>
                <span class="trend-player-check" aria-hidden="true"></span>
              </button>`;
          }).join('')}
        </div>
      </div>`;
  }).join('');

  const hasPlayers = selected.length > 0;
  const empty = `<div class="trend-empty"${hasPlayers ? ' hidden' : ''}>
      <strong>${esc(t('replay.stats.chart.noneTitle'))}</strong>
      <span>${esc(t('replay.stats.chart.noneHint'))}</span>
    </div>`;
  const selectedText = t('replay.stats.chart.selected', { n: selected.length });
  const minWidth = Math.max(720, Math.round(n * 27 + 82));

  const html = `<div class="trend-chart${selected.length > 4 ? ' is-many' : ''}" data-stats-chart-kind="${jsonKind}" data-chart-metric="${esc(metric.id)}">
    <div class="trend-head">
      <div class="trend-headline">
        <div class="trend-title-row">
          <h3 id="${uid}-title">${esc(title)}</h3>
          <span class="trend-caption">${esc(t('replay.stats.chart.perRound'))}</span>
        </div>
        <p class="trend-desc">${esc(desc)}</p>
      </div>
      <div class="trend-pickers">
        ${groupButtons}
        <label class="trend-select-wrap">
          <span class="trend-select-label">${esc(t('replay.stats.chart.metricLabel'))}</span>
          <select class="trend-select" data-stats-chart-metric="${jsonKind}" aria-label="${esc(t('replay.stats.chart.metricLabel'))}">${options}</select>
        </label>
      </div>
    </div>

    <div class="trend-subline">
      <span class="trend-axis-note">${esc(t('replay.stats.chart.activeNote'))}</span>
      <span class="trend-scale-note">${esc(t('replay.stats.chart.scaleNote', { n: selected.length }))}</span>
    </div>

    <div class="trend-plot-scroll">
      <div class="trend-plot-wrap" style="min-width:${minWidth}px">
        <div class="trend-plot" tabindex="0" role="group" aria-label="${esc(aria)}" aria-describedby="${uid}-help">
          <svg viewBox="0 0 ${W} ${H}" class="trend-svg" role="img" aria-label="${esc(aria)}" focusable="false">
            <g aria-hidden="true">${grid}${bands}${lines.join('')}${dots.join('')}${xLabels}${xAxisTitle}</g>
            ${hits}
          </svg>
          ${empty}
        </div>
        <span class="sr-only" id="${uid}-help">${esc(t('replay.stats.chart.srHelp'))}</span>
      </div>
    </div>

    <div class="trend-roster">
      ${teamBlocks || `<div class="trend-team-group"><div class="trend-team-label">${esc(t('replay.stats.player'))}</div><div class="trend-player-row">${players.map((p) => {
        const on = selectedSet.has(Number(p.idx));
        return `<button type="button" class="trend-player${on ? ' selected' : ''}" data-chart-player="${Number(p.idx)}" aria-pressed="${on}" aria-label="${esc(on ? t('replay.stats.chart.playerHide', { name: p.name }) : t('replay.stats.chart.playerShow', { name: p.name }))}" title="${esc(p.name)}" style="--pc:${esc(p.color)}">${avatarHtml(p)}<span class="trend-player-name">${esc(trimmedLabel(p.name, 9))}</span><span class="trend-player-check" aria-hidden="true"></span></button>`;
      }).join('')}</div></div>`}
    </div>

    <div class="trend-foot">
      <span class="trend-count">${esc(selectedText)}</span>
      <button type="button" class="trend-clear" data-chart-clear${selected.length ? '' : ' disabled'}>${esc(t('replay.stats.chart.clear'))}</button>
      <span class="trend-pick-hint">${esc(t('replay.stats.chart.hint'))}</span>
    </div>

    <div class="trend-tooltip" role="tooltip" hidden></div>
  </div>`;

  host.innerHTML = html;
  const root = host.firstElementChild;
  if (!root) return;
  bindTrendEvents(root, cfg, { rounds, players, data, metric, scale, plot, slot, W });
}

function tickerRound(round) {
  return round ? Number(round.idx) : 0;
}

function tipHtml(cfg, model, ri) {
  const round = model.rounds[ri] || {};
  const winner = ['CT', 'T'].includes(round.winner) ? round.winner : '';
  const dur = fmtDuration(round.duration);
  const selected = model.players.filter((p) => cfg.selected instanceof Set
    ? cfg.selected.has(Number(p.idx)) : (cfg.selected || []).includes(Number(p.idx)));
  const tip = (cfg.tips && cfg.tips[model.metric.id]) || {};
  // 浮层里的顺序要和同一回合折线上的点位高低一致：按当前指标值从高到低排。
  // 数值相同保持原有选手顺序；没有数值（图上没有点）排到最后。
  const ordered = selected.map((p, order) => {
    const idx = Number(p.idx);
    const raw = model.data[ri]?.[idx];
    const value = finite(raw) ? Number(raw) : null;
    const detail = typeof tip.detail === 'function' ? tip.detail(ri, idx) : '';
    return { p, value, detail, order };
  }).sort((a, b) => {
    if (a.value == null || b.value == null) {
      if (a.value == null && b.value == null) return a.order - b.order;
      return a.value == null ? 1 : -1;
    }
    return b.value - a.value || a.order - b.order;
  });
  const rows = ordered.map(({ p, value, detail }) => {
    return `<div class="trend-tip-row">
        <i style="background:${esc(p.color)}" aria-hidden="true"></i>
        <span class="trend-tip-name">${esc(p.name)}</span>
        <strong>${esc(formatTrendValue(value, model.metric))}</strong>
      </div>${detail ? `<div class="trend-tip-extra">${esc(detail)}</div>` : ''}`;
  }).join('');
  const winnerHtml = winner
    ? `<span class="trend-tip-win win-${winner}">${winner} ${esc(t('replay.stats.won'))}</span>` : '';
  return `<div class="trend-tip-head">
      <span class="trend-tip-round">${esc(t('replay.stats.pickRound', { n: tickerRound(round) + 1 }))}</span>
      ${winnerHtml}${dur ? `<span class="trend-tip-time">${dur}</span>` : ''}
    </div>
    <div class="trend-tip-body">${rows || `<span class="trend-tip-empty">${esc(t('replay.stats.chart.noneHint'))}</span>`}</div>
    <div class="trend-tip-foot">${esc(t('replay.stats.chart.jump', { n: tickerRound(round) + 1 }))}</div>`;
}

function bindTrendEvents(root, cfg, model) {
  const tipEl = root.querySelector('.trend-tooltip');
  const plotEl = root.querySelector('.trend-plot');
  let hoverRound = -1;

  const clearHover = () => {
    if (hoverRound >= 0) {
      root.querySelectorAll(`[data-round-col="${hoverRound}"]`).forEach((el) => el.classList.remove('is-hover'));
    }
    hoverRound = -1;
    if (tipEl) tipEl.hidden = true;
  };
  const showRound = (ri, clientX, clientY) => {
    if (ri < 0 || ri >= model.rounds.length || !tipEl) return;
    if (hoverRound !== ri) {
      clearHover();
      hoverRound = ri;
      root.querySelectorAll(`[data-round-col="${ri}"]`).forEach((el) => el.classList.add('is-hover'));
      tipEl.innerHTML = tipHtml(cfg, model, ri);
      tipEl.hidden = false;
    }
    const box = root.getBoundingClientRect();
    const w = tipEl.offsetWidth || 230;
    const h = tipEl.offsetHeight || 120;
    let x = clientX - box.left + 16;
    let y = clientY - box.top + 16;
    if (x + w > box.width - 10) x = clientX - box.left - w - 16;
    if (y + h > box.height - 10) y = clientY - box.top - h - 16;
    tipEl.style.left = `${Math.max(8, Math.min(x, box.width - w - 8))}px`;
    tipEl.style.top = `${Math.max(8, Math.min(y, box.height - h - 8))}px`;
  };
  const roundFromTarget = (target) => {
    if (!(target instanceof Element)) return -1;
    const hit = target.closest('[data-round-col]');
    if (!hit || !root.contains(hit)) return -1;
    return Number(hit.dataset.roundCol);
  };

  root.addEventListener('pointermove', (e) => {
    const ri = roundFromTarget(e.target);
    if (ri < 0) { clearHover(); return; }
    showRound(ri, e.clientX, e.clientY);
  });
  root.addEventListener('pointerleave', clearHover);
  root.querySelector('.trend-plot-scroll')?.addEventListener('scroll', clearHover, { passive: true });
  plotEl?.addEventListener('blur', clearHover);
  plotEl?.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'Enter', ' '].includes(e.key)) return;
    e.preventDefault();
    const max = model.rounds.length - 1;
    if (max < 0) return;
    if (e.key === 'Enter' || e.key === ' ') {
      const ri = hoverRound >= 0 ? hoverRound : Math.max(0, Number(cfg.activeRoundIdx) || 0);
      const hit = root.querySelector(`.trend-hit[data-round-col="${ri}"]`);
      if (hit) hit.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
      return;
    }
    const start = hoverRound >= 0 ? hoverRound : Math.max(0, Number(cfg.activeRoundIdx) || 0);
    const next = Math.max(0, Math.min(max, start + (e.key === 'ArrowRight' ? 1 : -1)));
    const hit = root.querySelector(`.trend-hit[data-round-col="${next}"]`);
    if (hit) {
      const r = hit.getBoundingClientRect();
      showRound(next, r.left + Math.min(r.width / 2, 14), r.top + 48);
    }
  });

  // 头像加载失败：保留背后的名字首字兜底，而不是显示破图图标。
  root.addEventListener('error', (e) => {
    const img = e.target;
    if (img instanceof HTMLImageElement && img.classList.contains('trend-avatar-img')) {
      img.classList.add('is-broken');
    }
  }, true);
}
