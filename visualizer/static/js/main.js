/**
 * main.js — cs-net-v5 入口：demo_extract 3D 回放工作台。
 *
 * 只做三件事：
 *   1. 把 .dem / .csz 交给服务端的 demo_extract 解析（后台任务 + 进度）
 *   2. 逐 tick 平滑回放玩家（切回合时按需拉那一回合的紧凑载荷）
 *   3. 画**真实烟雾体素**和**真实火焰格子**
 *
 * 另外把 `app/ai` 的两份模型预测画到场景里（只有对枪弧线，数字在右栏表格），见
 * ai-overlay.js 和本文件「AI 预测」那一段。旧的路径预测 / 低概率扫描那套
 * 依赖 demo_parser 的东西已经删干净了。
 */

import * as THREE from 'three';
import {
  initScene, renderFrame, resetCamera, scene, camera, renderer, controls,
  renderMinimap, setCameraMode, setFocusedPlayer, cameraMode, raycaster, mapGroup,
  minimapRenderer, minimapCamera, minimapGlyphMetrics, setMinimapMode2D,
  minimapPlayerAt, minimapHitDebug, minimapCameraDebug, zoomMinimapAt, panMinimapBy,
  minimapZoomDebug,
  gameToThree, flyCameraTo, SCALE,
  setFollowPlayer, getFollowPlayer, isCameraAnimating, setManualMoveHandler,
} from './scene.js';
import {
  loadMap, getMapBounds, ensureMapBVH, getMapBVHStats, getMapBVH, getMapColorStats,
  reloadMapColors,
} from './map-loader.js';
import { raycastBVH } from './map-raycast.js';
import { currentMinimapRadar } from './minimap-radar.js';
import {
  matchData, loadMatchData, loadRound, currentRound, currentSampleIdx, currentTime,
  buildGait,
  isPlaying, playSpeed, getAllPlayerStates, getPlayerState, getBombPosition, seekTo,
  getRoundDuration, setPlaying, setPlaySpeed, playerName, totalRounds, getSampleCount,
  isBombPlanted, advanceReplay, weaponName, placeName,
  visibleEnemiesOf, hasSpottedData,
  buildGrenadeTrajectories as getGrenadeTrajectories,
} from './replay-core.js';
import {
  createPlayers, createAimRays, updatePlayers, clearAllEntities,
  setPlayerNames, updateBomb, updateSmokeVolumes, updateFireCells,
  updateSmokeAnimations, updateInfernoAnimations,
  updateGrenadeTrajectories, buildGrenadeTrajectories, spawnMuzzleFlash, updateMuzzleFlashes,
  showKillEffect, setTrailsVisible, setNamesVisible, setPlayerModelVisible, updateAimRays,
  setAimRaysVisible, setGait,
  updateTracers, setTracersVisible, spawnTracer, tracerDebugStats, tracerInfo,
  smokeDebugStats, fireDebugStats, setXRayMode, setCrouchDebugVisible, playerGroupAt,
  aimRayAt, setSpotTargets, setSpotIconsVisible, spotIconAt, spotIconDebug,
  setSmokeSpritesVisible, setWeaponIconsVisible, setPlayerXRayMode, setPlayerXRayFlags,
  playerXRayDebug,
  setFireSpritesVisible, updateWeaponModels, weaponModelStats, prewarmFireShaders,
  setNadeModelsVisible, nadeModelDebugStats,
  smokeOccludersAt, createVisCornerRays, updateVisCornerRays,
  setVisCornerRaysVisible, visCornerRayDebug, VIS_CORNER_COLORS,
  createViewFrustum, updateViewFrustum, setViewFrustumVisible, viewFrustumDebug,
  setTrailHistorySource, trailDebugStats, setPlayerIdsVisible, playerIdDebug,
  setPlayerIdNames,
} from './visuals.js';
import {
  createVisibilityEvaluator, makeMapCaster, pairVisibility, eyePos,
  BLOCK_FOV, BLOCK_MAP, BLOCK_SMOKE, BLOCK_PLAYER,
} from './visibility.js';
import { createPlayerXRayTester } from './player-xray.js';
import { preloadSpriteSequences, assetDebugStats, weaponIconUrl } from './cs2-assets.js';
import { buildPlayerLoadout, hasLoadout } from './player-loadout.js';
import {
  attachWeapon, clearWeaponModels, setWeaponModelsVisible,
  renderWeaponShowcase, weaponModelDebugStats, preloadNadeModels,
} from './weapon-models.js';
import { startLoadingAnimation, stopLoadingAnimation } from './loading.js';
import { updateAiOverlay, clearAiOverlay, aiOverlayDebug } from './ai-overlay.js';
import { createAiChart } from './ai-chart.js';
import {
  setMapControlData, updateMapControlLayer, clearMapControlLayer,
  setMapControlVisible, mapControlDebug,
} from './map-control.js';
import {
  setMapControlVertexIds, clearMapControlVertexLayer, updateMapControlVertexLayer,
  setMapControlVertexVisible, mapControlVertexDebug,
} from './map-control-vertex.js';
import {
  TREND_GROUPS, renderTrendChart, trendPlayerColor,
} from './stats-charts.js';
// 中英文案。`t()` 取当前语言的字符串，`data-i18n*` 由这个模块在加载时统一刷。
import { t } from './i18n/index.js';
// 统计表头上的「?」解释 —— 和玩家页共用同一份（tips.js），别各写一遍。
import { mountTips, tipTh, tipAttr } from './tips.js';
// NDJSON 流（AI 回合预测 / 整场统计）—— 和玩家页共用同一份解析
import { streamJson } from './ndjson.js';
// 分享图（canvas 画一张 PNG）。和玩家页共用同一份实现，见该文件的文件头。
import { downloadCard } from './share-card.js';
// 批次状态机（纯函数）：该不该自动开播 / 还要不要轮询 / 是不是已经没救了
import { batchAction, itemState, FAILED, PENDING } from './batch-state.js';

const $ = (id) => document.getElementById(id);

function showToast(msg, isError = false) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden', 'error');
  if (isError) el.classList.add('error');
  setTimeout(() => el.classList.add('hidden'), 4200);
}

function formatTime(sec) {
  if (sec == null || !isFinite(sec)) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function fmtInt(n) {
  return (n == null) ? '—' : Number(n).toLocaleString('en-US');
}

/** $1,250 / $4,750；队伍平均值保留服务器给的一位小数，整数项不带小数。 */
function fmtMoney(n) {
  return (n == null || !Number.isFinite(Number(n)))
    ? '—' : '$' + Number(n).toLocaleString('en-US');
}

/** 坐标轴刻度：$8k / $1.5k；不要带小数零的 $4.0k。 */
function fmtMoneyShort(n) {
  const v = Number(n) || 0;
  if (v >= 1000) return '$' + (v / 1000).toFixed(v % 1000 ? 1 : 0) + 'k';
  return '$' + Math.round(v);
}

/** 转义要插进 innerHTML 的文本（选手名是 demo 给的，可能有 < & 之类）。 */
function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/** 地图徽章：文件不存在时把图片藏掉，地图名文字仍保留。 */
function setMapLogo(img, map) {
  if (!img) return;
  img.onerror = () => { img.hidden = true; };
  const name = String(map || '').trim();
  if (!name) { img.hidden = true; img.removeAttribute('src'); return; }
  img.hidden = false;
  img.src = `/static/assets/maps/${encodeURIComponent(name)}.png`;
}

// ═══════════════════════════════════════════════════════════════════════
// 粒子背景
// ═══════════════════════════════════════════════════════════════════════

const particles = [];
function initParticles() {
  const canvas = $('bg-particles');
  const ctx = canvas.getContext('2d');
  const DPR = Math.min(window.devicePixelRatio || 1, 2);
  let W, H;
  function resize() {
    W = window.innerWidth; H = window.innerHeight;
    canvas.width = W * DPR; canvas.height = H * DPR;
    canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }
  resize();
  window.addEventListener('resize', resize);

  const N = Math.min(90, Math.floor(window.innerWidth / 16));
  for (let i = 0; i < N; i++) {
    particles.push({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      r: Math.random() * 1.6 + 0.4,
      vx: (Math.random() - 0.5) * 0.25,
      vy: (Math.random() - 0.5) * 0.25,
      hue: Math.random() < 0.6 ? 200 : 265,
      alpha: Math.random() * 0.35 + 0.10,
      tw: Math.random() * Math.PI * 2,
    });
  }
  function draw() {
    ctx.clearRect(0, 0, W, H);
    for (const p of particles) {
      p.x += p.vx; p.y += p.vy; p.tw += 0.02;
      if (p.x < -10) p.x = W + 10; if (p.x > W + 10) p.x = -10;
      if (p.y < -10) p.y = H + 10; if (p.y > H + 10) p.y = -10;
      const a = p.alpha * (0.7 + 0.3 * Math.sin(p.tw));
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(${p.hue}, 85%, 60%, ${a})`;
      ctx.shadowColor = `hsla(${p.hue}, 85%, 55%, 0.5)`;
      ctx.shadowBlur = 5;
      ctx.fill();
    }
    requestAnimationFrame(draw);
  }
  draw();
}

// ═══════════════════════════════════════════════════════════════════════
// 加载（后台解析任务 + 进度轮询）
// ═══════════════════════════════════════════════════════════════════════

let loadedSource = '';
let activeRoundIdx = 0;
let roundLoadSeq = 0;
let roundSummaries = [];
/**
 * 本回合的开火事件（`events.sound` 里 `ty === "fire"`，按 tick 升序）。
 * 有精确 tick，所以能一发一发地生成曳光。老 `.csz` 没有这个字段 → null，
 * 调用方回退到 `shots` 列（每个采样窗口内的开枪数）。换回合时重算。
 * @type {Array<{t:number, p:number, w:number, sil:boolean}>|null}
 */
let roundFireEvents = null;

/** 采样方式已经在提取时定死在 .csz 里了，所以这里只报给用户看，不再选。 */

async function startLoad(path) {
  const fd = new FormData();
  fd.append('path', path);

  // 路径可能来自 Windows，所以 / 和 \ 都要当分隔符
  const label = String(path).split(/[\\/]/).pop();
  showLoading(true, t('replay.load.reading', { name: label }));
  try {
    const res = await fetch('/api/load', { method: 'POST', body: fd });
    const json = await res.json();
    if (!res.ok || json.error) throw new Error(json.error || `HTTP ${res.status}`);
    const summary = await pollLoadJob(json.job_id, label);
    onDataReady(summary);
  } catch (err) {
    showLoading(false);
    showToast(t('replay.toast.loadFail', { msg: err.message }), true);
  }
}

function pollLoadJob(jobId, label) {
  return new Promise((resolve, reject) => {
    const tick = async () => {
      try {
        const res = await fetch(`/api/load/status?job_id=${jobId}`);
        const st = await res.json();
        if (!res.ok || (st.error && st.state !== 'error')) {
          throw new Error(st.error || `HTTP ${res.status}`);
        }
        if (st.state === 'error') throw new Error(st.error || t('replay.error.parseFail'));
        showLoading(true, t('replay.load.progress', {
          name: label,
          step: st.step || st.state,
          s: st.elapsed ?? 0,
        }));
        if (st.state === 'done') {
          showLoading(false);
          // 摘要只在第一次 done 轮询里返回；断线重试时回落到 /api/session
          if (st.summary) { resolve(st.summary); return; }
          const sres = await fetch('/api/session');
          const sess = await sres.json();
          if (!sess.loaded) throw new Error(t('replay.error.noSession'));
          resolve(sess);
          return;
        }
        setTimeout(tick, 400);
      } catch (err) {
        reject(err);
      }
    };
    tick();
  });
}

// ═══════════════════════════════════════════════════════════════════════
// Demo 库批次（/replay?batch=<id>）
//
// Demo 库里勾选一场或多场 → /api/library/open 建一个批次 → 跳到本页。
// 这里只负责把批次渲染成一个下拉，选中哪一场就用**原有的** POST /api/load
// 去加载它 —— 回放的数据通路完全没变，批次只是多了一层"播哪一场"的选择。
// 还没提取完的场次在下拉里显示为禁用，后台每 2.5 s 刷一次，提取好就自动开播 ——
// **只自动开一次**，之后用户自己换台、或者别的场次就绪，都不打断当前回放。
// "该不该自动开 / 还要不要轮询 / 是不是已经没救了"都在 batch-state.js 里，
// 那是一份能单独跑测试的纯函数（visualizer/tests/test_batch_state.mjs）。
//
// 回放页**只有这一个入口**：以前还有一个独立的上传页（拖拽 .dem / 浏览本机
// 文件 / 选采样），现在删了。少一个入口就少一套「这份数据是从哪来的」的说法。
// ═══════════════════════════════════════════════════════════════════════

let batchId = null;
let batchTimer = null;
//: 最近一次拿到的批次条目（队名 / 比分 / 雷达缩略图）。`/api/stats` 里没有
//: 比赛信息，只有中性的"队伍 A / 队伍 B"；回放和分享图都从这里补真实队名。
let batchItems = [];
//: 这一屏已经自动开过播了吗。有它才不会每轮刷新都把同一场重新载入一遍（#19）。
let batchAutoplayDone = false;

function batchOptionText(it) {
  const bits = [it.name];
  if (it.team_a_score != null && it.team_b_score != null) {
    bits.push(`${it.team_a_score}:${it.team_b_score}`);
  }
  if (it.map) bits.push(it.map);
  const st = itemState(it);
  if (st === FAILED) bits.push(t('replay.batch.failed'));
  else if (st === PENDING) bits.push(t('replay.batch.extracting'));
  return bits.join(' · ');
}

function renderBatchSelect(items) {
  const sel = $('batch-select');
  if (!sel) return;
  if (!items.length) { sel.classList.add('hidden'); return; }
  sel.classList.remove('hidden');
  const active = sel.dataset.activePath || '';
  sel.innerHTML = items.map((it) => {
    const label = batchOptionText(it);
    if (!it.ready) {
      return `<option value="" disabled>${label}</option>`;
    }
    const isActive = it.csz_path === active ? ' selected' : '';
    return `<option value="${it.csz_path}"${isActive}>${label}</option>`;
  }).join('');
}

function clearBatchTimer() {
  if (batchTimer) {
    clearInterval(batchTimer);
    batchTimer = null;
  }
}

/**
 * 批次不可用（链接失效 / 一场都提取不出来）：停在这一屏的空态上，把原因留在
 * 卡片里。不用 toast：toast 会自己消失，用户回头看时不知道刚发生了什么。
 */
function showBatchProblem(msg) {
  clearBatchTimer();
  showLoading(false);
  $('app').classList.add('hidden');
  $('empty').classList.remove('hidden');
  const box = $('empty-error');
  if (box) {
    box.textContent = msg;
    box.classList.remove('hidden');
  }
  const sel = $('batch-select');
  if (sel) sel.classList.add('hidden');
}

/** 全部失败时那句话：服务端记了原因（"源文件不存在"之类）就带上。 */
function batchFailedMessage(act) {
  const n = act.failed.length;
  const why = act.failed.map((it) => it.error_msg).find(Boolean);
  return why
    ? t('replay.empty.batchFailedWhy', { n, why })
    : t('replay.empty.batchFailed', { n });
}

/** 自动开播：进页面只做一次，之后只认用户自己的选择。 */
function autoplayBatch(item) {
  batchAutoplayDone = true;
  const sel = $('batch-select');
  if (sel) sel.dataset.activePath = item.csz_path;
  showLoading(false);
  startLoad(item.csz_path);
}

async function refreshBatch() {
  if (!batchId) return;
  let data;
  try {
    const res = await fetch(`/api/library/batch/${batchId}`);
    if (!res.ok) {
      // 批次过期（服务端重启 / TTL）：没东西在播就停在空态，正在播就只提醒一句。
      clearBatchTimer();
      if (matchData) showToast(t('replay.empty.batchExpired'), true);
      else showBatchProblem(t('replay.empty.batchExpired'));
      return;
    }
    data = await res.json();
  } catch {
    // 网络抖一下而已：不终止轮询，更不能把正在播的回放关掉。
    return;
  }

  const items = data.items || [];
  batchItems = items;
  renderBatchSelect(items);
  const act = batchAction(items, { loaded: !!matchData, autoplayDone: batchAutoplayDone });

  if (act.autoLoad) {
    showToast(t('replay.toast.extractDone', { name: act.autoLoad.name }));
    autoplayBatch(act.autoLoad);
  } else if (!matchData && act.problem === 'failed') {
    showBatchProblem(batchFailedMessage(act));
  } else if (!matchData && act.problem === 'empty') {
    showBatchProblem(t('replay.empty.batchEmpty'));
  }
  if (!act.pending) clearBatchTimer();
}

/**
 * 读 `?batch=` 并接管页面。
 *
 * 返回值必须分三种：`'none'`（没有批次参数）、`'handled'`、`'invalid'`。
 * 外层只有在 `'none'` 时才能去接管服务端已有的会话 —— 失效的批次不能悄悄
 * 回落到上一场，那正是 #19 的第一条。
 */
async function initBatch() {
  const id = new URLSearchParams(location.search).get('batch');
  if (!id) return 'none';
  batchId = id;

  let items;
  try {
    const res = await fetch(`/api/library/batch/${batchId}`);
    if (!res.ok) {
      showBatchProblem(res.status === 404
        ? t('replay.empty.batchExpired')
        : t('replay.empty.batchLoadFail', { msg: `HTTP ${res.status}` }));
      return 'invalid';
    }
    const data = await res.json();
    items = data.items || [];
  } catch (err) {
    showBatchProblem(t('replay.empty.batchLoadFail', { msg: err.message }));
    return 'invalid';
  }

  batchItems = items;
  renderBatchSelect(items);

  const sel = $('batch-select');
  if (sel) {
    sel.onchange = () => {
      const path = sel.value;
      if (!path) return;
      sel.dataset.activePath = path;
      // 用户自己选的是哪一场，之后就不再自动换台
      batchAutoplayDone = true;
      startLoad(path);
    };
  }

  const act = batchAction(items, { loaded: false, autoplayDone: batchAutoplayDone });
  if (act.autoLoad) {
    showToast(items.length > 1
      ? t('replay.toast.batchMultiple', { n: items.length })
      : t('replay.toast.playing', { name: act.autoLoad.name }));
    autoplayBatch(act.autoLoad);
  } else if (act.problem === 'failed') {
    showBatchProblem(batchFailedMessage(act));
    return 'handled';
  } else if (act.problem === 'empty') {
    showBatchProblem(t('replay.empty.batchEmpty'));
    return 'handled';
  } else {
    showLoading(true, t('replay.load.waiting', { n: items.length }));
  }

  if (act.pending) batchTimer = setInterval(refreshBatch, 2500);
  return 'handled';
}

// ═══════════════════════════════════════════════════════════════════════
// 数据就绪
// ═══════════════════════════════════════════════════════════════════════

function onDataReady(summary) {
  loadMatchData(summary);
  loadedSource = summary.source || '';
  activeRoundIdx = 0;

  // 换了一场比赛：上一场的统计和那个弹窗都不算数了。缓存清掉，下次开弹窗
  // 会重新拉 /api/stats（服务端那边换了会话自然也是新的一份）。
  statsPayload = null;
  statsLoadSeq++;
  statsLoading = false;
  statsView = 'overview';
  statsChartState.trad = { group: 'combat', metric: 'kills' };
  statsChartState.economy = { group: 'loadout', metric: 'value' };
  statsChartState.ai = { group: 'impact', metric: 'round_impact' };
  statsSelectedPlayers = new Set();
  statsSelectionSeeded = false;
  statsSummaryExpanded = false;
  statsMatchupMode = 'all';
  // AI 统计是另一条请求：序号 +1 让还没回来的那条结果直接作废（服务端会自己
  // 算完并写进磁盘缓存，不白跑）
  aiStatsPayload = null;
  aiStatsError = null;
  aiStatsLoading = false;
  aiStatsPct = 0;
  aiStatsSeq++;
  closeStats();
  // 换了一场比赛：上一场的 AI 预测（含 3D 覆盖层）全部作废
  resetAiRound();
  // 上一场的图权图层同理（这也会清掉玩家筛选，回到“全部”）
  resetMapControlForMatch();

  // 没有批次也没有服务端会话时这一屏留着，它自己就是「去 Demo 库」的引导。
  // 注意顶栏**不在** #app 里：它是外壳，藏 #app 不会把导航一起藏掉。
  $('empty').classList.add('hidden');
  $('app').classList.remove('hidden');

  // 顶栏右侧那一排（地图 / 采样 / 下载）只有真有数据时才成立
  $('tb-info').classList.remove('hidden');
  $('btn-download').classList.remove('hidden');

  $('map-name').textContent = summary.map || 'unknown';
  setMapLogo($('map-logo'), summary.map);
  setMapLogo($('stats-map-logo'), '');
  $('source-name').textContent = loadedSource;
  $('sampling-badge').textContent = summary.sampling || '';

  loadMap(summary.map).then(() => {
    fitCameraToMap();
    // 用户可能在地图 OBJ 还没加载完时就已经勾了「透视地图」/打开图权。setXRayMode
    // 只遍历当时已经存在的 mesh，地图晚到就要再走一遍，否则后加载的墙面还是实心。
    if ($('toggle-xray').checked) setXRayMode(true);
    // 地图 BVH 是所有"打到墙上就停"的功能共用的：曳光、瞄准射线、以及**默认开着**
    // 的几何可见性眼睛。所以这里无条件在后台建（不挡界面），建好之前曳光只截断到
    // 玩家、几何可见性只按视锥 + 烟雾判（`ensureVisEvaluator()` 会在 BVH 到位后
    // 按对象身份自动重建求值器）。
    ensureMapBVH().catch(() => {});
  }).catch(() => {
    showToast(t('replay.toast.mapFail'), true);
  });

  renderRoundPicker(summary.rounds || []);
  renderExtractionInspector(summary);
  renderQuickStats(null);

  showLoading(false);
  showToast(t('replay.toast.loaded', {
    rounds: summary.rounds.length,
    samples: fmtInt(summary.totals.sampled_ticks),
    smoke: summary.totals.smoke,
    fire: summary.totals.fire,
  }));

  // 顺手把传统统计拉好：右栏的「本场速览」马上就能用，打开详细统计时不用等。
  loadStats();

  // 第一回合
  setRound(0);
}

/** 一个回合按钮的可访问名称：数字和胜方都在纸面上，不能只靠颜色。 */
function roundButtonLabel(r, i) {
  const w = r && (r.winner === 'CT' || r.winner === 'T') ? r.winner : '';
  if (!w) return t('replay.rounds.ariaUnknown', { n: i + 1 });
  return t('replay.rounds.aria', {
    n: i + 1, winner: w, seconds: Math.max(0, Math.round(Number(r.duration) || 0)),
  });
}

/** 回合按钮网格：最多一行 16 个；更多就平分两行（24 → 12+12，30 → 15+15）。 */
function renderRoundPicker(rounds) {
  roundSummaries = Array.isArray(rounds) ? rounds : [];
  const grid = $('round-grid');
  const strip = $('round-strip');
  if (!grid || !strip) return;
  if (!roundSummaries.length) {
    grid.innerHTML = '';
    strip.classList.add('hidden');
    return;
  }
  const cols = roundSummaries.length <= 16
    ? roundSummaries.length : Math.ceil(roundSummaries.length / 2);
  grid.style.setProperty('--round-cols', String(cols));
  grid.innerHTML = roundSummaries.map((r, i) => {
    const w = r.winner === 'CT' || r.winner === 'T' ? r.winner : '';
    const cls = w === 'CT' ? 'ct' : w === 'T' ? 't' : 'none';
    const label = roundButtonLabel(r, i);
    return `<button type="button" class="round-btn ${cls}" data-round="${i}"
      aria-pressed="false" aria-label="${escHtml(label)}" title="${escHtml(label)}">
      <span class="round-btn-no">${String(i + 1).padStart(2, '0')}</span>
      <span class="round-btn-win">${w || '—'}</span>
    </button>`;
  }).join('');
  strip.classList.remove('hidden');
}

/** 只换选中态，不重建按钮（快速连点时按钮不会丢焦点）。 */
function paintRoundPicker(idx) {
  for (const btn of document.querySelectorAll('#round-grid .round-btn')) {
    const on = Number(btn.dataset.round) === Number(idx);
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  const total = roundSummaries.length;
  const now = $('round-current');
  if (now) now.textContent = total ? `${Number(idx) + 1} / ${total}` : '';
}

async function setRound(idx) {
  const seq = ++roundLoadSeq;
  paintRoundPicker(idx);
  showLoading(true, t('replay.load.round', { n: idx + 1 }));
  try {
    const round = await loadRound(idx);
    if (seq !== roundLoadSeq) return;   // 快速连点时只认最后一次
    if (!round) return;
    activeRoundIdx = idx;
    onRoundChanged();
  } catch (err) {
    if (seq === roundLoadSeq) showToast(t('replay.toast.roundFail', { msg: err.message }), true);
  } finally {
    if (seq === roundLoadSeq) showLoading(false);
  }
}

function onRoundChanged() {
  // 换回合时卡片会重建、玩家状态整批换掉。第一人称立刻退出，免得镜头
  // 停在上一个回合的某个眼高上。这里不刷新：下面本来就会 updateAllVisuals。
  if (isFirstPerson()) exitFirstPerson({ restore: true, toast: false, refresh: false });
  setPlaying(false);
  // 步态（摆腿）是采样点的纯函数，换回合重算一次就行 —— 见 replay-core.js
  setGait(currentRound ? buildGait(currentRound) : null);
  // 开火事件同理：换回合重取一次（精确 tick 列表，见 collectFireEvents）
  roundFireEvents = collectFireEvents();
  updatePlayButton();
  updateRoundStats();
  renderRoundInspector();
  updatePlayerPanel();
  // `updatePlayerPanel()` 会把选中清掉（卡片是重建的）。上一回合正在跟谁，就把
  // 谁的卡片接回来，并且**重新飞到他新回合的出生点** —— 只靠位移累加的话，镜头
  // 会硬生生瞬移过去（人换回合是瞬移），重新飞一次是 0.7s 的平滑过渡，落点也
  // 更准（飞行目的地就是那一刻的真实坐标，见 focusCameraOnPlayer 的基准点）。
  if (followEnabled && getFollowPlayer() >= 0) {
    const follow = getFollowPlayer();
    togglePlayerDetail(follow, true);
    focusCameraOnPlayer(follow, { toast: false });
  }
  drawTimeline();
  // 统计弹窗里"正在回放的那一列"跟着走（只在这个弹窗开着的时候动 DOM）
  markActiveStatsColumn();
  // 换回合必须丢掉上一回合的烟雾体素 / 火焰格子缓存：
  // entity_id 会跨回合复用，不清理会把上一回合的几何画到新回合上。
  clearAllEntities();
  // AI 预测只对算过的那个回合有效（服务端也是按回合缓存），所以换回合就作废，
  // 开关开着的话顺手把新回合拉下来。
  resetAiRound();
  if (aiWanted()) ensureAiRound();
  resetMapControlForRound();
  if (mapControlWanted()) ensureMapControl();
  updateAllVisuals();
  lastInspectorTick = -1;
  try {
    buildGrenadeTrajectories(getGrenadeTrajectories());
  } catch (err) {
    console.warn('[v5] 投掷物轨迹构建失败:', err);
  }
}

// ═══════════════════════════════════════════════════════════════════════
// 数据检查面板
// ═══════════════════════════════════════════════════════════════════════

function inspectRows(el, rows) {
  el.innerHTML = rows.map(([k, v, cls]) =>
    `<div class="inspect-row"><span>${k}</span><b class="${cls || ''}">${v}</b></div>`
  ).join('');
}

function renderExtractionInspector(s) {
  const m = s.meta || {};
  const rows = [
    [t('replay.inspector.format'), s.format],
    [t('replay.inspector.map'), s.map],
    ['tickrate', m.sidechannel_tickrate || m.tickrate || '—'],
    [t('replay.inspector.sampling'), s.sampling],
    [t('replay.inspector.samplesTotal'), `${fmtInt(m.sampled_ticks)} / ${fmtInt(m.total_ticks)}`],
    [t('replay.inspector.rounds'), s.rounds.length],
    [t('replay.inspector.skipped'), s.skipped_rounds.length
      ? t('replay.inspector.skippedN', {
        n: s.skipped_rounds.length,
        ids: s.skipped_rounds.map(x => x.id).join(','),
      }) : t('replay.inspector.none')],
    [t('replay.inspector.fireInstances'), s.totals.fire],
    [t('replay.inspector.smokeInstances'), s.totals.smoke],
    [t('replay.inspector.fireSmokeData'), m.has_fire_smoke
      ? t('replay.inspector.hasSidechannel') : t('replay.inspector.none')],
    [t('replay.inspector.groundContact'), m.has_ground_contact
      ? t('replay.inspector.hasV6') : t('replay.inspector.none')],
    [t('replay.inspector.crouch'), m.has_crouch
      ? t('replay.inspector.hasV7') : t('replay.inspector.noneV6')],
    [t('replay.inspector.spotted'), s.has_spotted === false
      ? t('replay.inspector.spottedNone') : t('replay.inspector.spottedYes')],
    [t('replay.inspector.mapBvh'), (() => {
      const st = getMapBVHStats();
      return st ? t('replay.inspector.mapBvhStats', {
        tris: fmtInt(st.triCount), ms: Math.round(st.ms),
      }) : t('replay.inspector.mapBvhMissing');
    })()],
  ];
  inspectRows($('inspector-extract'), rows);
}

function renderRoundInspector() {
  if (!currentRound) return;
  const r = currentRound;
  const dur = getRoundDuration();
  const smokeAlive = r.smoke.filter(s => currentTick() >= s.first_tick && currentTick() <= s.last_tick).length;
  const fireAlive = r.fire.filter(f => currentTick() >= f.first_tick && currentTick() <= f.last_tick).length;
  inspectRows($('inspector-round'), [
    [t('replay.inspector.roundId'), r.id],
    [t('replay.inspector.samples'), fmtInt(r.sample_count)],
    [t('replay.inspector.duration'), `${dur.toFixed(1)}s`],
    [t('replay.inspector.tickRange'), `${r.ticks[0]} – ${r.ticks[r.sample_count - 1]}`],
    [t('replay.inspector.currentSample'), `${currentSampleIdx} / ${currentTick()}`],
    [t('replay.inspector.smokeRound'), r.smoke.length],
    [t('replay.inspector.fireRound'), r.fire.length],
    [t('replay.inspector.nadeRound'), (() => {
      const n = nadeModelDebugStats();
      if (!n.total) return '0';
      const byKey = Object.entries(n.by_key).sort()
        .map(([k, c]) => `${k}×${c}`).join(' ');
      const tail = n.pending
        ? ` · ${t('replay.inspector.nadePending', { n: n.pending })}` : '';
      const none = n.no_key
        ? ` · ${t('replay.inspector.nadeNoKey', { n: n.no_key })}` : '';
      return `${n.total}${byKey ? `（${byKey}）` : ''}${tail}${none}`;
    })()],
    [t('replay.inspector.aliveSmokeFire'), `${smokeAlive} / ${fireAlive}`],
    [t('replay.inspector.missingSamples'), r.missing_samples.length],
  ]);
}

// ═══════════════════════════════════════════════════════════════════════
// 比赛统计弹窗（右侧栏最上面的「统计」按钮）
//
// 数据来自 /api/stats：服务端从**整场** demo_extract 结果算一次
// （见 visualizer/stats.py），浏览器这边只负责画。**不逐回合拉载荷自己加** ——
// 那等于为了几个数字把几十 MB 的逐帧数据再传一遍。
// ═══════════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════════
// 比赛统计弹窗（右侧栏最上面的「统计」按钮）
//
// 两个页签，共用一块内容区：
//
//   传统数据   /api/stats     服务端扫**整场** demo 算一次（visualizer/stats.py）
//   AI 数据    /api/ai/stats  服务端逐回合跑模型（冷启动几分钟，之后走磁盘缓存）
//
// 为什么 AI 那一页要单独请求：一整场 24 个回合 = 24 次特征构建 + 前向，实测
// 5~8 分钟。绝大多数人点「统计」只是想看 K/D/ADR，不该为此等五分钟。所以
// **切到 AI 页签才发这条请求**（需求原话），而且它走 NDJSON 流报进度。
//
// 传统数据分五层：概览（比分 / 领先 / 名单）→ 回合走势（折线图）→ 经济
// → 对位（行方击杀 : 列方击杀的矩阵）→ 整场汇总。回合数据全部走
// `stats-charts.js` 的折线图：
// 指标按组切换，圆形头像多选选手，Y 轴按当前所选选手的数自动取整。
// AI 页签也复用同一张图：五项模型指标 + AI 整场汇总 + 逐击杀卡片（非表格）。
// ═══════════════════════════════════════════════════════════════════════

/** 传统统计。换比赛时清掉（onDataReady），下次开弹窗重新拉。 */
let statsPayload = null;
let statsLoading = false;
let statsLoadSeq = 0;
/** AI 统计。同上，但**切到 AI 页签才拉**。 */
let aiStatsPayload = null;
let aiStatsError = null;
let aiStatsLoading = false;
let aiStatsPct = 0;
let aiStatsStage = '';
let aiStatsElapsed = 0;
/** 请求序号：换比赛 / 重开一次时，旧那条请求的结果直接丢掉。 */
let aiStatsSeq = 0;

/** 当前页签：'trad' | 'ai'。关掉弹窗再打开时保留（用户刚才看的是哪一页）。 */
let statsTab = 'trad';
/** 传统页签内的视图：概览 → 回合走势 → 经济 → 对位 → 整场汇总。AI 页签不使用这一层。 */
let statsView = 'overview';
/** 对位视图的筛选：'all'（全部击杀）/ 'first'（首杀）/ 'awp'（AWP 击杀）。 */
let statsMatchupMode = 'all';
const STATS_MATCHUP_MODES = ['all', 'first', 'awp'];

// 每回合的数值都走同一张「选手 × 回合」折线图。字段按玩家熟悉的问法分组，
// 下拉框每次只列当前一组的指标，避免把十几项统计塞进同一个菜单。
const statsChartState = {
  trad: { group: 'combat', metric: 'kills' },
  economy: { group: 'loadout', metric: 'value' },
  ai: { group: 'impact', metric: 'round_impact' },
};
/** 各走势图共用同一组选中选手；默认每队先放一个评分最高的人。 */
let statsSelectedPlayers = new Set();
let statsSelectionSeeded = false;
/** 整场汇总默认只显示核心列，按需展开首杀 / 身位等进阶列。 */
let statsSummaryExpanded = false;

// ── AI 统计的列 ────────────────────────────────────────────────────────

/** 样本数放在悬停里，不占格子。 */
function samplesTip(n) {
  return n == null ? '' : ` data-tip="${escHtml(t('replay.stats.ai.samples', { n }))}"`;
}

/** 相对量（-1~1）→ 带符号的百分比，正绿负红。 */
function impactCell(x, n) {
  if (x == null || n === 0) return '<td class="zero">—</td>';
  const cls = x > 0.0005 ? 'good' : x < -0.0005 ? 'bad' : '';
  const sign = x > 0 ? '+' : '';
  // 先按 0.1% 取整再拼，免得 -0.0004 显示成 "-0.0%"
  const v = (Math.round(x * 1000) / 10).toFixed(1);
  return `<td class="${cls}"${samplesTip(n)}>${sign}${v}%</td>`;
}

/** 概率（0~1）→ 百分数。 */
function pctCell(x, n) {
  if (x == null || n === 0) return '<td class="zero">—</td>';
  return `<td${samplesTip(n)}>${(x * 100).toFixed(1)}%</td>`;
}

const AI_COLS = [
  {
    label: 'replay.stats.ai.killImpact', tip: 'replay.stats.tip.killImpact',
    cell: (v) => impactCell(v.kill_impact, v.kill_n),
  },
  {
    label: 'replay.stats.ai.roundImpact', tip: 'replay.stats.tip.roundImpact',
    cell: (v) => impactCell(v.round_impact, v.rounds),
  },
  {
    label: 'replay.stats.ai.deathRisk', tip: 'replay.stats.tip.deathRisk',
    cell: (v) => pctCell(v.death_risk, v.risk_n),
  },
  {
    label: 'replay.stats.ai.killRate', tip: 'replay.stats.tip.killRate',
    cell: (v) => pctCell(v.kill_rate, v.kr_n),
  },
  {
    label: 'replay.stats.ai.duelScore', tip: 'replay.stats.tip.duelScore',
    cell: (v) => impactCell(v.duel_score, v.duel_n),
  },
];

// ── 开关 / 拉数据 ──────────────────────────────────────────────────────

function openStats() {
  $('stats-modal').classList.remove('hidden');
  // 换比赛那一下的 loading toast 比弹窗层级还高；开统计时收掉，别压住底部的名单。
  $('toast').classList.add('hidden');
  if (statsPayload) {
    renderStats();
    return;
  }
  syncStatsSubnav(false);
  $('stats-body').innerHTML = `<div class="placeholder-text">${t('replay.stats.loading')}</div>`;
  loadStats();
}

function closeStats() {
  $('stats-modal').classList.add('hidden');
}

/** 切页签。AI 那一页在这里**才**触发预测（需求就是"点了才算"）。 */
function switchStatsTab(tab) {
  if (tab !== 'trad' && tab !== 'ai') return;
  statsTab = tab;
  for (const btn of document.querySelectorAll('.stats-tab')) {
    const on = btn.dataset.tab === tab;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-selected', String(on));
  }
  renderStats();
  if (tab === 'ai' && !aiStatsPayload && !aiStatsLoading && !aiStatsError) {
    loadAiStats();
  }
}

async function loadStats() {
  if (statsLoading) return;
  const seq = ++statsLoadSeq;
  statsLoading = true;
  try {
    const res = await fetch('/api/stats');
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    if (seq !== statsLoadSeq) return;
    statsPayload = data;
    seedStatsSelection();
    renderQuickStats(data);
    renderStats();
  } catch (err) {
    if (seq !== statsLoadSeq) return;
    renderQuickStats(null, err);
    $('stats-body').innerHTML =
      `<div class="placeholder-text">${t('replay.stats.loadFail', { msg: escHtml(err.message) })}</div>`;
  } finally {
    if (seq === statsLoadSeq) statsLoading = false;
  }
}

/**
 * 拉一整场的 AI 统计。第一次会跑模型（几分钟），服务端边走边报进度。
 *
 * 请求发出去之后**不随弹窗关闭而取消**：服务端已经在算了，取消只会让下次
 * 从头再来（进度条回到 0）。只有换比赛（onDataReady）才丢弃旧结果。
 */
async function loadAiStats(force = false) {
  if (aiStatsLoading) return;
  const seq = ++aiStatsSeq;
  aiStatsLoading = true;
  aiStatsError = null;
  aiStatsPct = 0;
  aiStatsStage = t('replay.stats.ai.preparing');
  aiStatsElapsed = 0;
  renderStats();
  try {
    const qs = new URLSearchParams({ progress: '1' });
    if (force) qs.set('refresh', '1');
    const payload = await streamJson(`/api/ai/stats?${qs}`, (ev) => {
      if (seq !== aiStatsSeq) return;
      if (typeof ev.pct === 'number') {
        aiStatsPct = Math.max(aiStatsPct, Math.min(1, ev.pct));
      }
      if (typeof ev.stage === 'string' && ev.stage) aiStatsStage = ev.stage;
      if (typeof ev.elapsed === 'number') aiStatsElapsed = ev.elapsed;
      paintStatsProgress();
    });
    if (seq !== aiStatsSeq) return;
    aiStatsPayload = payload;
    aiStatsPct = 1;
    aiStatsElapsed = payload.elapsed || aiStatsElapsed;
  } catch (err) {
    if (seq !== aiStatsSeq) return;
    aiStatsError = err;
  } finally {
    if (seq === aiStatsSeq) {
      aiStatsLoading = false;
      renderStats();
    }
  }
}

/** 进度条：只动那几个节点，不重建整块（每 80 ms 一个事件，重建会闪）。 */
function paintStatsProgress() {
  const fill = $('stats-progress-fill');
  const stage = $('stats-progress-stage');
  const pct = $('stats-progress-pct');
  if (fill) fill.style.width = `${(aiStatsPct * 100).toFixed(1)}%`;
  if (stage) stage.textContent = aiStatsStage;
  if (pct) {
    pct.textContent = `${Math.round(aiStatsPct * 100)}%`
      + (aiStatsElapsed ? ` · ${aiStatsElapsed.toFixed(0)} s` : '');
  }
}

// ── 渲染 ──────────────────────────────────────────────────────────────

/** 队伍顺序；队内按击杀降序（并列看 ADR，再看下标）。所有表共用同一顺序。 */
function statsTeamOrder(s) {
  const players = s.players || [];
  return (s.teams || []).map((team) => ({
    ...team,
    rows: (team.players || []).map((i) => players[i]).filter(Boolean)
      .sort((a, b) => b.kills - a.kills || b.adr - a.adr || a.idx - b.idx),
  }));
}

/** 队伍的着色看它**开场**站哪边（半场会换边，所以只是给个颜色，不是身份）。 */
function statsTeamClass(team) {
  return team.side0 === 'CT' ? 'ct' : team.side0 === 'T' ? 't' : '';
}

function statsTeamSide(team) {
  return team.side0 === 'CT' ? t('replay.stats.side.ctStart')
    : team.side0 === 'T' ? t('replay.stats.side.tStart') : t('replay.stats.side.unknown');
}

/** Demo 库条目里的真实队名。metadata 认不出时的 Team A / Team B 只是占位，不算。 */
function batchTeamName(idx) {
  const item = activeBatchItem();
  const n = Number(idx);
  if (!item || (n !== 0 && n !== 1)) return '';
  const name = String((n === 0 ? item.team_a_name : item.team_b_name) ?? '').trim();
  return !name || /^(team|队伍)\s*[ab]$/i.test(name) ? '' : name;
}

function statsTeamLabel(team) {
  const fromLibrary = batchTeamName(team.idx);
  if (fromLibrary) return fromLibrary;
  // 取不到真实队名时才回退到「队伍 A / B」。这是服务端 stats.py 给的 label
  //（数据），显示时翻一层：英文界面不该在这一行冒中文。认不出的 label 原样显示。
  return team.label === '队伍 A' ? t('replay.stats.teamA')
    : team.label === '队伍 B' ? t('replay.stats.teamB') : team.label;
}

function statsTeamHead(team, colspan) {
  const cls = statsTeamClass(team);
  const side = statsTeamSide(team);
  const label = statsTeamLabel(team);
  return `<tr class="team-row ${cls}"><td colspan="${colspan}">${escHtml(label)}`
    + `<span class="dim"> · ${side} · ${team.score} ${t('replay.stats.points')}</span></td></tr>`;
}

/** 圆形头像：Steam 头像取不到时保留名字首字底衬，不出现破图图标。 */
function statsAvatarUrl(p) {
  const sid = String(p && p.steamid || '').trim();
  return sid ? `/api/library/avatar/${encodeURIComponent(sid)}` : '';
}

function statsAvatar(p, cls = '') {
  const name = p && p.name ? p.name : `P${Number(p && p.idx) + 1}`;
  const initial = Array.from(name.trim())[0] || '?';
  const url = statsAvatarUrl(p);
  return `<span class="stats-avatar ${cls}" aria-hidden="true">
      <span class="stats-avatar-fallback">${escHtml(initial.toUpperCase())}</span>
      ${url ? `<img class="stats-avatar-img" src="${escHtml(url)}" alt="" decoding="async">` : ''}
    </span>`;
}

function statsNameCell(p, cls) {
  const name = p.name || `P${p.idx + 1}`;
  return `<td class="pname ${cls}" title="${escHtml(name)}"><span class="stats-name-wrap">`
    + `${statsAvatar(p, 'stats-table-avatar')}<span>${escHtml(name)}</span></span></td>`;
}

/** 只从本场已有的合计里取最高项，不写主观结论。详情弹窗和右栏速览共用。 */
function statsLeaderItems(players) {
  if (!players.length) return [];
  const items = [
    { key: 'rating', label: t('replay.stats.highlight.rating'), accent: 'rating',
      fmt: (p) => Number(p.rating).toFixed(2) },
    { key: 'adr', label: t('replay.stats.highlight.adr'), accent: 'adr',
      fmt: (p) => Number(p.adr).toFixed(1) },
    { key: 'first_kills', label: t('replay.stats.highlight.firstKills'), accent: 'first-kills',
      fmt: (p) => String(Number(p.first_kills) || 0) },
  ];
  return items.map((item) => {
    const best = [...players]
      .filter((p) => Number.isFinite(Number(p[item.key])))
      .sort((a, b) => Number(b[item.key]) - Number(a[item.key])
        || Number(b.rating) - Number(a.rating) || Number(a.idx) - Number(b.idx))[0];
    if (!best) return null;
    return {
      label: item.label, accent: item.accent, value: item.fmt(best),
      name: best.name || `P${best.idx + 1}`,
      player: best,
    };
  }).filter(Boolean);
}

function statsHighlights(players) {
  const leaders = statsLeaderItems(players);
  if (!leaders.length) return '';
  const cards = leaders.map((item) => {
    return `<div class="stats-highlight accent-${item.accent}">
      ${statsAvatar(item.player, 'stats-highlight-avatar')}
      <div class="stats-highlight-who">
        <span class="stats-highlight-label">${escHtml(item.label)}</span>
        <b class="stats-highlight-name">${escHtml(item.name)}</b>
      </div>
      <strong class="stats-highlight-value">${escHtml(item.value)}</strong>
    </div>`;
  }).join('');
  return `<section class="stats-leaders">
      <div class="section-title">${t('replay.stats.highlight.title')}</div>
      <div class="stats-highlight-grid">${cards}</div>
    </section>`;
}

/** 右栏传统数据小面板的一队：队伍分组行 + 5 名选手的合计数据。 */
function quickTeamRows(team) {
  const cls = statsTeamClass(team);
  const rows = team.rows.map((p) => {
    const name = p.name || `P${p.idx + 1}`;
    const rating = Number(p.rating);
    const rcls = rating >= 1.05 ? ' good' : rating < 0.9 ? ' bad' : '';
    const one = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(1) : '—');
    return `<tr class="quick-player ${cls}" data-player="${p.idx}">
      <td class="quick-player-name"><div class="quick-player-inner"><i aria-hidden="true"></i><span title="${escHtml(name)}">${escHtml(name)}</span></div></td>
      <td>${p.kills}/${p.deaths}/${p.assists}</td>
      <td>${one(p.adr)}</td>
      <td>${one(p.hs_pct)}%</td>
      <td class="quick-rating${rcls}">${Number.isFinite(rating) ? rating.toFixed(2) : '—'}</td>
    </tr>`;
  }).join('');
  return `<tr class="quick-team-row ${cls}"><th colspan="5" scope="rowgroup">
      <span class="quick-team-tag"><i aria-hidden="true"></i>${escHtml(statsTeamLabel(team))}</span>
      <span class="quick-team-side">${escHtml(statsTeamSide(team))}</span>
    </th></tr>${rows}`;
}

/**
 * 右栏的本场速览：比分 + 传统数据小面板（每人 K/D/A、ADR、爆头率、评分）。
 * 数据来自同一份 /api/stats；三条「本场领先」留在详细统计的概览里，不再重复。
 */
function renderQuickStats(s, err = null) {
  const host = $('quick-stats');
  if (!host) return;
  if (!s) {
    host.innerHTML = err
      ? `<div class="quick-placeholder error" title="${escHtml(err.message || String(err))}">`
        + `${t('replay.sidebar.loadFail')}</div>`
      : `<div class="quick-placeholder">${t('replay.sidebar.loading')}</div>`;
    return;
  }
  const ordered = statsTeamOrder(s);
  const teams = ordered.map((team) => {
    const cls = statsTeamClass(team);
    return `<div class="quick-team ${cls}">
      <span class="quick-team-name"><i aria-hidden="true"></i>${escHtml(statsTeamLabel(team))}</span>
      <span class="quick-team-side">${escHtml(statsTeamSide(team))}</span>
      <b class="quick-team-score">${escHtml(team.score ?? '—')}</b>
    </div>`;
  }).join('');
  const rows = ordered.map(quickTeamRows).join('');
  const roster = rows ? `<div class="quick-roster">
      <div class="quick-roster-head">
        <span id="quick-roster-title">${escHtml(t('replay.sidebar.trad'))}</span>
        <span class="quick-roster-hint">${escHtml(t('replay.stats.matchTotal'))}</span>
      </div>
      <table class="quick-table" aria-labelledby="quick-roster-title">
        <thead><tr>
          <th scope="col">${escHtml(t('replay.stats.player'))}</th>
          <th scope="col" title="${escHtml(t('replay.sidebar.kdaTip'))}">${escHtml(t('replay.sidebar.kda'))}</th>
          <th scope="col" title="${escHtml(t('replay.sidebar.adrTip'))}">ADR</th>
          <th scope="col" title="${escHtml(t('replay.sidebar.hsTip'))}">${escHtml(t('replay.stats.hs'))}</th>
          <th scope="col" title="${escHtml(t('replay.sidebar.ratingTip'))}">${escHtml(t('replay.stats.col.rating'))}</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>` : '';
  host.innerHTML = `<div class="quick-teams">${teams}</div>
    ${roster}`;
}

function statsOverviewBody(s, teams) {
  const [a, b] = teams;
  const score = (team, side, winner) => {
    const cls = statsTeamClass(team);
    const rows = team.rows || [];
    const avg = rows.length
      ? (rows.reduce((s, p) => s + (Number(p.rating) || 0), 0) / rows.length).toFixed(2)
      : '—';
    const kills = rows.reduce((s, p) => s + (Number(p.kills) || 0), 0);
    return `<div class="stats-score-team ${cls} ${side}${winner ? ' is-winner' : ''}">
        <div class="stats-score-team-head"><i aria-hidden="true"></i><span>${escHtml(statsTeamLabel(team))}</span><small>${escHtml(statsTeamSide(team))}</small></div>
        <div class="stats-score-number">${escHtml(team.score ?? '—')}${winner ? `<span class="stats-score-win">${t('replay.stats.won')}</span>` : ''}</div>
        <div class="stats-score-meta"><span>${escHtml(t('replay.stats.overview.teamAvg', { value: avg }))}</span><span>${escHtml(t('replay.stats.overview.teamKills', { n: kills }))}</span></div>
      </div>`;
  };
  const scoreboard = a && b
    ? `<section class="stats-scoreboard" aria-label="${escHtml(t('replay.stats.overview.finalScore'))}">
        ${score(a, 'left', Number(a.score) > Number(b.score))}
        <div class="stats-score-middle" aria-hidden="true"><span class="stats-score-colon">:</span><span>${escHtml(t('replay.stats.overview.rounds', { n: s.rounds || 0 }))}</span></div>
        ${score(b, 'right', Number(b.score) > Number(a.score))}
      </section>` : '';

  const roster = teams.map((team) => {
    const cls = statsTeamClass(team);
    const players = team.rows.map((p) => {
      const name = p.name || `P${Number(p.idx) + 1}`;
      const rating = Number(p.rating) || 0;
      const rcls = rating >= 1.05 ? ' good' : rating < 0.9 ? ' bad' : '';
      const fmt = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(1) : '—');
      return `<div class="stats-roster-player">
          ${statsAvatar(p, 'stats-roster-avatar')}
          <div class="stats-roster-main">
            <div class="stats-roster-name-row">
              <span class="stats-roster-name" title="${escHtml(name)}">${escHtml(name)}</span>
              <span class="stats-roster-kda">K/D/A <b>${p.kills} / ${p.deaths} / ${p.assists}</b></span>
            </div>
            <div class="stats-roster-meta">
              <span>ADR <b>${fmt(p.adr)}</b></span>
              <span>${t('replay.stats.col.kast')} <b>${fmt(p.kast_pct)}%</b></span>
            </div>
          </div>
          <div class="stats-roster-rating${rcls}"><strong>${rating.toFixed(2)}</strong><span>${t('replay.stats.col.rating')}</span></div>
        </div>`;
    }).join('');
    return `<section class="stats-roster-panel ${cls}">
        <header class="stats-roster-head">
          <div class="stats-roster-team"><i aria-hidden="true"></i><span>${escHtml(statsTeamLabel(team))}</span><small>${escHtml(statsTeamSide(team))}</small></div>
          <span class="stats-roster-count">${escHtml(t('replay.stats.overview.playerCount', { n: team.rows.length }))}</span>
        </header>
        <div class="stats-roster-list">${players}</div>
      </section>`;
  }).join('');

  return `<div class="stats-overview">
      ${scoreboard}
      ${statsHighlights(s.players || [])}
      <section class="stats-roster-section">
        <div class="section-title">${t('replay.stats.overview.roster')}<span class="hint">${t('replay.stats.overview.rosterHint')}</span></div>
        <div class="stats-roster-grid">${roster}</div>
      </section>
    </div>`;
}

// ── 每回合走势：传统 / 经济 / AI 共用一张组件 ─────────────────────────────────

/** 新一场第一次拿到传统数据时，默认每队点亮评分最高的一名选手。 */
function seedStatsSelection() {
  if (statsSelectionSeeded || !statsPayload) return;
  statsSelectionSeeded = true;
  statsSelectedPlayers = new Set();
  for (const team of statsTeamOrder(statsPayload)) {
    const best = [...team.rows].sort((a, b) => Number(b.rating) - Number(a.rating)
      || Number(b.adr) - Number(a.adr) || Number(a.idx) - Number(b.idx))[0];
    if (best) statsSelectedPlayers.add(Number(best.idx));
  }
}

function statsChartPlayers(teams) {
  const players = [];
  const teamGroups = [];
  for (const team of teams) {
    teamGroups.push({
      id: String(team.idx), label: statsTeamLabel(team), cls: statsTeamClass(team),
    });
    for (const p of team.rows) {
      players.push({
        idx: Number(p.idx), name: p.name || `P${Number(p.idx) + 1}`,
        color: trendPlayerColor(p.idx), avatarUrl: statsAvatarUrl(p),
        teamId: Number(team.idx),
      });
    }
  }
  return { players, teamGroups };
}

function statsChartRounds(s) {
  return (s.per_round || []).map((r, i) => ({
    idx: Number.isInteger(r.idx) ? r.idx : i,
    winner: r.winner || '', duration: Number(r.duration) || 0,
  }));
}

function buildTrendData(groups, rounds, nPlayers, read) {
  const out = {};
  for (const group of groups) {
    for (const metric of group.metrics) {
      out[metric.id] = rounds.map((r, ri) => {
        const row = new Array(nPlayers).fill(null);
        for (let pi = 0; pi < nPlayers; pi++) {
          const v = read(metric.id, r, pi);
          row[pi] = Number.isFinite(v) ? Number(v) : null;
        }
        return row;
      });
    }
  }
  return out;
}

function tradTrendValue(id, r, pi) {
  const at = (k) => Number((r && r[k] && r[k][pi]) || 0);
  if (id === 'kill_diff') return at('kills') - at('deaths');
  if (id === 'net_damage') return at('damage') - at('damage_taken');
  return at(id);
}

function economyRounds(s) {
  const n = (s.players || []).length;
  return (s.economy && s.economy.rounds || []).map((er, ri) => {
    const values = new Array(n).fill(null);
    const deltas = new Array(n).fill(null);
    const items = Array.from({ length: n }, () => []);
    for (const tc of er.teams || []) {
      for (const pl of tc.players || []) {
        const pi = Number(pl.idx);
        if (pi < 0 || pi >= n) continue;
        if (pl.value != null && Number.isFinite(Number(pl.value))) {
          values[pi] = Number(pl.value);
          deltas[pi] = Number(pl.value) - (Number(tc.avg) || 0);
        }
        items[pi] = Array.isArray(pl.items) ? pl.items : [];
      }
    }
    return { idx: er.idx ?? ri, values, deltas, items };
  });
}

function paintTradTrendChart() {
  const host = $('stats-trad-chart');
  const s = statsPayload;
  if (!host || !s) return;
  const teams = statsTeamOrder(s);
  const { players, teamGroups } = statsChartPlayers(teams);
  const rounds = statsChartRounds(s);
  const groups = TREND_GROUPS.trad;
  const st = statsChartState.trad;
  const data = buildTrendData(groups, s.per_round || [], players.length, tradTrendValue);
  renderTrendChart(host, {
    chartKind: 'trad', groups, data, group: st.group, metric: st.metric,
    players, teamGroups, rounds, selected: statsSelectedPlayers,
    activeRoundIdx,
  });
}

function economyDetailText(rows, ri, pi) {
  const items = (rows[ri] && rows[ri].items && rows[ri].items[pi]) || [];
  if (!items.length) return t('replay.stats.economy.noItems');
  return items.map((it) => `${it.name} ${fmtMoney(it.price)}`).join(' · ');
}

function paintEconomyTrendChart() {
  const host = $('stats-econ-chart');
  const s = statsPayload;
  if (!host || !s) return;
  const teams = statsTeamOrder(s);
  const { players, teamGroups } = statsChartPlayers(teams);
  const rounds = statsChartRounds(s);
  const econ = economyRounds(s);
  const n = players.length;
  const data = {
    value: econ.map((r) => r.values.slice()),
    delta_avg: econ.map((r) => r.deltas.slice()),
  };
  const st = statsChartState.economy;
  const detail = (ri, pi) => (statsSelectedPlayers.size <= 3
    ? economyDetailText(econ, ri, pi) : '');
  renderTrendChart(host, {
    chartKind: 'economy', groups: TREND_GROUPS.economy, data,
    group: st.group, metric: st.metric, players, teamGroups, rounds,
    selected: statsSelectedPlayers, activeRoundIdx,
    tips: {
      value: { detail },
      delta_avg: { detail },
    },
  });
}

function aiTrendData(s, groups, nPlayers) {
  const byIdx = new Map(((aiStatsPayload && aiStatsPayload.players) || [])
    .map((row) => [Number(row.idx), row]));
  const rounds = s.per_round || [];
  const data = {};
  for (const group of groups) {
    for (const metric of group.metrics) {
      data[metric.id] = rounds.map((_, ri) => Array.from({ length: nPlayers }, (_, pi) => {
        const entry = ((byIdx.get(pi) || {}).per_round || [])[ri];
        if (!entry) return null;
        const v = entry[metric.id];
        if (Number.isFinite(v)) return Number(v);
        // 平均击杀影响力 / 对枪评分在没有对应事件的回合是 0% —— 线要落在
        // 0% 上，而不是在悬停里变成「—」。只认明确的分母为 0；缺少回合
        // 数据（AI 没算出来）仍然留空，别把「没有数据」伪装成 0%。
        if (metric.zeroWhenEmpty && Number(entry[metric.zeroWhenEmpty]) === 0) return 0;
        return null;
      }));
    }
  }
  return data;
}

function paintAiTrendChart() {
  const host = $('stats-ai-chart');
  const s = statsPayload;
  if (!host || !s || !aiStatsPayload) return;
  const teams = statsTeamOrder(s);
  const { players, teamGroups } = statsChartPlayers(teams);
  const rounds = statsChartRounds(s);
  const groups = TREND_GROUPS.ai;
  const st = statsChartState.ai;
  const data = aiTrendData(s, groups, players.length);
  renderTrendChart(host, {
    chartKind: 'ai', groups, data, group: st.group, metric: st.metric,
    players, teamGroups, rounds, selected: statsSelectedPlayers,
    activeRoundIdx,
  });
}

function statsRatioCell(a, b) {
  const a0 = Number(a) || 0;
  const b0 = Number(b) || 0;
  const pct = b0 ? Math.round((a0 * 1000) / b0) / 10 : 0;
  return `<td class="${a0 ? '' : 'zero'}">${a0}/${b0}<span class="stats-cell-sub">${pct}%</span></td>`;
}

/** 整场汇总：唯一的基础合计表。进阶列按需展开，不把 22 列一直摊在屏幕上。 */
function summaryTable(teams, expanded) {
  return teams.map((team) => {
    const cls = statsTeamClass(team);
    const rows = team.rows.map((p) => {
      const diff = p.kills - p.deaths;
      const dcls = diff > 0 ? 'good' : diff < 0 ? 'bad' : '';
      const rcls = p.rating >= 1.05 ? ' good' : p.rating < 0.9 ? ' bad' : '';
      const smokeOff = statsPayload && statsPayload.smoke_ok === false;
      const advanced = expanded ? `
        <td>${Number(p.first_kills) || 0}</td>
        <td>${Number(p.first_deaths) || 0}</td>
        ${statsRatioCell(p.openers, (Number(p.enemy_kills) || 0) + (Number(p.enemy_deaths) || 0))}
        ${statsRatioCell(p.side_kills, p.enemy_kills)}
        ${statsRatioCell(p.side_deaths, p.enemy_deaths)}
        ${smokeOff ? `<td class="zero" title="${escHtml(t('replay.stats.smokeUnavailable'))}">—</td>` : statsRatioCell(p.smoke_kills, p.enemy_kills)}
        <td>${Number(p.multi_kills) || 0}</td>
        ${statsRatioCell(p.clutch_wins, p.clutch_tries)}
        ${statsRatioCell(p.trades, p.deaths)}` : '';
      return `<tr>
          ${statsNameCell(p, cls)}
          <td>${p.kills}</td><td>${p.deaths}</td><td>${p.assists}</td>
          <td class="${dcls}">${diff > 0 ? '+' : ''}${diff}</td>
          <td>${p.kd}</td><td>${p.adr}</td><td>${p.kpr}</td>
          <td class="key">${p.kast_pct}%</td><td class="rating${rcls}">${p.rating}</td>
          <td>${p.hs_pct}%</td><td>${p.damage}</td><td>${p.damage_taken}</td>
          ${advanced}
        </tr>`;
    }).join('');
    return statsTeamHead(team, 13 + (expanded ? 9 : 0)) + rows;
  }).join('');
}

// ── 对位矩阵：行选手击杀 : 列选手击杀 ─────────────────────────────────────
//
// 服务端 `matchups` 是 n×n 的「击杀者 → 受害者」次数矩阵。前端只用两队交叉的
// 那一块：行 = `teams[0]`，列 = `teams[1]`；每格第一个数读 matrix[行][列]
// （行方击杀），第二个数读转置 matrix[列][行]（列方击杀，也就是行方的死亡）。
// 首杀 / AWP 是同一份矩阵另开的两个口径，不再请求一次 /api/stats。

function statsMatchupModeLabel(mode) {
  if (mode === 'first') return t('replay.stats.matchups.mode.first');
  if (mode === 'awp') return t('replay.stats.matchups.mode.awp');
  return t('replay.stats.matchups.mode.all');
}

function statsMatchupModeHint(mode) {
  if (mode === 'first') return t('replay.stats.matchups.hint.first');
  if (mode === 'awp') return t('replay.stats.matchups.hint.awp');
  return t('replay.stats.matchups.hint.all');
}

function tradMatchupBody(s, teams) {
  const m = s.matchups;
  const mode = STATS_MATCHUP_MODES.includes(statsMatchupMode) ? statsMatchupMode : 'all';
  const rowTeam = teams[0], colTeam = teams[1];
  const modeButtons = STATS_MATCHUP_MODES.map((id) => {
    const on = id === mode;
    return `<button type="button" class="matchup-mode${on ? ' active' : ''}"
        data-matchup-mode="${id}" aria-pressed="${on}"
        title="${escHtml(statsMatchupModeHint(id))}">${escHtml(statsMatchupModeLabel(id))}</button>`;
  }).join('');
  const header = `<div class="stats-rounds-head stats-matchup-head">
      <div class="section-title">${t('replay.stats.matchups.title')}<span class="hint">${
        escHtml(statsMatchupModeHint(mode))
      }</span></div>
      <div class="matchup-modes" role="group" aria-label="${
        escHtml(t('replay.stats.matchups.modeGroup'))
      }">${modeButtons}</div>
    </div>`;
  const intro = `<div class="stats-block stats-matchups-block">${header}`;

  if (!m || !Array.isArray(m.all) || !rowTeam || !colTeam) {
    return `${intro}<div class="stats-empty">${t('replay.stats.matchups.unavailable')}</div></div>`;
  }
  if (mode === 'awp' && m.awp_ok === false) {
    return `${intro}<div class="stats-empty">${t('replay.stats.matchups.awpUnavailable')}</div></div>`;
  }
  const grid = m[mode];
  if (!Array.isArray(grid)) {
    return `${intro}<div class="stats-empty">${t('replay.stats.matchups.unavailable')}</div></div>`;
  }

  const readCount = (from, to) => Number(grid[Number(from)]?.[Number(to)]) || 0;
  const nameOf = (p) => p.name || `P${Number(p.idx) + 1}`;
  const rowLabel = statsTeamLabel(rowTeam);
  const colLabel = statsTeamLabel(colTeam);
  const rowClass = statsTeamClass(rowTeam);
  const colClass = statsTeamClass(colTeam);
  const axis = `<div class="matchup-axis">
      <span class="matchup-axis-team ${rowClass}"><i aria-hidden="true"></i><span class="matchup-axis-name">${
        escHtml(rowLabel)
      }</span><small>${t('replay.stats.matchups.row')}</small></span>
      <span class="matchup-axis-arrow" aria-hidden="true">→</span>
      <span class="matchup-axis-team ${colClass}"><i aria-hidden="true"></i><span class="matchup-axis-name">${
        escHtml(colLabel)
      }</span><small>${t('replay.stats.matchups.col')}</small></span>
    </div>`;
  const legend = `<div class="matchup-legend">
      <span class="matchup-legend-item"><i class="matchup-swatch kill" aria-hidden="true"></i>${
        t('replay.stats.matchups.killsLegend')
      }</span>
      <span class="matchup-legend-item"><i class="matchup-swatch death" aria-hidden="true"></i>${
        t('replay.stats.matchups.deathsLegend')
      }</span>
    </div>`;

  const colHeads = colTeam.rows.map((p) => {
    const name = nameOf(p);
    return `<th scope="col" class="matchup-player-col" data-matchup-col="${Number(p.idx)}"
        title="${escHtml(name)}"><span class="matchup-player-head">${
        statsAvatar(p, 'stats-matchup-avatar')
      }<span class="matchup-player-name">${escHtml(name)}</span></span></th>`;
  }).join('');

  const bodyRows = rowTeam.rows.map((r) => {
    const rn = nameOf(r);
    const cells = colTeam.rows.map((c) => {
      const cn = nameOf(c);
      const kills = readCount(r.idx, c.idx);
      const deaths = readCount(c.idx, r.idx);
      const title = t('replay.stats.matchups.cellTitle', { a: rn, b: cn, k: kills, d: deaths });
      return `<td class="matchup-cell${kills || deaths ? '' : ' is-zero'}"
          data-matchup-row="${Number(r.idx)}" data-matchup-col="${Number(c.idx)}"
          title="${escHtml(title)}" aria-label="${escHtml(title)}">
          <span class="matchup-cell-score"><b class="matchup-kill">${kills}</b><span
              class="matchup-sep" aria-hidden="true">:</span><span class="matchup-death">${
                deaths
              }</span></span>
        </td>`;
    }).join('');
    return `<tr>
        <th scope="row" class="matchup-player-row" data-matchup-row="${Number(r.idx)}"
            title="${escHtml(rn)}"><span class="matchup-player-head">${
          statsAvatar(r, 'stats-matchup-avatar')
        }<span class="matchup-player-name">${escHtml(rn)}</span></span></th>
        ${cells}
      </tr>`;
  }).join('');

  const extraNote = mode === 'first' ? ` ${t('replay.stats.matchups.firstNote')}`
    : mode === 'awp' ? ` ${t('replay.stats.matchups.awpNote')}` : '';
  const caption = t('replay.stats.matchups.caption', { row: rowLabel, col: colLabel });
  return `${intro}
      <div class="matchup-panel">
        <div class="matchup-meta">${axis}${legend}</div>
        <div class="stats-table-scroll matchup-scroll">
          <table class="stats-matchup-table">
            <caption class="sr-only">${escHtml(caption)}</caption>
            <thead><tr>
              <th scope="col" class="matchup-corner"
                  aria-label="${escHtml(t('replay.stats.matchups.cornerLabel'))}"><span
                    class="matchup-corner-key" aria-hidden="true">K : D</span></th>
              ${colHeads}
            </tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
      </div>
      <div class="stats-note stats-matchup-note">${t('replay.stats.matchups.note')}${extraNote}</div>
    </div>`;
}

/** 整场汇总表：保留整场口径，保留所有首杀 / 先手 / 侧背身 / 穿烟等细节。 */
function tradDuelBody(s, teams) {
  // 平台把赛前热身也录进 demo 时（5E 就是），热身击杀曾经算进第一回合。
  const warm = s.warmup_kills
    ? `<div class="stats-note">${t('replay.stats.warmupNote', { n: s.warmup_kills })}</div>`
    : '';
  const advancedHead = statsSummaryExpanded ? `
      ${tipTh(t('replay.stats.col.firstKill'), 'replay.stats.tip.firstKill')}
      ${tipTh(t('replay.stats.col.firstDeath'), 'replay.stats.tip.firstDeath')}
      ${tipTh(t('replay.stats.col.opener'), 'replay.stats.tip.opener')}
      ${tipTh(t('replay.stats.col.sideKill'), 'replay.stats.tip.sideKill')}
      ${tipTh(t('replay.stats.col.sideDeath'), 'replay.stats.tip.sideDeath')}
      ${tipTh(t('replay.stats.col.smokeKill'), 'replay.stats.tip.smokeKill')}
      ${tipTh(t('replay.stats.col.multi'), 'replay.stats.tip.multi')}
      ${tipTh(t('replay.stats.col.clutch'), 'replay.stats.tip.clutch')}
      ${tipTh(t('replay.stats.col.trade'), 'replay.stats.tip.trade')}` : '';
  return `
    <div class="stats-block stats-summary-block">
      <div class="stats-rounds-head stats-summary-head">
        <div class="section-title">${t('replay.stats.view.duels')}<span class="hint">${t('replay.stats.fullSummaryHint')}</span></div>
        <button type="button" class="stats-expand-toggle" data-stats-summary-toggle aria-expanded="${statsSummaryExpanded}">
          <span>${t(statsSummaryExpanded ? 'replay.stats.summary.collapse' : 'replay.stats.summary.expand')}</span>
          <svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M4 6l4 4 4-4"/></svg>
        </button>
      </div>
      <div class="stats-table-scroll stats-summary-scroll">
        <table class="stats-table stats-summary stats-summary-full${statsSummaryExpanded ? ' is-expanded' : ''}">
          <thead><tr>
            <th>${t('replay.stats.player')}</th><th>K</th><th>D</th><th>A</th><th>+/-</th><th>K/D</th>
            <th>ADR</th><th>KPR</th>
            ${tipTh(t('replay.stats.col.kast') + '%', 'replay.stats.tip.kast')}
            ${tipTh(t('replay.stats.col.rating'), 'replay.stats.tip.rating')}
            <th>${t('replay.stats.hs')}</th><th>${t('replay.stats.damage')}</th><th>${t('replay.stats.damageTaken')}</th>
            ${advancedHead}
          </tr></thead>
          <tbody>${summaryTable(teams, statsSummaryExpanded)}</tbody>
        </table>
      </div>
      ${warm}
      <div class="stats-note">${t('replay.stats.note')}${statsSummaryExpanded ? ' ' + t('replay.stats.extraNote') : ''}</div>
    </div>`;
}

/** 回合走势：同一张折线图换指标 / 多选选手，不再把整张矩阵铺出来。 */
function tradRoundsBody(s, teams) {
  return `
    <div class="stats-block stats-trend-block">
      <div class="stats-rounds-head">
        <div class="section-title">${t('replay.stats.view.rounds')}<span class="hint">${t('replay.stats.roundsHint')}</span></div>
      </div>
      <div id="stats-trad-chart"></div>
    </div>`;
}

// ── 经济：回合分类 + 装备价值时间线 ─────────────────────────────────────────
//
// 服务端 `stats.economy` 给的是「回合开局每队人均装备价值」和按五档算好的
// 分类。前端不重算价格或门槛：门槛和价目表版本也从响应里读，别让 JS 和
// Python 各有一份会漂移的价目表。

const ECON_DISPLAY_TYPES = ['full', 'half', 'force', 'eco', 'pistol'];
const ECON_TYPE_KEYS = {
  pistol: 'replay.stats.economy.type.pistol',
  eco: 'replay.stats.economy.type.eco',
  force: 'replay.stats.economy.type.force',
  half: 'replay.stats.economy.type.half',
  full: 'replay.stats.economy.type.full',
};

function econTypeLabel(type) {
  if (type === 'pistol') return t('replay.stats.economy.type.pistol');
  if (type === 'eco') return t('replay.stats.economy.type.eco');
  if (type === 'force') return t('replay.stats.economy.type.force');
  if (type === 'half') return t('replay.stats.economy.type.half');
  if (type === 'full') return t('replay.stats.economy.type.full');
  return '—';
}

function tradEconomySummary(e, teams) {
  const totalsByTeam = new Map((e.totals || []).map((row) => [Number(row.team), row]));
  return teams.map((team) => {
    const cls = statsTeamClass(team);
    const totals = totalsByTeam.get(Number(team.idx)) || {avg_value: 0, types: {}};
    const chips = ECON_DISPLAY_TYPES.map((type) => {
      const bucket = (totals.types || {})[type] || {rounds: 0, wins: 0};
      return `<span class="econ-type-chip econ-type-${type}">
        <span class="econ-type-name">${escHtml(econTypeLabel(type))}</span>
        <b>${Number(bucket.rounds) || 0}</b>
        <span class="econ-type-unit">${escHtml(t('replay.stats.economy.roundsUnit'))}</span>
        ${(Number(bucket.rounds) || 0) ? `<span class="econ-type-wins">${escHtml(
          t('replay.stats.economy.wins', {
            w: Number(bucket.wins) || 0, n: Number(bucket.rounds) || 0,
          }),
        )}</span>` : ''}
      </span>`;
    }).join('');
    return `<div class="stats-team-card econ-team-card ${cls}">
      <div class="econ-team-head">
        <div class="econ-team-id">
          <span class="stats-team-name">${escHtml(statsTeamLabel(team))}</span>
          <span class="stats-team-side">${escHtml(statsTeamSide(team))}</span>
        </div>
        <div class="econ-team-avg">
          <b>${fmtMoney(totals.avg_value)}</b>
          <span>${t('replay.stats.economy.avg')}</span>
        </div>
      </div>
      <div class="econ-type-chips">${chips}</div>
    </div>`;
  }).join('');
}

function tradEconomyTimeline(e, teams) {
  const rounds = e.rounds || [];
  const teamMetas = teams.slice(0, 2).map((team) => ({
    idx: Number(team.idx), cls: statsTeamClass(team), label: statsTeamLabel(team),
  }));
  let maxRaw = 0;
  for (const r of rounds) {
    for (const t of r.teams || []) maxRaw = Math.max(maxRaw, Number(t.avg) || 0);
  }
  const maxValue = Math.max(8000, Math.ceil(maxRaw / 2000) * 2000);
  // 五条线能读出台阶，又不至于像网格噪声：0 / 25% / 50% / 75% / 100%。
  const fractions = [0, 0.25, 0.5, 0.75, 1];
  const axis = fractions.map((f) => `<span style="top:${(1 - f) * 100}%">${
    escHtml(fmtMoneyShort(maxValue * f))
  }</span>`).join('');
  const grid = fractions.map((f) => `<i style="bottom:${f * 100}%"></i>`).join('');

  const columns = rounds.map((r) => {
    const byTeam = new Map((r.teams || []).map((t) => [Number(t.team), t]));
    const entries = teamMetas.map((m) => byTeam.get(m.idx) || {avg: 0, buy_type: null});
    const bars = entries.map((entry, ti) => {
      const pct = Math.min(100, Math.max(0, (Number(entry.avg) || 0) / maxValue * 100));
      const height = entry.avg > 0 ? Math.max(1.5, pct) : 0;
      return `<span class="econ-bar ${teamMetas[ti].cls}" style="height:${height}%"></span>`;
    }).join('');
    const tags = entries.map((entry, ti) =>
      `<span class="econ-round-tag">
        <i class="econ-mini-team ${teamMetas[ti].cls}"></i>
        <span class="econ-type-tag econ-type-${
          ECON_TYPE_KEYS[entry.buy_type] ? entry.buy_type : ''
        }">${escHtml(econTypeLabel(entry.buy_type))}</span>
      </span>`).join('');
    const a = entries[0] || {}, b = entries[1] || {};
    const aria = t('replay.stats.economy.roundAria', {
      n: r.idx + 1,
      a: teamMetas[0]?.label || '—', av: fmtMoney(a.avg),
      b: teamMetas[1]?.label || '—', bv: fmtMoney(b.avg),
    });
    return `<button type="button" class="econ-round" data-round-col="${r.idx}"
        title="${escHtml(aria)}" aria-label="${escHtml(aria)}">
      <span class="econ-bars">${bars}</span>
      <span class="econ-round-tags">${tags}</span>
      <span class="econ-round-no">${r.idx + 1}</span>
    </button>`;
  }).join('');

  const legend = teamMetas.map((m) =>
    `<span class="econ-team-legend-item"><i class="econ-swatch ${m.cls}"></i>${
      escHtml(m.label)
    }</span>`).join('');

  return `<div class="econ-chart">
      <div class="econ-yaxis" aria-hidden="true">${axis}</div>
      <div class="econ-scroll">
        <div class="econ-timeline" style="--econ-cols:${rounds.length};min-width:${
          Math.max(720, rounds.length * 44)
        }px">
          <div class="econ-gridlines" aria-hidden="true">${grid}</div>
          <div class="econ-rounds">${columns}</div>
        </div>
      </div>
    </div>
    <div class="econ-team-legend">${legend}</div>`;
}

function tradEconomyBody(s, teams) {
  const e = s.economy;
  if (!e || !e.available) {
    return `<div class="stats-block">
      <div class="section-title">${t('replay.stats.economy.title')}<span class="hint">${
        t('replay.stats.economy.hint')
      }</span></div>
      <div class="stats-empty">${t('replay.stats.economy.unavailable')}</div>
    </div>`;
  }
  const th = e.thresholds || {force: 1000, half: 2500, full: 4000};
  const unpriced = (e.unpriced || []).length
    ? `<div class="stats-note econ-unpriced">${escHtml(t('replay.stats.economy.unpriced', {
      items: (e.unpriced || []).join(', '),
    }))}</div>`
    : '';
  return `
    <div class="stats-block stats-econ-overview">
      <div class="section-title">${t('replay.stats.economy.title')}<span class="hint">${
        t('replay.stats.economy.hint')
      }</span></div>
      <div class="stats-team-grid econ-team-grid">${tradEconomySummary(e, teams)}</div>
      <details class="stats-method">
        <summary><span>${t('replay.stats.method')}</span><small>${t('replay.stats.methodHint')}</small></summary>
        <div class="stats-method-body">
          <p>${escHtml(t('replay.stats.economy.rule', {
            force: fmtMoney(th.force), half: fmtMoney(th.half), full: fmtMoney(th.full),
          }))}</p>
          <p>${escHtml(t('replay.stats.economy.note', {
            version: e.price_version || '—',
          }))}</p>
          ${unpriced}
        </div>
      </details>
    </div>
    <div class="stats-block stats-econ-timeline-block">
      <div class="stats-rounds-head">
        <div class="section-title">${t('replay.stats.economy.timeline')}<span class="hint">${
          t('replay.stats.economy.timelineHint')
        }</span></div>
      </div>
      ${tradEconomyTimeline(e, teams)}
    </div>
    <div class="stats-block stats-trend-block">
      <div class="stats-rounds-head">
        <div class="section-title">${t('replay.stats.economy.playerTrend')}<span class="hint">${
          t('replay.stats.economy.playerTrendHint')
        }</span></div>
      </div>
      <div id="stats-econ-chart"></div>
      <div class="stats-note stats-chart-note">${t('replay.stats.economy.chartHint')}</div>
    </div>`;
}

function tradBody(s, teams) {
  if (statsView === 'matchups') return tradMatchupBody(s, teams);
  if (statsView === 'duels') return tradDuelBody(s, teams);
  if (statsView === 'rounds') return tradRoundsBody(s, teams);
  if (statsView === 'economy') return tradEconomyBody(s, teams);
  return statsOverviewBody(s, teams);
}

function aiBody(s, teams) {
  if (aiStatsLoading) {
    return `<div class="stats-block">
        <div class="section-title">${t('replay.stats.ai.analyzing')}</div>
        <div class="stats-progress"><div id="stats-progress-fill" class="stats-progress-fill"></div></div>
        <div class="stats-progress-text">
          <span class="stage" id="stats-progress-stage">${escHtml(aiStatsStage)}</span>
          <span id="stats-progress-pct"></span>
        </div>
        <div class="stats-note">${t('replay.stats.ai.progressNote')}</div>
      </div>`;
  }
  if (aiStatsError) {
    return `<div class="stats-block">
        <div class="section-title">${t('replay.stats.ai.title')}</div>
        <div class="stats-empty">${t('replay.stats.ai.fail', { msg: escHtml(aiStatsError.message) })}</div>
        <div class="stats-note"><button id="stats-ai-retry" class="btn-glass">${t('replay.stats.ai.retry')}</button></div>
      </div>`;
  }
  if (!aiStatsPayload) {
    return `<div class="stats-block">
        <div class="section-title">${t('replay.stats.ai.title')}</div>
        <div class="stats-empty">${t('replay.stats.ai.idle')}</div>
      </div>`;
  }
  const p = aiStatsPayload;
  const rows = (p.players || []).length ? p.players : [];
  const head = AI_COLS.map((c) => tipTh(t(c.label), c.tip)).join('');
  const body = teams.map((team) => {
    const cls = statsTeamClass(team);
    const tr = team.rows.map((pl) => {
      const row = rows[pl.idx] || {};
      return `<tr>${statsNameCell(pl, cls)}${AI_COLS.map((c) => c.cell(row)).join('')}</tr>`;
    }).join('');
    return statsTeamHead(team, AI_COLS.length + 1) + tr;
  }).join('');

  const meta = [
    t('replay.stats.ai.metaRounds', { n: p.rounds_total || 0 }),
    p.cached ? t('replay.stats.ai.fromCache')
      : t('replay.stats.ai.fresh', { s: (p.elapsed || 0).toFixed(0) }),
  ];
  if ((p.errors || []).length) meta.push(t('replay.stats.ai.metaErrors', { n: p.errors.length }));

  return `
    <div class="stats-block stats-trend-block">
      <div class="stats-rounds-head">
        <div class="section-title">${t('replay.stats.ai.trendTitle')}<span class="hint">${t('replay.stats.ai.trendHint')}</span></div>
      </div>
      <div id="stats-ai-chart"></div>
      <div class="stats-note stats-chart-note">${t('replay.stats.ai.trendNote')}</div>
    </div>
    <div class="stats-block stats-ai-summary-block">
      <div class="section-title">${t('replay.stats.ai.summaryTitle')}<span class="hint">${t('replay.stats.ai.sub')}</span></div>
      <div class="stats-table-scroll">
        <table class="stats-table stats-ai">
          <thead><tr><th>${t('replay.stats.player')}</th>${head}</tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
      <div class="stats-note">${meta.join(' · ')}</div>
    </div>
    <div class="stats-block stats-ai-kills-block">
      <div class="section-title">${t('replay.stats.ai.roundKills')}<span class="hint">${t('replay.stats.ai.roundKillsSub')}</span></div>
      <div id="stats-ai-round-kills"></div>
      <div class="stats-note">${t('replay.stats.ai.roundKillsNote')}</div>
    </div>`;
}

/** 第二层导航只在传统数据里出现；切到 AI 时藏起来，回来时恢复上次的子视图。 */
function syncStatsSubnav(visible) {
  const nav = $('stats-subtabs');
  if (!nav) return;
  nav.hidden = !(visible && statsTab === 'trad');
  nav.querySelectorAll('.stats-subtab').forEach((btn) => {
    const on = btn.dataset.statsView === statsView;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-selected', String(on));
  });
}

function switchStatsView(view) {
  if (!['overview', 'duels', 'rounds', 'economy', 'matchups'].includes(view)) return;
  statsView = view;
  renderStats();
  const body = $('stats-body');
  if (body) body.scrollTop = 0;
  const btn = document.querySelector(`.stats-subtab[data-stats-view="${view}"]`);
  if (btn) btn.focus({ preventScroll: true });
}

/** 重画统计内容但守住滚动位置，并把键盘焦点还给刚才那个控件。 */
function rerenderStatsView(focusSelector = '') {
  const body = $('stats-body');
  const top = body ? body.scrollTop : 0;
  renderStats();
  if (body) body.scrollTop = top;
  const target = focusSelector ? body?.querySelector(focusSelector) : null;
  if (target) target.focus({ preventScroll: true });
}

function renderStats() {
  const s = statsPayload;
  if (!s) return;
  setMapLogo($('stats-map-logo'), s.map);
  const teams = statsTeamOrder(s);
  const nPlayers = (s.players || []).length;
  const scores = (s.teams || []).map((team) => Number(team.score));
  const hasScore = scores.length === 2 && scores.every(Number.isFinite);
  $('stats-subtitle').textContent = hasScore
    ? t('replay.stats.subtitleScore', {
      map: s.map || '—', a: scores[0], b: scores[1],
      rounds: s.rounds || 0, players: nPlayers,
    })
    : t('replay.stats.subtitle', {
      map: s.map || '—', rounds: s.rounds || 0, players: nPlayers,
    });

  if (!nPlayers) {
    $('stats-body').innerHTML = `<div class="placeholder-text">${t('replay.stats.empty')}</div>`;
    syncStatsSubnav(false);
    return;
  }

  $('stats-body').innerHTML = statsTab === 'trad' ? tradBody(s, teams) : aiBody(s, teams);
  syncStatsSubnav(true);
  if (statsTab === 'trad') {
    if (statsView === 'rounds') paintTradTrendChart();
    else if (statsView === 'economy') paintEconomyTrendChart();
  } else if (aiStatsPayload) {
    paintAiTrendChart();
  }
  markActiveStatsColumn();
}

/** 回合内秒数 → `m:ss.d`（不足 1 分钟只写秒，和转播的时间轴一致）。 */
function killClock(sec) {
  if (!Number.isFinite(sec)) return '—';
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return m ? `${m}:${s.toFixed(1).padStart(4, '0')}` : `${s.toFixed(1)}s`;
}

/** 贡献带符号：两位小数，避免小额分配被四舍五入成 0.0%。 */
function signedContributionPct(v) {
  if (!Number.isFinite(v)) return '—';
  const pct = Math.round(v * 10000) / 100;
  if (Math.abs(pct) < 0.005) return '0.00%';
  return `${pct > 0 ? '+' : '−'}${Math.abs(pct).toFixed(2)}%`;
}

function contributionTone(v) {
  if (!Number.isFinite(v) || Math.abs(v) < 0.00005) return 'zero';
  return v > 0 ? 'pos' : 'neg';
}

/**
 * 本回合击杀：把这一回合**所有 CT / T 之间的击杀**按时间列出来。
 *
 * 数据就是 AI 回合载荷里的 `kills`（`stats.round_kills_payload` 落盘的那份），
 * 不需要再跑模型：
 *   * `p`      = P(受害者赢) —— 对枪评分读的同一列，也就是「难度」；
 *   * `p_kill` = 1 − p = P(击杀者赢) —— 界面上叫「击杀概率」；
 *   * `contributions` = 这次死亡的回合影响力分摊：死者 −d；所有打伤他的对手
 *     按原始伤害占比 y/x 分 +d。贡献值跟「平均回合影响力」用的是同一份数。
 *
 * `p.kills[idx] === null` 是"这个回合没算出来"（不是"没有击杀"）；`[]` 才是
 * 真的没有符合条件的击杀（自杀 / C4 / 队友击杀 / 热身都不算）。
 */
function paintAiRoundKills(idx) {
  const host = $('stats-ai-round-kills');
  if (!host) return;
  const p = aiStatsPayload;
  const s = statsPayload;
  if (!p || !s) { host.innerHTML = ''; return; }
  const round = (s.per_round || [])[idx] || null;
  const roundBits = [];
  if (round) {
    roundBits.push(`<span class="ai-kills-round">${escHtml(t('replay.stats.pickRound', { n: round.idx + 1 }))}</span>`);
    if (round.winner) roundBits.push(`<span class="ai-kills-result">${round.winner} ${t('replay.stats.won')}</span>`);
    if (round.duration) roundBits.push(`<span>${Math.round(Number(round.duration) || 0)}s</span>`);
  }
  const roundLine = roundBits.length
    ? `<div class="ai-kills-context">${roundBits.join('')}</div>` : '';
  const kills = Array.isArray(p.kills) ? p.kills[idx] : null;
  if (kills == null) {
    host.innerHTML = roundLine + `<div class="stats-empty">${t('replay.stats.ai.roundKillsNoData')}</div>`;
    return;
  }
  if (!kills.length) {
    host.innerHTML = roundLine + `<div class="stats-empty">${t('replay.stats.ai.roundKillsEmpty')}</div>`;
    return;
  }
  // 名字 / 队伍颜色和上面几张表同源（`statsTeamOrder` 已经排好序，这里只要查表）。
  const meta = new Map();
  for (const team of statsTeamOrder(s)) {
    const cls = statsTeamClass(team);
    for (const pl of team.rows) meta.set(Number(pl.idx), { player: pl, cls });
  }
  const nameOf = (slot) => {
    const n = Number(slot);
    const hit = meta.get(n);
    const player = (hit && hit.player) || { idx: n, name: `P${n + 1}`, steamid: '' };
    return {
      idx: n,
      name: player.name || `P${n + 1}`,
      cls: (hit && hit.cls) || '',
      player,
    };
  };
  const ratio = (x) => (x == null ? NaN : Number(x));
  const cards = kills.map((k) => {
    const a = nameOf(k.a);
    const v = nameOf(k.v);
    const chance = ratio(k.p_kill);
    const difficulty = ratio(k.p);
    const winSwing = ratio(k.win_swing);
    const damageTotal = ratio(k.damage_total);
    const difficultyPct = Number.isFinite(difficulty)
      ? Math.max(0, Math.min(100, difficulty * 100)) : 0;
    const contributors = (Array.isArray(k.contributions) ? k.contributions : [])
      .map((c) => ({
        idx: Number(c.idx),
        contribution: Number(c.contribution),
        damage: c.damage == null ? null : Number(c.damage),
        share: c.share == null ? null : Number(c.share),
        victim: c.role === 'victim' || Number(c.idx) === Number(k.v),
      }))
      .sort((x, y) => Number(x.victim) - Number(y.victim)
        || (Number(y.contribution) || 0) - (Number(x.contribution) || 0)
        || x.idx - y.idx);
    const contribRows = contributors.map((c) => {
      const who = nameOf(c.idx);
      const role = c.victim ? t('replay.stats.ai.victim')
        : c.idx === a.idx ? t('replay.stats.ai.killer') : '';
      const hasShare = !c.victim && Number.isFinite(c.damage) && Number.isFinite(c.share);
      const shareText = hasShare ? t('replay.stats.ai.killDamageShare', {
        damage: Math.round(c.damage),
        share: `${(c.share * 100).toFixed(1)}%`,
      }) : '';
      return `<div class="ai-kill-contrib-row ${who.cls}${c.victim ? ' is-victim' : ''}">
          ${statsAvatar(who.player, 'ai-kill-contrib-avatar')}
          <div class="ai-kill-contrib-person">
            <span class="ai-kill-contrib-name"><span class="ai-kill-contrib-id" title="${escHtml(who.name)}">${escHtml(who.name)}</span>${
              role ? `<em class="ai-kill-contrib-role">${escHtml(role)}</em>` : ''
            }</span>
            ${shareText ? `<span class="ai-kill-contrib-meta">${escHtml(shareText)}</span>` : ''}
          </div>
          <strong class="ai-kill-contrib-value ${contributionTone(c.contribution)}">${
            signedContributionPct(c.contribution)
          }</strong>
        </div>`;
    }).join('');
    const contrib = contributors.length
      ? `<div class="ai-kill-contrib-list">${contribRows}</div>`
      : `<div class="ai-kill-contrib-empty">${t('replay.stats.ai.killContribNoData')}</div>`;
    return `<article class="ai-kill-card${a.cls ? ` ai-kill-side-${a.cls}` : ''}">
        <div class="ai-kill-top">
          <span class="ai-kill-time"><span class="sr-only">${t('replay.stats.ai.killTime')} </span>${killClock(ratio(k.sec))}</span>
          <span class="ai-kill-difficulty"><small>${t('replay.stats.ai.killDifficultyCol')}</small><b>${aiPct(difficulty)}</b></span>
        </div>
        <div class="ai-kill-duel">
          <b class="${a.cls}" title="${escHtml(a.name)}">${escHtml(a.name)}</b><svg viewBox="0 0 18 12" aria-hidden="true" focusable="false"><path d="M1 6h15M11 1l5 5-5 5"/></svg><b class="${v.cls}" title="${escHtml(v.name)}">${escHtml(v.name)}</b>
        </div>
        <div class="ai-kill-facts">
          <span><small>${t('replay.stats.ai.killChance')}</small><b>${aiPct(chance)}</b></span>
          <span><small>${t('replay.stats.ai.killWinSwing')}</small><b class="${contributionTone(winSwing)}">${signedContributionPct(winSwing)}</b></span>
        </div>
        <div class="ai-kill-bar" aria-hidden="true"><i style="width:${difficultyPct}%"></i></div>
        <div class="ai-kill-contrib">
          <div class="ai-kill-contrib-head" title="${escHtml(t('replay.stats.ai.killContribHint'))}"><span>${t('replay.stats.ai.killContrib')}</span><small>${
            Number.isFinite(damageTotal) ? t('replay.stats.ai.killDamageTotal', { n: Math.round(damageTotal) }) : ''
          }</small></div>
          ${contrib}
        </div>
      </article>`;
  }).join('');
  host.innerHTML = roundLine + `<div class="ai-kill-list">${cards}</div>`;
}

/** 把"当前回合"在弹窗里标出来。弹窗开着时换回合也会跟着动。 */
function markActiveStatsColumn() {
  const modal = $('stats-modal');
  if (!modal || modal.classList.contains('hidden')) return;
  paintActiveRound(activeRoundIdx);
  // AI 的逐击杀卡片跟着回放回合走；折线图 / 经济柱状图用 data-round-col 的
  // active class 高亮，paintActiveRound 已经一并换了。
  if (statsTab === 'ai' && aiStatsPayload) paintAiRoundKills(activeRoundIdx);
}

/** 只挪高亮、不动表格内容：换回合是异步的（round 要重新取），点下去先把高亮
 *  挪过去，不然那半秒看着像"点了没反应"。 */
function paintActiveRound(idx) {
  $('stats-modal')?.querySelectorAll('[data-round-col]').forEach((el) => {
    el.classList.toggle('active', Number(el.dataset.roundCol) === idx);
  });
}

// ── 分享图（单场）──────────────────────────────────────────────────────────
//
// 数据全部来自已经在页面里的两份载荷：`statsPayload`（传统）和
// `aiStatsPayload`（AI，点了页签才有）。队名 / 真实比分 / 雷达缩略图 / 平台
// 来源只有 Demo 库那一行才有，所以从批次条目里补 —— 不在批次里（直接开会话，
// 或者拖一个 .csz 进来）时退回"队伍 A / 队伍 B"、并且**不写来源**：那种情况下
// 页面里根本没有平台信息（`loadedSource` 是文件名，不是平台）。
//
// 画法在 /static/js/share-card.js，和玩家页共用；那边不管 url 布局，只管
// 拿 spec 画图。

function activeBatchItem() {
  const sel = $('batch-select');
  const path = sel && sel.dataset.activePath;
  if (!path) return null;
  return (batchItems || []).find((it) => it.csz_path === path) || null;
}

function shareMatchSpec() {
  const s = statsPayload;
  if (!s) return null;
  const item = activeBatchItem();
  const aiByIdx = new Map();
  for (const row of (aiStatsPayload && aiStatsPayload.players) || []) {
    aiByIdx.set(Number(row.idx), row);
  }
  const byIdx = new Map((s.players || []).map((p) => [Number(p.idx), p]));

  const teams = (s.teams || []).map((team) => ({
    idx: team.idx,
    // 服务端的 label 只是占位名；有 Demo 库条目时用它的真实队名。
    label: batchTeamName(team.idx),
    score: team.score,
    side0: team.side0,
    players: (team.players || []).map((i) => {
      const p = byIdx.get(Number(i)) || {};
      return {
        name: p.name,
        kills: p.kills,
        deaths: p.deaths,
        assists: p.assists,
        headshots: p.headshots,
        kd: p.kd,
        adr: p.adr,
        rating: p.rating,
        kast_pct: p.kast_pct,
        ai: aiByIdx.get(Number(i)) || null,
      };
    }),
  }));

  const rounds = s.rounds || 0;
  return {
    kind: 'match',
    teams,
    ai: Boolean(aiStatsPayload),
    map: s.map || (item && item.map) || '',
    rounds,
    source: item ? item.source : '',   // 平台代码（5E / 完美 / 官匹），图里翻成显示名
    date: item ? item.date : '',
    thumb: item ? item.thumb : null,
    filename: (item && item.name) || s.map || 'match',
  };
}

async function shareMatchImage() {
  const spec = shareMatchSpec();
  if (!spec) {
    showToast(t('replay.stats.empty'), true);
    return;
  }
  const btn = $('btn-stats-share');
  if (btn) btn.disabled = true;
  try {
    const out = await downloadCard(spec, t);
    showToast(t('common.share.done', { name: out.filename }));
  } catch (err) {
    showToast(t('common.share.fail', { msg: err.message }), true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function currentTick() {
  if (!currentRound) return -1;
  return currentRound.ticks[Math.min(currentSampleIdx, currentRound.ticks.length - 1)];
}

// ═══════════════════════════════════════════════════════════════════════
// 玩家面板
// ═══════════════════════════════════════════════════════════════════════

let expandedPlayerIdx = -1;

/**
 * 「跟随选中玩家」开关（「图层」菜单里的 `toggle-cam-follow`，默认开）。
 * 关掉 = 立刻停掉当前跟随，并且之后选中玩家只飞过去、不跟。
 */
let followEnabled = true;

// ═══════════════════════════════════════════════════════════════════════
// 第一人称摄像机（左侧卡片 → 摄像机 → 第一人称）
//
// 这里只做「进入 / 退出 + HUD」。镜头本身由 scene.js 的 `cameraMode = 'first'`
// 每帧按 focusedPlayerIdx 的 yaw / pitch / eye_height 摆好；本文件负责：
//   * 进入时锁死 OrbitControls，**存下进入前的 orbit 机位**，退出时原样还原；
//   * 把选中卡片 / 下拉框 / HUD 三方状态同步；
//   * 每帧把该选手的血量、护甲、头盔、装备写进 HUD。
//
// `firstPersonIdx >= 0` 是唯一可信的「第一人称模式开着」标志。不要用
// `cameraMode === 'first'` 判断：测试 / 调试钩子也会直接调 setCameraMode('first')，
// 那种情况下没有 HUD，也不该改卡片状态。
// ═══════════════════════════════════════════════════════════════════════

/** 正在以第一人称观察的玩家下标；-1 = 没开。 */
let firstPersonIdx = -1;

/** 进入第一人称之前的 orbit 机位（退出时恢复，保证「退出后能正常移动」）。 */
let fpSavedView = null;

function isFirstPerson() { return firstPersonIdx >= 0; }

/** 把所有卡片上的摄像机下拉框同步成当前状态。 */
function syncCameraSelects() {
  for (let i = 0; i < 10; i++) {
    const sel = $(`player-cam-${i}`);
    if (sel) sel.value = i === firstPersonIdx ? 'first' : 'follow';
  }
  for (let i = 0; i < 10; i++) {
    const card = $(`player-card-${i}`);
    if (card) card.classList.toggle('fp-source', i === firstPersonIdx);
  }
}

// ── 玩家面板：装备剪影 / 血量环 / 护甲图标 ───────────────────────────────
//
// 头像、状态、护甲和整套装备都只在卡片上画一次；展开详情只剩摄像机和下方
// 的遥测数据，不再复制一份头像 / 名字 / 装备。装备只画 silhouette，当前使用
// 的那件用 `.is-active` 点亮成白色。图标是 Valve 的 512×384 颜色图，用 CSS
// filter 压成单色剪影（透明度只作用在图片 alpha 上，透明底不会被染色）。

const ARMOR_SHIELD_SVG = `<svg class="pc-armor-svg pc-armor-shield" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/></svg>`;
const ARMOR_HELMET_SVG = `<svg class="pc-armor-svg pc-armor-helmet" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 18a1 1 0 0 0 1 1h18a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1H3a1 1 0 0 0-1 1v2z"/><path d="M10 10V5a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v5"/><path d="M4 15v-3a6 6 0 0 1 6-6"/><path d="M14 6a6 6 0 0 1 6 6v3"/></svg>`;
const DEFUSER_SVG = `<svg class="pc-defuser-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6" cy="6" r="3"/><path d="M8.12 8.12 12 12"/><path d="M20 4 8.12 15.88"/><circle cx="6" cy="18" r="3"/><path d="M14.8 14.8 20 20"/></svg>`;
const CHEVRON_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>`;
const CAMERA_SVG = `<svg class="pd-cam-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m22 8-6 4 6 4V8Z"/><rect x="2" y="6" width="14" height="12" rx="2"/></svg>`;

/** 玩家头像沿用统计弹窗那一份（Steam 头像 + 名字首字兜底）。 */
function playerAvatarHtml(i) {
  const p = (matchData.players || [])[i] || {};
  return statsAvatar({
    name: p.name || `P${i + 1}`,
    steamid: p.steamid || '',
    idx: i,
  }, 'pc-avatar');
}

/** 环形血条：SVG/CSS 都不画数字，数字落在头像右下角的小徽章里。 */
function playerHpHtml(i) {
  return `<div class="pc-hp-wrap" role="img" aria-label="${escHtml(t('replay.player.hp'))}">
      <span class="pc-hp-ring" aria-hidden="true"></span>
      ${playerAvatarHtml(i)}
      <span class="pc-hp">—</span>
    </div>`;
}

function updatePlayerHp(wrap, hp, alive) {
  if (!wrap) return;
  const n = alive ? Math.max(0, Math.min(100, Math.round(hp || 0))) : 0;
  wrap.style.setProperty('--hp', String(n));
  wrap.classList.toggle('low', alive && n <= 30);
  wrap.setAttribute('aria-label', alive
    ? `${t('replay.player.hp')} ${n} / 100`
    : t('replay.player.status.dead'));
  const num = wrap.querySelector('.pc-hp');
  if (num) {
    num.textContent = alive ? String(n) : '✕';
    num.classList.toggle('low', alive && n <= 30);
  }
}

function equipmentItemHtml(name, kind, active) {
  const label = active ? t('replay.player.equip.current', { name }) : name;
  return `<span class="eq-item eq-${kind}${active ? ' is-active' : ''}" role="img"
      title="${escHtml(label)}" aria-label="${escHtml(label)}">
      <img class="eq-img" data-eq-name="${escHtml(name)}" alt="" decoding="async">
    </span>`;
}

/** 图标映射是异步加载的；没加载好时 weaponIconUrl 的 onReady 回来再补 src。 */
function hydrateLoadoutIcons(root) {
  for (const img of root.querySelectorAll('img.eq-img[data-eq-name]')) {
    if (img.getAttribute('src')) continue;
    const name = img.dataset.eqName;
    const url = weaponIconUrl(name, (readyUrl) => {
      if (readyUrl && img.isConnected) img.src = readyUrl;
    });
    if (url) img.src = url;
  }
}

function loadoutMarkup(st) {
  if (!st.alive) return `<span class="ld-empty">${escHtml(t('replay.player.status.dead'))}</span>`;
  const activeName = st.weapon >= 0
    ? weaponName(st.weapon).replace(/^weapon_/i, '')
    : '';
  const loadout = buildPlayerLoadout(
    (st.inventory || []).map((id) => weaponName(id)),
    activeName,
  );
  if (!hasLoadout(loadout)) {
    return `<span class="ld-empty">${escHtml(t('replay.player.noEquipment'))}</span>`;
  }
  const item = (name, kind) => equipmentItemHtml(name, kind, name === activeName);
  const main = [
    ...loadout.primary.map((name) => item(name, 'primary')),
    ...loadout.secondary.map((name) => item(name, 'secondary')),
    ...loadout.knife.map((name) => item(name, 'knife')),
  ].join('');
  const utility = loadout.utility.map((name) => item(name, 'utility')).join('');
  return (main ? `<div class="ld-main">${main}</div>` : '')
    + (utility ? `<div class="ld-utility" role="group"
        aria-label="${escHtml(t('replay.player.utility'))}">${utility}</div>` : '');
}

/**
 * 只在状态真正变化时重建装备 DOM。updatePlayerPanelFrame 每帧都会走，所以
 * 不能每帧 innerHTML（会打断 img 加载、也浪费）。用 inventory 的 id 串做
 * 签名：没有 inventory 的旧文件里 inventoryAt() 每次都返回一个新的空数组，
 * 所以不能只比数组引用（否则空数组会每帧重建）。
 */
function syncPlayerLoadout(el, st) {
  if (!el) return;
  const inv = st.inventory || [];
  const sig = st.alive ? `${st.weapon}|${inv.join(',')}` : 'dead';
  if (el._loadoutSig === sig) return;
  el._loadoutSig = sig;
  el.innerHTML = loadoutMarkup(st);
  hydrateLoadoutIcons(el);
}

/** 护甲图标四态的可读提示（也顺便让 i18n 扫描器看得见每个 key）。 */
function armorStateLabel(state) {
  if (state === 'both') return t('replay.player.armorState.both');
  if (state === 'armor') return t('replay.player.armorState.armor');
  if (state === 'helmet') return t('replay.player.armorState.helmet');
  return t('replay.player.armorState.none');
}

/**
 * 状态 / 护甲四态 / 拆弹器只画在卡片头部。它们以前在展开详情里又画一遍，
 * 于是点开后会看到同一副头像、同一行血量和同一套装备重复出现——这里统一
 * 更新卡片上的那一份，详情只负责摄像机与遥测。
 */
function updatePlayerVitals(card, st) {
  if (!card || !st) return;
  const status = card.querySelector('.pc-status');
  if (status) {
    const bits = [];
    if (st.flash > 0) bits.push(t('replay.player.flashed', { pct: Math.round(st.flash * 100) }));
    status.textContent = st.alive
      ? (bits.length ? bits.join(' · ') : t('replay.player.status.normal'))
      : t('replay.player.status.dead');
    status.dataset.state = !st.alive ? 'dead' : (bits.length ? 'flashed' : 'normal');
  }

  const armorChip = card.querySelector('.pc-armor-chip');
  if (armorChip) {
    const hasArmor = st.alive && st.armor > 0;
    const hasHelmet = st.alive && !!st.helmet;
    const armorState = !st.alive ? 'dead'
      : hasArmor ? (hasHelmet ? 'both' : 'armor')
        : (hasHelmet ? 'helmet' : 'none');
    armorChip.dataset.state = armorState;
    armorChip.classList.toggle('hidden', !st.alive);
    const armorValue = armorChip.querySelector('.pc-armor');
    if (armorValue) armorValue.textContent = st.alive ? String(Math.round(st.armor)) : '—';
    const armorTitle = st.alive ? armorStateLabel(armorState) : '';
    armorChip.title = armorTitle;
    armorChip.setAttribute('aria-label', armorTitle);
  }

  const defuserChip = card.querySelector('.pc-defuser-chip');
  if (defuserChip) defuserChip.classList.toggle('hidden', !(st.alive && st.defuser));
}

function updatePlayerPanel() {
  const list = $('player-list');
  if (!matchData || !currentRound) { list.innerHTML = '<div class="placeholder-text">—</div>'; return; }
  const names = matchData.players || [];
  // 头顶「选手 ID」写名字、不是槽位号；名字跟着对局走，换局刷一次就够
  setPlayerIdNames(names.map((p) => (p && p.name) || ''));
  const teams = currentRound.teams || [];
  list.innerHTML = '';
  expandedPlayerIdx = -1;

  const groups = { CT: [], T: [] };
  for (let i = 0; i < 10; i++) groups[teams[i] === 'T' ? 'T' : 'CT'].push(i);

  for (const team of ['CT', 'T']) {
    const grp = document.createElement('div');
    grp.className = `team-group ${team === 'CT' ? 'ct' : 't'}`;
    grp.innerHTML = `
      <div class="team-header">
        <span class="team-name">${team === 'CT' ? t('replay.team.ct') : t('replay.team.t')}</span>
        <span class="team-count">${t('replay.team.count', { n: groups[team].length })}</span>
      </div>`;
    for (const i of groups[team]) {
      const card = document.createElement('div');
      card.className = 'player-card';
      card.id = `player-card-${i}`;
      card.dataset.player = i;
      card.setAttribute('role', 'button');
      card.tabIndex = 0;
      card.setAttribute('aria-controls', `player-detail-${i}`);
      card.setAttribute('aria-expanded', 'false');
      card.innerHTML = `
        <div class="pc-main">
          ${playerHpHtml(i)}
          <div class="pc-info">
            <div class="pc-name-row">
              <span class="pc-idx">${String(i + 1).padStart(2, '0')}</span>
              <span class="pc-name">${escHtml((names[i] && names[i].name) || `P${i + 1}`)}</span>
              <span class="pc-chevron" aria-hidden="true">${CHEVRON_SVG}</span>
            </div>
            <div class="pc-vitals">
              <span class="pc-status" data-state="normal">—</span>
              <span class="pc-armor-chip" data-state="none">
                ${ARMOR_SHIELD_SVG}${ARMOR_HELMET_SVG}<b class="pc-armor">—</b>
              </span>
              <span class="pc-defuser-chip hidden">${DEFUSER_SVG}<span>${t('replay.player.defuser')}</span></span>
            </div>
          </div>
        </div>
        <div class="pc-gear">
          <div class="pc-loadout" role="group"
               aria-label="${escHtml(t('replay.player.equipment'))}"><span class="ld-empty">—</span></div>
        </div>`;
      const activateCard = () => {
        // 第一人称是「锁定」模式：点卡片不再换目标 / 收卡片，避免镜头被 UI
        // 带着跳走。要换人就先按 Esc / HUD 的退出按钮。
        if (isFirstPerson()) {
          showToast(t('replay.toast.fpLocked'), true);
          return;
        }
        if (togglePlayerDetail(i)) focusCameraOnPlayer(i);
      };
      card.addEventListener('click', activateCard);
      card.addEventListener('keydown', (e) => {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        e.stopPropagation();   // Space 的全局快捷键是播放 / 暂停
        activateCard();
      });
      grp.appendChild(card);

      const detail = document.createElement('div');
      detail.className = `player-detail hidden ${team === 'CT' ? 'ct' : 't'}`;
      detail.id = `player-detail-${i}`;
      detail.innerHTML = `
        <div class="pd-row pd-cam-row">
          <label class="pd-label pd-cam-label" for="player-cam-${i}">
            ${CAMERA_SVG}<span>${t('replay.player.camera')}</span>
          </label>
          <select class="pd-cam" id="player-cam-${i}"
                  title="${t('replay.player.cam.title')}">
            <option value="follow">${t('replay.player.cam.follow')}</option>
            <option value="first">${t('replay.player.cam.first')}</option>
          </select>
        </div>
        <div class="pd-stats">
          <div class="pd-row"><span class="pd-label">${t('replay.player.place')}</span><span class="pd-place">—</span></div>
          <div class="pd-row"><span class="pd-label">${t('replay.player.speed')}</span><b class="pd-v">—</b></div>
          <div class="pd-row"><span class="pd-label">${t('replay.player.groundRow')}</span><span class="pd-ground">—</span></div>
          <div class="pd-row"><span class="pd-label">${t('replay.player.crouchRow')}</span><span class="pd-crouch">—</span></div>
          <div class="pd-row"><span class="pd-label">${t('replay.player.eventsRow')}</span><span class="pd-events">—</span></div>
        </div>`;
      detail.querySelector('.pd-cam').addEventListener('change', (e) => {
        // 详情是卡片的兄弟节点，这里其实不会冒泡到卡片；停掉只是为了以后
        // 把下拉挪进卡片内部时行为不变。
        e.stopPropagation();
        if (e.target.value === 'first') enterFirstPerson(i);
        else exitFirstPerson({ toast: i === firstPersonIdx });
        e.target.blur();   // 交还键盘焦点，退出后 WASD 立刻可用
      });
      grp.appendChild(detail);
    }
    list.appendChild(grp);
  }
  syncCameraSelects();
}

function togglePlayerDetail(i, forceOpen = false) {
  const detail = $(`player-detail-${i}`);
  if (!detail) return false;
  const willOpen = forceOpen || detail.classList.contains('hidden');
  for (let p = 0; p < 10; p++) {
    $(`player-detail-${p}`)?.classList.add('hidden');
    $(`player-card-${p}`)?.classList.remove('expanded');
    $(`player-card-${p}`)?.setAttribute('aria-expanded', 'false');
  }
  if (willOpen) {
    detail.classList.remove('hidden');
    $(`player-card-${i}`)?.classList.add('expanded');
    $(`player-card-${i}`)?.setAttribute('aria-expanded', 'true');
    expandedPlayerIdx = i;
  } else {
    // 取消选中 = 也把相机跟随一起停掉（跟随的语义是「跟着选中的那个人」）
    expandedPlayerIdx = -1;
    setFollowPlayer(-1);
  }
  // 详情是点开才填的（每帧刷新只写可见的那张），立刻刷一次避免第一帧还是占位。
  updatePlayerPanelFrame();
  // 点选靠下的卡片时详情在折叠下方；把它滚进侧栏可见区（只滚最近的滚动容器）。
  if (willOpen) detail.scrollIntoView({ block: 'nearest' });
  return willOpen;
}

/**
 * 取消选中：关掉展开的卡片，并停掉相机跟随。WASD 手动接管镜头时走这里 ——
 * 「跟着某个人」和「我在推机位」同时成立的话，两边会抢同一个 controls.target。
 */
function deselectPlayer() {
  if (expandedPlayerIdx >= 0) togglePlayerDetail(expandedPlayerIdx);
  else setFollowPlayer(-1);   // 没有选中但还在跟（正常不会发生）：直接停
}

function pickPlayerAt(clientX, clientY) {
  if (!currentRound || !matchData) return;
  const rect = $('three-canvas').getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ndc = new THREE.Vector2(
    ((clientX - rect.left) / rect.width) * 2 - 1,
    -((clientY - rect.top) / rect.height) * 2 + 1
  );
  raycaster.setFromCamera(ndc, camera);
  raycaster.far = Infinity;
  raycaster.near = 0.1;

  const targets = [];
  scene.traverse((o) => {
    if (!o.visible) return;
    if (o.name && /^(player|dead-x)-\d+$/.test(o.name)) targets.push(o);
  });
  if (!targets.length) return;
  const hits = raycaster.intersectObjects(targets, true);
  if (!hits.length) return;
  let node = hits[0].object;
  while (node) {
    const m = node.name && node.name.match(/^(player|dead-x)-(\d+)$/);
    if (m) {
      const idx = parseInt(m[2], 10);
      togglePlayerDetail(idx, true);
      focusCameraOnPlayer(idx);
      return;
    }
    node = node.parent;
  }
}

/**
 * 进入某个选手的第一人称视角。
 *
 * 本函数不碰相机飞行 / 跟随：它只保存当前 orbit 机位，然后把镜头交给
 * scene.js 的 first 模式（每帧按这个人的 yaw/pitch/眼高重算）。
 * 因此进入后鼠标、滚轮、WASD、右键平移全部无效 —— controls.enabled = false。
 */
function enterFirstPerson(i) {
  if (!currentRound) {
    showToast(t('replay.toast.noData'), true);
    return false;
  }
  if (i < 0 || i >= 10) return false;
  const st = getPlayerState(i, currentSampleIdx);
  if (!st || !st.alive) {
    showToast(t('replay.toast.fpDead'), true);
    syncCameraSelects();
    return false;
  }
  if (firstPersonIdx === i && cameraMode === 'first') return true;

  // 选中这张卡片（只展开详情，不飞镜头 —— 第一人称下一帧就会接管相机）。
  // 卡片详情里的下拉框和这里必须指向同一个人。
  togglePlayerDetail(i, true);

  if (!isFirstPerson()) {
    // 存 orbit 机位。退出时原样还原，用户回到"进入之前那样"的相机位置。
    fpSavedView = {
      pos: camera.position.clone(),
      target: controls.target.clone(),
    };
  }

  firstPersonIdx = i;
  setCameraMode('first');
  setFocusedPlayer(i);
  $('viewport').classList.add('fp-active');
  $('fp-hud').classList.remove('hidden');
  $('fp-hud').setAttribute('aria-hidden', 'false');
  syncCameraSelects();
  updateAllVisuals();            // 立刻隐藏自己的模型并填 HUD

  const name = playerName(i) || `P${i + 1}`;
  showToast(t('replay.toast.fpEnter', { name }));
  return true;
}

/**
 * 退出第一人称，恢复进入之前的 orbit 机位（默认）。
 *
 * @param {{restore?: boolean, toast?: boolean, refresh?: boolean, revealModel?: boolean}} [opts]
 *   restore=false  —— 不还原机位（例如马上要飞到烟/火上，或换回合）。
 *   refresh=false  —— 不立即 updateAllVisuals（调用方本来就要刷新时省一趟）。
 *   revealModel=false —— 不把观察对象的模型重新显示（阵亡退出时用：updatePlayers()
 *     已经把尸体藏起来了，这里再设回 visible 会闪一帧）。
 */
function exitFirstPerson(opts = {}) {
  const { restore = true, toast = false, refresh = true, revealModel = true } = opts;
  if (!isFirstPerson()) return false;
  const idx = firstPersonIdx;
  firstPersonIdx = -1;           // 先清状态：下面 updateAllVisuals 不会再次触发退出

  setCameraMode('orbit');        // 同时 controls.enabled = true / 取消飞行动画
  setFocusedPlayer(-1);
  if (restore && fpSavedView) {
    // 关键：恢复的是**进入前**的 camera.position + controls.target，不是
    // "当前玩家旁边"。这样退出后的拖拽 / 滚轮 / WASD 与进入前完全一致。
    camera.position.copy(fpSavedView.pos);
    controls.target.copy(fpSavedView.target);
    controls.update();
  }
  fpSavedView = null;

  // 隐藏自己时连轨迹一起藏了（setPlayerModelVisible），退出要还回来；
  // 轨迹总开关关着的时候保持关着，不能因为退出就冒出一条线。
  if (revealModel) {
    setPlayerModelVisible(idx, true);
    if ($('toggle-trails')) setTrailsVisible($('toggle-trails').checked);
  }

  $('viewport').classList.remove('fp-active');
  $('fp-hud').classList.add('hidden');
  $('fp-hud').setAttribute('aria-hidden', 'true');
  syncCameraSelects();
  if (refresh) updateAllVisuals();

  if (toast) {
    const name = playerName(idx) || `P${idx + 1}`;
    showToast(t('replay.toast.fpExit', { name }));
  }
  return true;
}

/**
 * 每帧把观察对象的状态写进 HUD。
 * 只在 `firstPersonIdx >= 0` 时调用；`st` 可能是 null（数据正在切回合）。
 */
function updateFirstPersonHud(st) {
  if (!isFirstPerson()) return;
  const team = (currentRound && currentRound.teams && currentRound.teams[firstPersonIdx]) || '?';
  const teamEl = $('fp-team');
  teamEl.textContent = (team === 'T' || team === 'CT') ? team : '—';
  teamEl.classList.toggle('t', team === 'T');
  $('fp-name').textContent = playerName(firstPersonIdx) || `P${firstPersonIdx + 1}`;

  const hpNum = $('fp-hp');
  const hpFill = $('fp-hpfill');
  if (!st) {
    hpNum.textContent = '—';
    hpNum.classList.remove('low');
    hpFill.style.width = '0%';
    hpFill.classList.remove('low');
    $('fp-armor').textContent = '—';
    $('fp-helmet').textContent = '—';
    $('fp-weapon').textContent = '—';
    $('fp-inventory').textContent = '—';
    return;
  }

  const hp = Math.max(0, Math.min(100, Math.round(st.hp || 0)));
  hpNum.textContent = st.alive ? String(hp) : '✕';
  hpNum.classList.toggle('low', hp <= 30);
  hpFill.style.width = `${st.alive ? hp : 0}%`;
  hpFill.classList.toggle('low', hp <= 30);

  $('fp-armor').textContent = st.alive ? String(Math.round(st.armor || 0)) : '—';
  $('fp-helmet').textContent = st.alive
    ? (st.helmet ? t('replay.fp.has') : t('replay.fp.none')) : '—';

  const cur = shortWeaponName(st.weapon);
  $('fp-weapon').textContent = st.alive ? cur : '—';

  // inventory 里通常也包含手里那把，所以扣掉当前武器、再去重；
  // 死亡时数据是最后一帧的残留值，直接按空处理。
  const seen = new Set();
  const items = [];
  for (const id of (st.inventory || [])) {
    const n = shortWeaponName(id);
    if (!n || n === '—' || n === cur || seen.has(n)) continue;
    seen.add(n);
    items.push(n);
  }
  $('fp-inventory').textContent = st.alive
    ? (items.length ? items.join(' · ') : t('replay.fp.empty')) : '—';
}

/**
 * 选中一个玩家：把镜头飞到他旁边，然后**跟着他走**（见 scene.js 的相机跟随）。
 * 跟随只做平移，所以到位之后仍然可以拖鼠标绕着他转 / 滚轮缩放。
 *
 * 基准点用**这次飞行的目的地**（点击那一刻他的位置）灌进去：跟随是拿位移累加的，
 * 基准点要是从下一帧现取，这一帧的位移就丢了，镜头会永远差一个帧的量。
 */
function focusCameraOnPlayer(playerIdx, { toast = true } = {}) {
  // 第一人称是锁定模式；任何"飞到某人身旁"的动作都必须先退出它。
  if (isFirstPerson()) exitFirstPerson({ restore: false, refresh: false });
  if (cameraMode !== 'orbit') setCameraMode('orbit');
  const st = getPlayerState(playerIdx, currentSampleIdx);
  if (!st) return;
  const p = gameToThree(st.x, st.y, st.z);
  const wp = new THREE.Vector3(p.x, p.y, p.z);
  flyCameraTo(wp, 8, 5);   // flyCameraTo 自己会 clone，不会改 wp
  setFollowPlayer(followEnabled ? playerIdx : -1, wp);
  if (followEnabled && toast) {
    const name = playerName(playerIdx) || `P${playerIdx + 1}`;
    showToast(t('replay.toast.follow', { name }));
  }
}

function updateRoundStats() {
  if (!currentRound) return;
  $('stat-round').textContent = `#${currentRound.id ?? activeRoundIdx}`;
  $('stat-winner').textContent = currentRound.winner || '—';
  $('stat-reason').textContent = currentRound.end_reason || '—';
  $('stat-samples').textContent = fmtInt(currentRound.sample_count);
  $('round-stats').classList.remove('hidden');
}

function shortWeaponName(idx) {
  const n = weaponName(idx);
  return n.startsWith('weapon_') ? n.slice(7) : n;
}

function updatePlayerPanelFrame() {
  if (!currentRound) return;
  const states = getAllPlayerStates(currentSampleIdx);
  for (let i = 0; i < 10; i++) {
    const card = $(`player-card-${i}`);
    if (!card) continue;
    const st = states[i];
    const team = currentRound.teams[i];
    // className 是整串覆盖的（队伍 / 存活状态每帧都可能变），所以 `expanded`
    // / `fp-source` 得自己带过来 —— 不带的话下一帧刷新就被抹掉。
    const wasExpanded = card.classList.contains('expanded');
    const wasFpSource = card.classList.contains('fp-source');
    card.className = `player-card ${team === 'CT' ? 'ct' : 't'}`;
    if (wasExpanded) card.classList.add('expanded');
    if (wasFpSource) card.classList.add('fp-source');
    if (st) {
      card.classList.toggle('dead', !st.alive);
      updatePlayerHp(card.querySelector('.pc-hp-wrap'), st.hp, st.alive);
      syncPlayerLoadout(card.querySelector('.pc-loadout'), st);
      updatePlayerVitals(card, st);
    }

    const detail = $(`player-detail-${i}`);
    if (detail && !detail.classList.contains('hidden') && st) {
      const q = (sel) => detail.querySelector(sel);
      detail.classList.toggle('dead', !st.alive);
      if (q('.pd-place')) q('.pd-place').textContent = st.place != null ? placeName(st.place) : '—';
      if (q('.pd-v')) q('.pd-v').textContent = st.alive ? `${st.v.toFixed(0)} u/s` : '—';
      if (q('.pd-ground')) {
        q('.pd-ground').textContent = st.alive
          ? t('replay.player.ground', {
            ground: st.on_ground ? t('replay.player.onGround') : t('replay.player.airborne'),
            jump: st.jump,
            land: st.land,
          }) : '—';
      }
      if (q('.pd-events')) q('.pd-events').textContent = st.alive ? `${st.shots} / ${st.footsteps}` : '—';
      if (q('.pd-crouch')) {
        // 碰撞盒（阶跃，看 crouching）和眼高（连续，看 crouch）是两个量，
        // 所以分开写清楚，别让读的人以为盒子是渐变的。
        if (!st.alive) {
          q('.pd-crouch').textContent = '—';
        } else {
          const hull = st.crouching ? 54 : 72;
          q('.pd-crouch').textContent = t('replay.player.crouchEye', {
            crouch: st.crouch.toFixed(2),
            hull,
            eye: st.eye_height.toFixed(1),
          });
        }
      }
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════
// 击杀 / 事件
// ═══════════════════════════════════════════════════════════════════════

function addKillFeed(kill) {
  const feed = $('kill-feed');
  const item = document.createElement('div');
  item.className = 'kill-item';
  const wname = weaponName(kill.w);
  item.innerHTML = `
    <span class="killer">${playerName(kill.a)}</span>
    <span class="kweap">${wname}</span>
    <span class="victim">☠ ${playerName(kill.v)}</span>`;
  feed.appendChild(item);
  while (feed.children.length > 4) feed.removeChild(feed.firstChild);
  setTimeout(() => { if (item.parentNode) item.remove(); }, 5000);

  // 有官方武器图标就把文字换成图标。图标是 **512×384 非正方**，CSS 里定高不定宽，
  // 否则会被压扁。没有图标的武器（比如刀的各种皮肤）保留文字。
  const slot = item.querySelector('.kweap');
  const applyIcon = (url) => {
    if (!url || !slot || !slot.parentNode) return;
    const img = document.createElement('img');
    img.className = 'kweap-icon';
    img.src = url;
    img.alt = wname;
    img.title = wname;
    slot.replaceWith(img);
  };
  // 映射表可能还没加载好：这时返回 null，加载完会回调一次
  const url = weaponIconUrl(wname, applyIcon);
  if (url) applyIcon(url);
}

function handleReplayEvents(events) {
  if (!events) return;
  for (const k of (events.kills || [])) {
    addKillFeed(k);
    const victimState = getPlayerState(k.v, currentSampleIdx);
    if (victimState) {
      const v = gameToThree(victimState.x, victimState.y, victimState.z);
      showKillEffect(new THREE.Vector3(v.x, v.y, v.z));
    }
  }
}

// ═══════════════════════════════════════════════════════════════════════
// 子弹曳光
// ═══════════════════════════════════════════════════════════════════════

/**
 * 本回合的开火事件（精确 tick + 开枪者）。没有 `events.sound`（老 `.csz`）返回 null。
 */
function collectFireEvents() {
  const sound = currentRound && currentRound.events && currentRound.events.sound;
  if (!Array.isArray(sound)) return null;
  const fires = sound.filter((e) => e && e.ty === 'fire' && e.p >= 0);
  if (!fires.length) return null;
  fires.sort((a, b) => a.t - b.t);
  return fires;
}

/**
 * 为 `(fromTick, toTick]` 这段里的每一发开火生成一条曳光。
 *
 * 只在**正常播放**（一帧推进若干个采样点）时调用；拖时间轴走的是 `seekTo()`，
 * 不经过这里，所以来回拖不会一次性喷出一大把曳光。
 *
 * @returns {number} 生成了几条
 */
function spawnTracersBetween(fromTick, toTick) {
  if (!currentRound || !(toTick > fromTick)) return 0;
  if (!$('toggle-tracers') || !$('toggle-tracers').checked) return 0;

  const states = getAllPlayerStates(currentSampleIdx);
  let n = 0;

  if (roundFireEvents) {
    // 一发一条：事件里有精确 tick，也有是谁开的
    for (const e of roundFireEvents) {
      if (e.t > fromTick && e.t <= toTick) {
        if (spawnTracer(states, e.p)) n++;
      }
    }
    return n;
  }

  // 回退：`shots` 是本采样窗口内的开枪数（每 tick 采样时是 0/1，粗采样时会 >1）
  for (let i = 0; i < states.length; i++) {
    const st = states[i];
    if (!st || !st.alive) continue;
    const k = Math.min(st.shots | 0, 3);
    for (let s = 0; s < k; s++) if (spawnTracer(states, i)) n++;
  }
  return n;
}

// ═══════════════════════════════════════════════════════════════════════
// 时间线
// ═══════════════════════════════════════════════════════════════════════

function drawTimeline() {
  const canvas = $('timeline-canvas');
  const wrap = canvas.parentElement;
  const DPR = Math.min(window.devicePixelRatio || 1, 2);
  const w = wrap.clientWidth;
  const h = 40;
  canvas.width = w * DPR;
  canvas.height = h * DPR;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = 'rgba(255,255,255,0.07)';
  ctx.beginPath();
  ctx.roundRect(0, h / 2 - 5, w, 10, 5);
  ctx.fill();

  if (!currentRound) return;
  const dur = getRoundDuration();
  if (dur <= 0) return;
  const x = (t) => (t / dur) * w;

  const plantT = currentRound.bomb_planted_time;
  if (plantT) {
    ctx.fillStyle = 'rgba(255, 92, 122, 0.12)';
    ctx.fillRect(x(plantT), h / 2 - 5, w - x(plantT), 10);
    ctx.strokeStyle = 'rgba(255, 92, 122, 0.6)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x(plantT), 0); ctx.lineTo(x(plantT), h); ctx.stroke();
    ctx.setLineDash([]);
  }

  // 击杀
  for (const k of (currentRound.events.kills || [])) {
    // post = 回合结束后、下一回合开始前的有效交火：只进 KDA，不在本回合时间轴上
    if (k.post) continue;
    const kt = secForTick(k.t);
    ctx.fillStyle = '#ff5c7a';
    ctx.beginPath();
    ctx.moveTo(x(kt), h / 2 - 7);
    ctx.lineTo(x(kt) - 4, h / 2 + 5);
    ctx.lineTo(x(kt) + 4, h / 2 + 5);
    ctx.closePath(); ctx.fill();
  }
  // 炸弹
  for (const b of (currentRound.events.bomb || [])) {
    ctx.fillStyle = '#ff3ea5';
    ctx.beginPath(); ctx.arc(x(b.s), h / 2, 3, 0, Math.PI * 2); ctx.fill();
  }
  // 烟雾 / 火焰持续段（真实提取的区间）
  const band = (a, b, color) => {
    ctx.fillStyle = color;
    ctx.fillRect(x(Math.max(0, a)), h / 2 + 6, Math.max(1, x(b) - x(a)), 3);
  };
  for (const s of (currentRound.events.smokes || [])) band(s.ts, s.te ?? dur, 'rgba(200,210,225,0.55)');
  for (const f of (currentRound.events.infernos || [])) band(f.ts, f.te ?? dur, 'rgba(255,140,60,0.7)');

  const px = x(currentTime);
  ctx.fillStyle = '#00e5ff';
  ctx.shadowColor = 'rgba(0, 229, 255, 0.8)';
  ctx.shadowBlur = 8;
  ctx.beginPath();
  ctx.moveTo(px, 2); ctx.lineTo(px - 6, 12); ctx.lineTo(px + 6, 12);
  ctx.closePath(); ctx.fill();
  ctx.shadowBlur = 0;
  ctx.fillRect(px - 1, 8, 2, h - 8);

  $('timeline-progress').style.width = (currentTime / dur * 100) + '%';
}

/** tick → 回合内秒（用当前回合的 tick 表，逐 tick 时就是精确值）。 */
function secForTick(tick) {
  const ticks = currentRound.ticks;
  const secs = currentRound.round_seconds;
  let lo = 0, hi = ticks.length - 1, ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (ticks[mid] <= tick) { ans = mid; lo = mid + 1; } else { hi = mid - 1; }
  }
  return secs[ans] || 0;
}

// ═══════════════════════════════════════════════════════════════════════
// 回放控制
// ═══════════════════════════════════════════════════════════════════════

function togglePlay() {
  if (!currentRound) return;
  setPlaying(!isPlaying);
  updatePlayButton();
}

function updatePlayButton() {
  $('play-icon').style.display = isPlaying ? 'none' : '';
  $('pause-icon').style.display = isPlaying ? '' : 'none';
}

function updateTimeDisplay() {
  if (!currentRound) { $('time-display').textContent = '00:00 / 00:00'; return; }
  const dur = getRoundDuration();
  let html = `${formatTime(currentTime)} / ${formatTime(dur)}`;
  const plantT = currentRound.bomb_planted_time;
  if (plantT != null && currentTime >= plantT) {
    const remain = Math.max(0, 40 - (currentTime - plantT));
    html += ` <span style="color:#ff5c7a;font-weight:600">💣 ${formatTime(remain)}</span>`;
  }
  $('time-display').innerHTML = html;
}

// ═══════════════════════════════════════════════════════════════════════
// 几何可观测性（visibility.js 的接线）
//
// 眼睛图标**只有这一个来源**：逐帧算的纯几何判定。眼睛 → 目标碰撞盒 8 个角落，
// 每个角落要求 ① 在视锥里 ② 没被地图三角形挡 ③ 没被烟雾体素挡，
// 8 个里**任意一个通**就算看得见。
//
// 以前这里还挂过 `.csz` 的 `spotted` 列（引擎的 m_bSpottedByMask），已经**撤掉**：
// 那一列被限速在 33 tick = 0.516 s 的网格上（见 README §4.8），和逐帧的几何放在
// 同一个图标上只会让人分不清看到的是哪一个。原始 `spotted` 数据仍然照常提取、
// 传输、显示在右侧「数据检查」面板里（`__v5.visibleEnemiesOf` 也还在），
// 只是**不再画成眼睛**。
//
// 开销：BVH 实测 0.0020 ms/条，加上视锥早退和"第一个通的角落就收工"，
// 10 人 90 对实测 0.1~0.6 ms/帧（见 tests/test_visibility.mjs 的性能用例）。
// ═══════════════════════════════════════════════════════════════════════

let showSpottedIcons = true;    // 眼睛图标（`toggle-spotted`，几何驱动）
let showFrustum = false;        // 选中玩家的视锥（`toggle-frustum`）
let geoVisCorners = false;      // 选中观察者的 8 角落调试射线（`toggle-vis-corners`）
let visEvaluator = null;
let visEvaluatorBVH = null;
let visCastMapRay = null;
let visResult = null;           // 最近一次 evaluate() 的结果
let visOccluders = [];
let visWarnedNoMap = false;
let visStats = { pairs: 0, rays: 0, fovRejects: 0, mapHits: 0, smokeHits: 0, playerHits: 0, ms: 0 };
const _eyeTmp = new Float64Array(3);

/**
 * 懒建求值器。BVH 是懒建的（第一次用才建，要一两秒），换地图还会换对象，
 * 所以这里按**对象身份**判断要不要重建 —— 只判 null 会在换图后继续拿旧 BVH。
 */
function ensureVisEvaluator() {
  const bvh = getMapBVH();
  if (visEvaluator && visEvaluatorBVH === bvh) return visEvaluator;
  visCastMapRay = makeMapCaster(bvh, SCALE);
  visEvaluator = createVisibilityEvaluator({ castMapRay: visCastMapRay });
  visEvaluatorBVH = bvh;
  if (!bvh && !visWarnedNoMap) {
    visWarnedNoMap = true;
    console.warn('[visibility] 地图 BVH 还没建好，几何可见性暂时只按视锥 + 烟雾判定'
      + '（不算墙体遮挡），建好后会自动重算');
  }
  if (bvh) visWarnedNoMap = false;
  return visEvaluator;
}

/** 算一次整张矩阵，结果存进 `visResult` / `visStats`。 */
function computeGeoVisibility(playerStates, tick, occluders) {
  const ev = ensureVisEvaluator();
  visOccluders = occluders || smokeOccludersAt(currentRound ? currentRound.smoke : null, tick);
  ev.setOccluders(visOccluders);
  visResult = ev.evaluate(playerStates);
  visStats = { ...visResult.stats, occluders: visOccluders.length, mapReady: ev.mapReady };
  return visResult;
}

// ═══════════════════════════════════════════════════════════════════════
// 选手 X 光（player-xray.js 的接线）
//
// 和上面的几何可观测性同源但**方向不同**：那边算的是「选手 B 看不看得见选手 A」
// （有视锥、逐角落），这边算的是「**这台摄像机**看不看得见某个选手」（无视锥，
// 屏幕上看得见就是看得见）。结果只用来决定小人画成不透明的还是半透明幽灵，
// 于是"真的看到"和"透过墙看到"一眼能分开。
//
// 判定是纯几何、每帧算：10 个活人 × 3 个采样点（实测 0.2 ms 以内；BVH 没建好时
// 墙不算遮挡，谁都不会被画成幽灵 —— 地图还没加载也就没有墙）。
// ═══════════════════════════════════════════════════════════════════════

let showPlayerXray = true;                  // `选手 X 光`，默认开
/** 每个玩家的判定结果：1 = 被挡住，只能透视看到。判定器复用的就是这一个数组。 */
const playerXrayFlags = new Uint8Array(10);
let playerXrayTester = null;
let playerXrayTesterBVH = null;
let playerXrayStats = null;

/**
 * 摄像机位置换算到 **game 空间**（Hammer 单位）—— player-xray.js 和
 * playerStates 用同一套坐标。这是 scene.js 那条 `(gx,gy,gz) → (gy,gz,gx)·SCALE`
 * 的逆：`gx = three.z / SCALE`、`gy = three.x / SCALE`、`gz = three.y / SCALE`。
 * 复用一个对象：这个函数每帧都跑。
 */
const _camGame = { x: 0, y: 0, z: 0 };
function cameraGamePos() {
  _camGame.x = camera.position.z / SCALE;
  _camGame.y = camera.position.x / SCALE;
  _camGame.z = camera.position.y / SCALE;
  return _camGame;
}

/**
 * 懒建判定器。和 `ensureVisEvaluator()` 同一个理由、按**对象身份**判要不要重建：
 * 换地图会换 BVH 对象，只判 null 的话换图后会继续拿旧 BVH 判。
 */
function ensurePlayerXrayTester() {
  const bvh = getMapBVH();
  if (playerXrayTester && playerXrayTesterBVH === bvh) return playerXrayTester;
  playerXrayTester = createPlayerXRayTester({
    castMapRay: makeMapCaster(bvh, SCALE),
    flags: playerXrayFlags,
  });
  playerXrayTesterBVH = bvh;
  return playerXrayTester;
}

/** 某个观察者能观测到的**全部**其他人（含队友；`.csz` 的 spotted 只标敌方）。 */
function geoVisibleOf(viewerIdx, result) {
  const out = [];
  if (!result || viewerIdx < 0 || viewerIdx >= result.n) return out;
  for (let a = 0; a < result.n; a++) {
    if (a !== viewerIdx && result.visible[viewerIdx * result.n + a]) out.push(a);
  }
  return out;
}

/**
 * 几何判定要地图 BVH 才准（没有它就只能按视锥 + 烟雾判，墙不算遮挡）。
 * BVH 是懒建的（823k 三角形一两秒），建的时候把开关标成 busy 免得以为卡死。
 */
async function ensureVisBVH(label) {
  if (getMapBVH()) return true;
  if (label) label.classList.add('busy');
  try {
    const bvh = await ensureMapBVH();
    if (!bvh) {
      console.warn('[visibility] 地图还没加载好，几何可见性暂时只按视锥 + 烟雾判定');
      showToast(t('replay.toast.visNoMap'), true);
    }
    return !!bvh;
  } finally {
    if (label) label.classList.remove('busy');
  }
}

/** 角落射线的颜色，按 visibility.js 的 BLOCK_* 位分。 */
function visCornerColor(reason) {
  if (reason === 0) return VIS_CORNER_COLORS.clear;
  if (reason & BLOCK_FOV) return VIS_CORNER_COLORS.fov;
  if (reason & BLOCK_MAP) return VIS_CORNER_COLORS.map;
  if (reason & BLOCK_SMOKE) return VIS_CORNER_COLORS.smoke;
  if (reason & BLOCK_PLAYER) return VIS_CORNER_COLORS.player;
  return VIS_CORNER_COLORS.fov;
}

/**
 * 选中观察者的 9×8 = 72 条角落射线（game 空间）。走 `pairVisibility` 的
 * 逐角落明细版 —— 会分配对象，所以只在调试开关打开时才调用。
 */
function buildVisCornerSegments(viewerIdx, playerStates, tick) {
  const segs = [];
  const v = playerStates[viewerIdx];
  if (!v || !v.alive) return segs;
  eyePos(v, _eyeTmp);
  const occluders = smokeOccludersAt(currentRound ? currentRound.smoke : null, tick);
  for (let a = 0; a < playerStates.length; a++) {
    if (a === viewerIdx) continue;
    const target = playerStates[a];
    if (!target || !target.alive) continue;
    const d = pairVisibility(v, target, {
      castMapRay: visCastMapRay, occluders, viewerIdx, targetIdx: a,
    });
    for (const c of d.corners) {
      segs.push({
        o: [_eyeTmp[0], _eyeTmp[1], _eyeTmp[2]],
        t: [c.x, c.y, c.z],
        color: visCornerColor(c.reason),
      });
    }
  }
  return segs;
}

/**
 * 第 `i` 个采样点上所有人的**原始**位置（游戏坐标，不插值）。
 *
 * 轨迹重算用这个，不用 `getAllPlayerStates()`：后者按 `currentTime` 在相邻采样点
 * 之间插值，同一个采样点在不同播放相位读到的坐标能差几厘米 —— 拿它重算，拖走再
 * 拖回来轨迹末端就对不上（看起来像"轨迹被抹了一下"）。取原始采样点之后，
 * `trail(k)` 才是采样点的纯函数，同一点永远是同一张轨迹。
 *
 * 10 个对象都是新建的，但只在**跳转**那一趟里被调 150 次（重算一整条轨迹），
 * 正常播放走的是"追加一个点"，一帧一次。
 */
function rawPositionsAt(i) {
  if (!currentRound) return null;
  const players = currentRound.players;
  const n = currentRound.ticks.length;
  const j = Math.min(Math.max(0, i | 0), Math.max(0, n - 1));
  const out = [];
  for (let k = 0; k < players.length; k++) {
    const p = players[k];
    out.push(p ? { x: p.x[j], y: p.y[j], z: p.z[j] } : null);
  }
  return out;
}

function updateAllVisuals() {
  if (!currentRound) return;
  const idx = currentSampleIdx;
  const tick = currentTick();
  const playerStates = getAllPlayerStates(idx);
  const teams = currentRound.teams;
  const showNames = $('toggle-names').checked;
  const showTrails = $('toggle-trails').checked;
  const showSmokes = $('toggle-smokes').checked;
  const showFire = $('toggle-fire').checked;
  const solid = $('toggle-solid').checked;
  const showWeaponModels = $('toggle-weapon-models').checked;

  // 几何可观测性：眼睛图标、角落射线、视锥都吃这一份结果。眼睛图标默认开着，
  // 所以这里是**每帧**算；三个开关全关掉时一次都不算，开销为 0。
  const needMatrix = showSpottedIcons || geoVisCorners;
  // 烟雾遮挡体是「眼睛图标」和「选手 X 光」共用的（两边都要它来判"隔着烟看不见"），
  // 而 smokeOccludersAt() 每帧要解一次体素缓存 —— 所以只解一次。
  const occluders = (needMatrix || showPlayerXray)
    ? smokeOccludersAt(currentRound ? currentRound.smoke : null, tick)
    : [];
  if (needMatrix) computeGeoVisibility(playerStates, tick, occluders);

  // 选手 X 光：从**这台摄像机**量每个选手是直接看得见还是被挡住。默认开着，
  // 所以也是每帧算。⚠️ 必须排在 `updatePlayers()` 之前：幽灵材质是那一趟按
  // 这个结果贴的。
  if (showPlayerXray) {
    const tester = ensurePlayerXrayTester();
    tester.setOccluders(occluders);
    playerXrayStats = tester.classify(cameraGamePos(), playerStates).stats;
    setPlayerXRayFlags(playerXrayFlags);
  } else {
    setPlayerXRayFlags(null);
  }

  if (geoVisCorners && expandedPlayerIdx >= 0) {
    updateVisCornerRays(buildVisCornerSegments(expandedPlayerIdx, playerStates, tick));
  } else {
    updateVisCornerRays(null);
  }
  // 视锥只画选中的那一个（10 个叠一起没法看）。不需要矩阵，只要有朝向。
  updateViewFrustum(expandedPlayerIdx >= 0 ? playerStates[expandedPlayerIdx] : null);

  // 「可见敌人」眼睛：只在左侧卡片选中了人（expandedPlayerIdx >= 0）时才有目标。
  //
  // 数据源**只有几何**一个（`visibility.js` 逐帧算的矩阵，含队友 —— 全有序对，
  // 只排除自己）。引擎的 `spotted` 列不再画成图标，见本文件上面那段注释。
  //
  // ⚠️ 必须在 `updatePlayers()` **之前**灌进去：图标的位置和显隐是
  // updatePlayers 落盘的，顺序反了的话一次 updateAllVisuals() 里画出来的还是
  // 上一帧的目标（点卡片要等下一帧才出眼睛，拖时间轴会差一帧）。
  if (!showSpottedIcons || expandedPlayerIdx < 0) setSpotTargets(null);
  else setSpotTargets(geoVisibleOf(expandedPlayerIdx, visResult));

  updatePlayers(playerStates, idx, teams, showNames, showTrails);
  // 真实武器 3D 模型挂在玩家手上（静态 bind pose，无骨骼动画）
  updateWeaponModels(playerStates, showWeaponModels);

  const bombPos = getBombPosition(idx);
  updateBomb(bombPos, isBombPlanted(idx), currentTime);
  updateGrenadeTrajectories(currentTime);

  // 烟 / 火：都在各自的 changes 上按 tick 取最近快照，没有就返回 null
  updateSmokeVolumes(showSmokes ? currentRound.smoke : [], tick, { solid });
  updateFireCells(showFire ? currentRound.fire : [], tick);

  // 第一人称：藏掉自己的模型（否则镜头就卡在模型头里），并把 HUD 刷成
  // 这个人这一帧的真实状态。死亡时自动退出 —— 死人的眼睛看东西没有意义，
  // 而且卡在原地会让人以为相机坏了。
  if (isFirstPerson()) {
    const fpState = playerStates[firstPersonIdx];
    if (fpState && !fpState.alive) {
      const name = playerName(firstPersonIdx) || `P${firstPersonIdx + 1}`;
      exitFirstPerson({ restore: true, toast: false, refresh: false, revealModel: false });
      showToast(t('replay.toast.playerDead', { name }));
    } else {
      // updatePlayers() 刚把 group.visible 置回 true，所以必须在这之后藏。
      setPlayerModelVisible(firstPersonIdx, false);
      updateFirstPersonHud(fpState || null);
    }
  }

  updateAimRays(playerStates);
  updatePlayerPanelFrame();
  // AI 预测：插值 + 3D 覆盖层 + 右栏 AI 面板和选手指标。没有数据时它只是把开关对应的东西藏掉。
  updateAiFrame(playerStates);
  // 图权 s(v)：只按当前采样点重建同色合并后的外壳网格；状态没换时是 O(1)。
  updateMapControlFrame();
}

// ═══════════════════════════════════════════════════════════════════════
// AI 预测（spatial 五项指标 + aim 对枪）
//
// 数据流：服务端 `/api/ai/round/<idx>?progress=1` 是一条 **NDJSON 流** —— 一行
// 一个事件：`{type:'progress', pct, stage, elapsed}` / `{type:'result', payload}`
// / `{type:'error', error, kind}`。冷分析一次二十秒，所以进度条是必须的：用户
// 得知道"现在是构建特征还是跑模型、还要等多久"。
//
// 拿到整回合的预测之后，这边只做四件事：
//
//   1. 按 `currentSampleIdx` 在相邻两个预测点之间**线性插值**，60 fps 的画面
//      就不会一跳一跳；"是谁"这种量（对枪的两个人）没法插值，取最近的点。
//   2. 右栏 AI 区块 = 回合赢面（+ 进度条）+ 每个选手的五项概率。
//   3. 3D 覆盖层（ai-overlay.js）= 只有对枪弧线（只在死前 3 秒里出现）。
//   4. 表格上的交互：悬停表头看释义（`#ai-tip`）、点名字跳人（复用卡片那套
//      选中 + 跟随）、点数字看整回合曲线（ai-chart.js，点曲线上任意一点 =
//      seekTo + 锁定该选手）。
//
// 回合缓存：`aiRound` 只对 `aiRoundFor` 那个回合有效。切回合先清空，再按开关
// 状态重新拉一次 —— 服务端那边同一回合第二次是读 JSON 缓存（毫秒级）。曲线和
// 释义卡都挂在同一份数据上，所以换回合时一起收掉（见 `resetAiRound`）。
// ═══════════════════════════════════════════════════════════════════════

/** `/api/ai/status` 的结果（模型路径 / 设备 / 不可用原因）。 */
let aiStatus = null;
/** 当前回合的预测载荷；`null` = 还没拉到。 */
let aiRound = null;
/** `aiRound` 属于哪个回合（-1 = 无效）。 */
let aiRoundFor = -1;
/** 请求序号：切回合/连点时只认最后一次。 */
let aiLoadSeq = 0;
/** 在飞的流式请求（换回合就 abort，别让服务端白算一个不要的回合）。 */
let aiAbort = null;
/** 正在请求哪个回合（-1 = 没有）。同回合的重复调用直接吞掉，见 `ensureAiRound`。 */
let aiLoadingFor = -1;
/** 上一次写进面板的赢面，没变就不动 DOM。 */
let aiWinKey = '';
/** 上一次写进面板的"用的哪份权重"（run 名 + 文件名）。 */
let aiModelKey = '';
/** 上一次写进去的进度文本。 */
let aiProgressKey = '';
/** 进度：目标值来自服务端，显示值向它靠（80 ms 一推，直接跳会一顿一顿的）。 */
let aiProgressTarget = 0;
let aiProgressShown = 0;
/** 上次算平滑的时间戳（按 dt 收敛，见 `updateAiProgress`）。 */
let aiProgressAt = 0;
let aiStage = '';
let aiElapsed = 0;
/** 正在算（进度条 / 面板跟着它显示）。 */
let aiAnalyzing = false;
/** 用户刚打开 AI 开关、等表格出现后还要再对齐一次右栏视野。 */
let aiRevealPending = false;
/** 表格的行属于哪个回合（换了回合要重建行，因为队名 / 名字可能变）。 */
let aiTableFor = -1;
/** 每行上一次写进去的内容，没变就不动 DOM。 */
const aiRowKeys = [];
/** 指针正停在哪个表头上（'' = 没有）。用来避免重复填 DOM。 */
let aiTipMetric = '';
/** 曲线卡：第一次点数字时才建（它有 canvas，页面一打开就建没必要）。 */
let aiChart = null;

/**
 * 表头释义：悬停 `.ai-col` 时由 `#ai-tip` 显示。
 *
 * 为什么不用 `title` 属性：原生的要等半秒才出现，字体和配色也不受控；这套
 * 文案只在这里维护一份：列头文字、曲线卡标题、悬停说明用的是同一组名字
 * （列头本身写在 index.html 里，改的时候两边一起改）。
 */
const AI_METRIC_HELP = {
  win_ct: {
    title: t('replay.ai.help.win_ct.title'),
    src: t('replay.ai.help.win_ct.src'),
    color: '#8cc2f7',
    body: t('replay.ai.help.win_ct.body'),
    hint: t('replay.ai.help.win_ct.hint'),
  },
  win_t: {
    title: t('replay.ai.help.win_t.title'),
    src: t('replay.ai.help.win_t.src'),
    color: '#f3b969',
    body: t('replay.ai.help.win_t.body'),
    hint: t('replay.ai.help.win_t.hint'),
  },
  name: {
    title: t('replay.ai.metric.name'),
    src: t('replay.ai.help.name.src'),
    color: '#8fa3c4',
    body: t('replay.ai.help.name.body'),
    hint: t('replay.ai.help.name.hint'),
  },
  alive: {
    title: t('replay.ai.metric.alive'),
    src: t('replay.ai.help.alive.src'),
    color: '#7dd3fc',
    body: t('replay.ai.help.alive.body'),
    hint: t('replay.ai.help.metric.hint'),
  },
  can_kill: {
    title: t('replay.ai.metric.can_kill'),
    src: t('replay.ai.help.can_kill.src'),
    color: '#b69bff',
    body: t('replay.ai.help.can_kill.body'),
    hint: t('replay.ai.help.metric.hint'),
  },
  next_kill: {
    title: t('replay.ai.metric.next_kill'),
    src: t('replay.ai.help.next_kill.src'),
    color: '#34d399',
    body: t('replay.ai.help.next_kill.body'),
    hint: t('replay.ai.help.metric.hint'),
  },
  next_death: {
    title: t('replay.ai.metric.next_death'),
    src: t('replay.ai.help.next_death.src'),
    color: '#f87171',
    body: t('replay.ai.help.next_death.body'),
    hint: t('replay.ai.help.metric.hint'),
  },
  duel: {
    title: t('replay.ai.metric.duel'),
    src: t('replay.ai.help.duel.src'),
    color: '#d8c8ff',
    body: t('replay.ai.help.duel.body'),
    hint: t('replay.ai.help.duel.hint'),
  },
};

function aiWanted() {
  return $('toggle-ai-spatial').checked || $('toggle-ai-duel').checked;
}

function setAiState(text, isError = false) {
  const el = $('ai-state');
  el.textContent = text || '';
  el.classList.toggle('error', !!isError);
}

function showAiPanel(on, progressOnly = false) {
  const panel = $('ai-panel');
  panel.classList.toggle('hidden', !on);
  // 只开了「AI 对枪」时，面板只用来放进度条：赢面那行没有意义。
  panel.classList.toggle('progress-only', !!progressOnly);
}

/** 把 AI 面板对齐到右栏视野顶部；不够高时浏览器会把 scrollTop 夹到最大值。 */
function revealAiPanel() {
  const panel = $('ai-panel');
  const host = $('right-panel');
  if (!panel || !host || panel.classList.contains('hidden')) return;
  const delta = panel.getBoundingClientRect().top - host.getBoundingClientRect().top - 10;
  host.scrollTop = Math.max(0, host.scrollTop + delta);
}

/** 启动时问一次模型在不在（不会加载权重，毫秒级）。不可用就把两个开关禁掉。 */
async function loadAiStatus() {
  try {
    const res = await fetch('/api/ai/status');
    aiStatus = await res.json();
  } catch (err) {
    aiStatus = { ok: false, reason: t('replay.ai.statusFail', { msg: err.message }) };
  }
  const ok = !!(aiStatus && aiStatus.ok);
  for (const id of ['toggle-ai-spatial', 'toggle-ai-duel']) {
    const input = $(id);
    input.disabled = !ok;
    const label = input.closest('label');
    if (!label) continue;
    if (label.dataset.originalTitle === undefined) {
      label.dataset.originalTitle = label.title;
    }
    label.title = ok
      ? label.dataset.originalTitle
      : t('replay.ai.unavailableTitle', {
        reason: aiStatus?.reason || t('replay.ai.unknownReason'),
      });
  }
  if (!ok) {
    showAiPanel(false);
    console.warn('[ai] 不可用:', aiStatus && aiStatus.reason);
  }
  return ok;
}

/** 这个 demo 做不了 AI（地图不在 8 张里 / 不是逐 tick 抽样 / 模型没了）：
 *  把两个开关关掉并禁用，免得每次换回合都去撞同一条错误。 */
function disableAi(reason) {
  for (const id of ['toggle-ai-spatial', 'toggle-ai-duel']) {
    const input = $(id);
    input.checked = false;
    input.disabled = true;
    const label = input.closest('label');
    if (label) label.title = t('replay.ai.unavailableTitle', { reason });
  }
  showAiPanel(false);
  resetAiRound();
}

/**
 * 拉一个回合的预测，边走边报进度。
 *
 * 服务端 `?progress=1` 回的是 **NDJSON**（一行一个事件）。用 `fetch` + 流式读取
 * 而不是 `EventSource`：这里是 GET、只要一条一次性的流，而 `EventSource` 自带
 * 重连语义 —— 一次二十秒的 GPU 计算重连没有意义。
 *
 * 拿不到流（服务端是旧版本 / 浏览器不给 `res.body`）就退回一次性 JSON：同一个
 * 路由不带 `progress` 参数就是纯 JSON，行为完全一样。
 *
 * @returns {Promise<object>} 服务端的预测 payload
 */
async function fetchAiRound(idx, onEvent, refresh = false) {
  const qs = new URLSearchParams({ progress: '1' });
  if (refresh) qs.set('refresh', '1');
  return streamJson(`/api/ai/round/${idx}?${qs}`, onEvent, {
    signal: aiAbort?.signal,
    brokenText: t('replay.error.streamBroken'),
  });
}

/**
 * 拉当前回合的预测。已经在手上就不动（`force` = 强制重算，服务端会跳过缓存）。
 */
async function ensureAiRound(force = false) {
  if (!aiWanted()) return;
  if (!force && aiRound && aiRoundFor === activeRoundIdx) return;
  const idx = activeRoundIdx;
  // 两个开关各触发一次 change，第 2 次不能再发一条请求：那会把第 1 条 abort 掉，
  // 而服务端的计算停不下来（worker 继续跑、继续占着那把锁），于是新请求排在
  // 自己废弃的那个后面，进度条从 0 重来一遍、白白多等一个回合。
  if (!force && aiLoadingFor === idx) return;
  const seq = ++aiLoadSeq;
  aiAbort?.abort();
  const ac = new AbortController();
  aiAbort = ac;
  aiLoadingFor = idx;

  aiAnalyzing = true;
  aiProgressTarget = 0;
  aiProgressShown = 0;
  aiProgressAt = performance.now();
  aiElapsed = 0;
  aiStage = force ? t('replay.ai.stage.reanalyzing') : t('replay.ai.stage.preparing');
  aiProgressKey = '';
  aiWinKey = '';
  showAiPanel(true, !$('toggle-ai-spatial').checked);
  setAiState(t('replay.ai.state.analyzing'));
  showToast(force ? t('replay.ai.toast.reanalyzing') : t('replay.ai.toast.analyzing'));

  try {
    const json = await fetchAiRound(idx, (ev) => {
      if (seq !== aiLoadSeq) return;          // 用户已经切到别的回合
      if (typeof ev.pct === 'number') {
        aiProgressTarget = Math.max(aiProgressTarget, Math.min(1, ev.pct));
      }
      if (typeof ev.stage === 'string' && ev.stage) aiStage = ev.stage;
      if (typeof ev.elapsed === 'number') aiElapsed = ev.elapsed;
    }, force);
    if (seq !== aiLoadSeq) return;
    aiAnalyzing = false;
    aiLoadingFor = -1;
    aiProgressTarget = 1;
    aiProgressShown = 1;
    aiRound = json;
    aiRoundFor = idx;
    aiWinKey = '';
    aiTableFor = -1;
    const ms = Math.round(json.ms || 0);
    setAiState(json.cached ? t('replay.ai.state.cached')
      : t('replay.ai.state.fresh', { s: (ms / 1000).toFixed(1) }));
    showToast(t('replay.ai.toast.ready', {
      n: idx + 1,
      detail: json.cached ? t('replay.ai.cacheHit') : (ms / 1000).toFixed(1) + ' s',
    }));
    updateAllVisuals();
    // 打开开关时先把面板滚进来；预测算完后表格才长出来，这时再对齐一次。
    if (aiRevealPending) {
      aiRevealPending = false;
      revealAiPanel();
    }
  } catch (err) {
    if (seq !== aiLoadSeq || ac.signal.aborted) return;
    aiAnalyzing = false;
    aiRevealPending = false;
    aiLoadingFor = -1;
    aiRound = null;
    aiRoundFor = -1;
    setAiState(t('replay.ai.state.unavailable'), true);
    showToast(t('replay.ai.toast.fail', { msg: err.message }), true);
    if (err.kind === 'features' || err.kind === 'models') disableAi(err.message);
    updateAllVisuals();
  }
}

/** 清掉当前回合的预测（换回合 / 换比赛时）。 */
function resetAiRound() {
  aiLoadSeq++;                 // 在飞的请求全部作废
  aiAbort?.abort();
  aiAbort = null;
  aiAnalyzing = false;
  aiRevealPending = false;
  aiLoadingFor = -1;
  aiRound = null;
  aiRoundFor = -1;
  aiWinKey = '';
  aiProgressKey = '';
  aiTableFor = -1;
  aiRowKeys.length = 0;
  const body = $('ai-table-body');
  if (body) body.innerHTML = '';
  // 曲线是这一回合的数据画的，换回合必须收掉 —— 留着就是上一回合的曲线套在
  // 新回合的时间轴上，比不显示还误导。
  aiChart?.close();
  hideAiTip();
  clearAiOverlay();
}

/** 当前采样点上的插值结果；没有数据返回 null。 */
function aiFrameAt(sampleIdx) {
  if (!aiRound || aiRoundFor !== activeRoundIdx) return null;
  const n = (aiRound.samples || []).length;
  if (!n) return null;
  const stride = aiRound.stride || 16;
  const k = Math.min(n - 1, Math.max(0, sampleIdx / stride));
  const i0 = Math.floor(k);
  const i1 = Math.min(n - 1, i0 + 1);
  const f = k - i0;
  const between = (a, b) => (Number.isFinite(a) ? a : 0) * (1 - f)
    + (Number.isFinite(b) ? b : 0) * f;
  const nearest = f < 0.5 ? i0 : i1;

  const sp = aiRound.spatial;
  const per = (rows, p) => between(rows[i0]?.[p], rows[i1]?.[p]);
  const players = [];
  for (let p = 0; p < 10; p++) {
    players.push({
      alive: per(sp.alive, p),
      canKill: per(sp.can_kill, p),
      nextDeath: per(sp.next_death, p),
      nextKill: per(sp.next_kill, p),
    });
  }

  // 对枪：两个相邻预测点必须是**同一对**人才能插值胜率，否则取最近的那个点
  const da = aiRound.duel.a;
  const db = aiRound.duel.b;
  const samePair = da[i0] != null && da[i0] === da[i1] && db[i0] === db[i1];
  let duel = null;
  if (samePair) {
    duel = {
      a: da[i0],
      b: db[i0],
      p: between(aiRound.duel.p[i0] ?? 0.5, aiRound.duel.p[i1] ?? 0.5),
      t0: aiRound.duel.t0[i0],
      t1: aiRound.duel.t1[i0],
    };
  } else if (da[nearest] != null) {
    duel = {
      a: da[nearest],
      b: db[nearest],
      p: aiRound.duel.p[nearest] ?? 0.5,
      t0: aiRound.duel.t0[nearest],
      t1: aiRound.duel.t1[nearest],
    };
  }
  if (duel) {
    // 名字只给右栏指标表的悬停提示用（3D 里不写字了，见 ai-overlay.js）
    duel.names = [
      playerName(duel.a) || `P${duel.a + 1}`,
      playerName(duel.b) || `P${duel.b + 1}`,
    ];
    // 窗口开场 0.35 秒淡入：弧线不该"啪"地一下出现在两个人之间
    duel.fade = Math.min(1, Math.max(0, (currentTime - (duel.t0 ?? 0)) / 0.35));
  }

  return {
    players,
    alive: players.map((x) => x.alive),
    winCt: between(aiRound.spatial.win_ct[i0], aiRound.spatial.win_ct[i1]),
    duel,
    cached: !!aiRound.cached,
  };
}

/** 面板里那行「用的哪份权重」。run 名看得见，悬停是 `last.pt` 这种具体文件名。 */
function syncAiModelLabel() {
  const runs = aiStatus && aiStatus.runs;
  const label = runs
    ? `aim ${runs.aim.run} · spatial ${runs.spatial.run}`
    : (aiRound && aiRound.models ? aiRound.models.label : '—');
  const title = runs
    ? `${runs.aim.run}/${runs.aim.weights} · ${runs.spatial.run}/${runs.spatial.weights}`
    : '';
  const key = `${label}\u0000${title}`;
  if (key === aiModelKey) return;
  aiModelKey = key;
  $('ai-model').textContent = label;
  $('ai-model').title = title;
}

/** 百分比：整数；极小但不是 0 的值显示 `<1%`，免得"模型认为有可能"被画成 0。 */
function aiPct(v) {
  if (!Number.isFinite(v)) return '—';
  const pct = v * 100;
  if (pct > 0 && pct < 1) return '<1%';
  return `${Math.round(pct)}%`;
}

// ── 表头释义（悬停说明）─────────────────────────────────────────────────

function hideAiTip() {
  if (!aiTipMetric) return;
  aiTipMetric = '';
  $('ai-tip').classList.remove('show');
}

/**
 * 把 `#ai-tip` 摆到列头上方（够不着就翻到下方）。
 *
 * 先 `show` 再量尺寸：`visibility:hidden` 也参与布局，所以量得到真实宽高；
 * 量完才写 left/top，否则会先按旧位置画一帧、再跳过去。
 */
function showAiTip(col) {
  const help = AI_METRIC_HELP[col.dataset.metric];
  if (!help) return;
  const tip = $('ai-tip');
  if (!tip) return;
  aiTipMetric = col.dataset.metric;
  tip.dataset.metric = aiTipMetric;
  $('ai-tip-dot').style.background = help.color;
  $('ai-tip-dot').style.color = help.color;
  $('ai-tip-title').textContent = help.title;
  $('ai-tip-src').textContent = help.src;
  $('ai-tip-body').textContent = help.body;
  $('ai-tip-hint').textContent = help.hint;
  tip.classList.add('show');

  const rect = col.getBoundingClientRect();
  const w = tip.offsetWidth;
  const h = tip.offsetHeight;
  let left = rect.left + rect.width / 2 - w / 2;
  left = Math.max(8, Math.min(window.innerWidth - w - 8, left));
  let top = rect.top - h - 9;
  if (top < 8) top = rect.bottom + 9;
  // 表在右栏滚动区里：列头贴着底边（或这一行暂时在视口外）时，优先放上面，
  // 实在放不下就夹进视口 —— 不能让释义卡被窗口裁掉。
  top = Math.max(8, Math.min(window.innerHeight - h - 8, top));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

// ── 指标曲线（点数字打开）────────────────────────────────────────────────

/**
 * 点指标表里的名字 / 点曲线：和点左边选手卡片一样（选中 + 镜头飞过去跟随）。
 *
 * 和卡片点击的唯一区别：卡片是"再点一次收起"，这里永远是"选中他" —— 点名字
 * 的意图是"跳过去"，不是"取消"。第一人称下和卡片一样拒绝换人（镜头锁着）。
 */
function focusPlayerFromAi(i, { toast = true } = {}) {
  if (i < 0 || i >= 10) return;
  if (isFirstPerson()) {
    showToast(t('replay.toast.fpLocked'), true);
    return;
  }
  togglePlayerDetail(i, true);
  focusCameraOnPlayer(i, { toast });
}

function ensureAiChart() {
  if (!aiChart) {
    aiChart = createAiChart({
      // 点曲线 = 暂停 + 跳到那一刻 + 锁定这个选手（用户是来"看这一刻"的，
      // 播放头继续跑会立刻把刚跳到的画面冲掉）
      onSeek: (seconds, info) => {
        if (isPlaying) { setPlaying(false); updatePlayButton(); }
        seekTo(seconds);
        drawTimeline();
        if (info && info.player >= 0) focusPlayerFromAi(info.player, { toast: false });
        updateAllVisuals();
        aiChart.update(currentTime);
      },
      onClose: hideAiTip,
    });
  }
  return aiChart;
}

/**
 * 从整回合的预测里抽「某个选手 + 某一项指标」的整条曲线（4 Hz）。
 *
 * `values` 里的 `null` 是"这一刻没有意义"：人还没进场 / 已经死了。不能填 0 ——
 * 服务端把死人的列清 0 是"别显示"，画成 0% 就成了"模型认为他不可能活"。
 * 阵亡时刻取"第一个不在活的采样点"，画一条红色虚线；真实死亡在两点之间。
 */
function aiSeriesFor(playerIdx, metric) {
  if (!aiRound || aiRoundFor !== activeRoundIdx) return null;
  const rows = aiRound.spatial && aiRound.spatial[metric];
  const seconds = aiRound.seconds || [];
  if (!rows || !rows.length || !seconds.length) return null;
  const stride = aiRound.stride || 16;
  const pl = currentRound && currentRound.players && currentRound.players[playerIdx];
  const frames = currentRound ? currentRound.ticks.length : 0;
  const values = new Array(rows.length);
  let death = null;
  for (let k = 0; k < rows.length; k++) {
    const frameIdx = frames > 0 ? Math.min(frames - 1, k * stride) : 0;
    const alive = pl && frames > 0 ? !!pl.alive[frameIdx] : true;
    values[k] = alive && rows[k] ? (rows[k][playerIdx] ?? null) : null;
    if (!alive && death == null && k > 0) death = seconds[k];
  }
  const help = AI_METRIC_HELP[metric];
  const name = playerName(playerIdx) || `P${playerIdx + 1}`;
  return {
    player: playerIdx,
    metric,
    name,
    label: help ? help.title : metric,
    // 曲线卡自己拼标题 / tooltip / 无障碍文案：选手曲线和胜率曲线的说法不一样
    heading: `${name} · ${help ? help.title : metric}`,
    aria: t('replay.chart.aria.player', { name, label: help ? help.title : metric }),
    title: t('replay.chart.title.metric', { label: help ? help.title : metric, metric }),
    hint: t('replay.chart.hint.player'),
    seconds: seconds.slice(),
    values,
    death,
    cursor: currentTime,
  };
}

/**
 * 顶部那个「回合胜率」的曲线（和选手曲线共用同一张卡）。
 *
 * 数据是同一个 `win_ct` 列：CT 直接用，T 用 `1 - p`。它不属于任何选手，所以
 * `player = -1` —— 点曲线只跳时间、不抢镜头（用户可能正跟着某个人看，跳一下
 * 胜率曲线不该把他甩掉）。胜率没有"阵亡"概念，`death` 恒为 null。
 */
function aiWinSeries(metric) {
  if (!aiRound || aiRoundFor !== activeRoundIdx) return null;
  const ct = aiRound.spatial && aiRound.spatial.win_ct;
  const seconds = aiRound.seconds || [];
  if (!ct || !ct.length || !seconds.length) return null;
  const side = metric === 'win_t' ? 'T' : 'CT';
  const values = ct.map((v) => {
    if (!Number.isFinite(v)) return null;
    return side === 'T' ? 1 - v : v;
  });
  const help = AI_METRIC_HELP[metric];
  return {
    player: -1,
    metric,
    name: t('replay.ai.winTitle'),
    label: side,
    heading: t('replay.ai.winTitle.side', { side }),
    aria: t('replay.chart.aria.win', { side }),
    title: t('replay.chart.title.win', { side }),
    hint: t('replay.chart.hint.win'),
    emptyText: t('replay.chart.empty.win'),
    seconds: seconds.slice(),
    values,
    death: null,
    cursor: currentTime,
  };
}

/** 点数字（`playerIdx >= 0`）或点胜率（`-1`）都走这里取曲线。 */
function aiSeriesForCell(playerIdx, metric) {
  return playerIdx < 0 ? aiWinSeries(metric) : aiSeriesFor(playerIdx, metric);
}

/** 点同一个数字 = 收起；点另一个 = 换一条曲线。 */
function toggleAiChart(playerIdx, metric) {
  const chart = ensureAiChart();
  const st = chart.state;
  if (st.open && st.player === playerIdx && st.metric === metric) {
    chart.close();
    return;
  }
  const series = aiSeriesForCell(playerIdx, metric);
  if (!series) {
    showToast(t('replay.toast.aiNotReady'), true);
    return;
  }
  hideAiTip();
  chart.open(series);
  chart.update(currentTime);
}

/** 进度条：目标值来自服务端，显示值按**时间**追（服务端 80 ms 一推）。 */
function updateAiProgress(analyzing) {
  const box = $('ai-progress');
  if (!box) return;
  box.classList.toggle('hidden', !analyzing);
  box.classList.toggle('is-running', analyzing);
  if (!analyzing) return;
  // 按 dt 收敛，不按帧数：60 fps 时是平滑的，浏览器被限到 2 fps 时也能在
  // 半秒内追上服务端的真实进度（按帧数收敛在低帧率下会永远落后半张进度条）。
  const now = performance.now();
  const dt = Math.min(0.5, Math.max(0, (now - aiProgressAt) / 1000));
  aiProgressAt = now;
  const gap = aiProgressTarget - aiProgressShown;
  aiProgressShown += gap * (1 - Math.exp(-dt / 0.18));
  if (Math.abs(gap) < 0.002) aiProgressShown = aiProgressTarget;
  const pct = Math.max(0, Math.min(100, Math.round(aiProgressShown * 100)));
  const key = `${pct}|${aiStage}|${aiElapsed.toFixed(1)}`;
  if (key === aiProgressKey) return;
  aiProgressKey = key;
  $('ai-progress-fill').style.width = `${(aiProgressShown * 100).toFixed(1)}%`;
  $('ai-progress-stage').textContent = aiStage || t('replay.ai.state.analyzingEllipsis');
  $('ai-progress-time').textContent = `${pct}% · ${aiElapsed.toFixed(1)} s`;
}

/**
 * 右栏 AI 面板：**只放赢面** + 进度条。
 *
 * 只开了「AI 对枪」时面板照样出现（进度条总得有地方显示），但加上
 * `progress-only` 把赢面那行藏掉 —— 那个开关本来就没要 win_ct。
 */
function updateAiPanel(frame) {
  const spatial = $('toggle-ai-spatial').checked;
  const showWin = spatial && !!frame;
  const show = showWin || aiAnalyzing;
  if (!show) {
    if (!$('ai-panel').classList.contains('hidden')) showAiPanel(false);
    return;
  }
  // 还没拿到这一回合的数据时（第一次分析）赢面那行没有数字可写：只留进度条，
  // 免得出现"CT — / 50% 的条 / T —"这种半成品。
  showAiPanel(true, !showWin);
  syncAiModelLabel();
  updateAiProgress(aiAnalyzing);
  if (!showWin) return;

  const ct = Math.round((frame.winCt ?? 0.5) * 100);
  const key = `w${ct}`;
  if (key === aiWinKey) return;
  aiWinKey = key;
  $('ai-win-ct').textContent = `${ct}%`;
  $('ai-win-t').textContent = `${100 - ct}%`;
  $('ai-bar-ct').style.width = `${ct}%`;
}

/**
 * 右栏的选手指标表：每行一个选手、五格概率。
 *
 * 行只在**换回合 / 换比赛**时重建（队名、选手名、左右分组都可能变），之后每帧
 * 只改数字和细条宽度 —— 而且只有取整后的百分比变了才动 DOM。
 */
function ensureAiTable() {
  if (aiTableFor === aiRoundFor) return;
  aiTableFor = aiRoundFor;
  aiRowKeys.length = 0;
  const body = $('ai-table-body');
  if (!body) return;
  body.innerHTML = '';
  const teams = (currentRound && currentRound.teams) || [];
  const order = [];
  for (const team of ['CT', 'T']) {
    for (let i = 0; i < 10; i++) {
      if ((teams[i] === 'T' ? 'T' : 'CT') === team) order.push(i);
    }
  }
  for (const i of order) {
    const team = teams[i] === 'T' ? 'T' : 'CT';
    const row = document.createElement('div');
    row.className = `ai-row ${team === 'CT' ? 'ct' : 't'}`;
    row.dataset.player = String(i);
    const cells = ['alive', 'can_kill', 'next_kill', 'next_death', 'duel']
      .map((m) => `<div class="ai-cell" data-metric="${m}"><i></i><b>—</b></div>`)
      .join('');
    row.innerHTML = `
      <span class="ai-row-name">
        <i class="ai-row-team"></i>
        <b class="ai-row-slot">${String(i + 1).padStart(2, '0')}</b>
        <span class="ai-row-role"></span>
        <span class="ai-row-nick">${escHtml(playerName(i) || `P${i + 1}`)}</span>
      </span>${cells}`;
    body.appendChild(row);
  }
}

/** 一格：细条宽度 + 数字。`v = null` 表示"这一格没有意义"（比赛已结束 / 人已死）。 */
function setAiCell(cell, v) {
  const b = cell.querySelector('b');
  const fill = cell.querySelector('i');
  const text = v == null ? '—' : aiPct(v);
  if (b.textContent !== text) b.textContent = text;
  const w = v == null ? '0%' : `${(Math.min(1, Math.max(0, v)) * 100).toFixed(0)}%`;
  if (fill.style.width !== w) fill.style.width = w;
  cell.classList.toggle('empty', v == null);
}

/** 每帧刷新表格（只在数字变了的时候动 DOM）。 */
function updateAiTable(frame, playerStates) {
  const on = $('toggle-ai-spatial').checked && !!frame;
  const table = $('ai-table');
  if (!on) {
    if (!$('ai-table').classList.contains('hidden')) table.classList.add('hidden');
    // 表格都不显示了，悬停说明和曲线就都是"孤儿"：一起收掉
    hideAiTip();
    aiChart?.close();
    return;
  }
  table.classList.remove('hidden');
  ensureAiTable();
  const body = $('ai-table-body');
  if (!body) return;
  const duel = frame.duel;
  // 弧线上不再写名字，所以"这两个人是谁"只在这里说：悬停对枪那一格能看到
  // 「对枪：A vs B」+ 自己的胜率。
  const pair = duel && duel.names ? `${duel.names[0]} vs ${duel.names[1]}` : '';
  for (const row of body.children) {
    const p = Number(row.dataset.player);
    const state = playerStates ? playerStates[p] : null;
    const isAlive = !!(state && state.alive);
    const vals = frame.players[p] || {};
    const isVictim = !!duel && duel.a === p;
    const isKiller = !!duel && duel.b === p;
    const duelWin = isVictim ? duel.p : (isKiller ? 1 - duel.p : null);
    // 选中状态跟着左边卡片走：点名字 / 点曲线 / 点卡片之后，同一行要亮起来。
    // 它不进下面的 key —— 选中的变化和概率无关，放在 key 里会让整行每帧重写。
    const selected = p === expandedPlayerIdx;
    if (row.classList.contains('selected') !== selected) {
      row.classList.toggle('selected', selected);
    }
    row.classList.toggle('dead', !isAlive);
    row.classList.toggle('duel', !!(isVictim || isKiller));
    row.querySelector('.ai-row-role').textContent = (isVictim || isKiller) ? '⚔' : '';
    const cells = row.querySelectorAll('.ai-cell');
    if (cells.length === 5) {
      const tip = (isVictim || isKiller) && pair
        ? t('replay.ai.tip.duel', { pair, pct: aiPct(duelWin) })
        : (pair ? t('replay.ai.tip.notInDuel')
          : t('replay.ai.tip.noDuel'));
      if (cells[4].title !== tip) cells[4].title = tip;
    }
    const values = isAlive
      ? [vals.alive, vals.canKill, vals.nextKill, vals.nextDeath, duelWin]
      : [null, null, null, null, null];
    const key = values.map((v) => (v == null ? 'x' : Math.round(v * 100))).join('|')
      + (isVictim ? 'v' : isKiller ? 'k' : '');
    if (aiRowKeys[p] === key) continue;
    aiRowKeys[p] = key;
    for (let c = 0; c < cells.length; c++) setAiCell(cells[c], values[c]);
  }
}

/** 每帧：插值 → 3D 覆盖层 + 右栏 AI 面板与指标表 + 曲线上的播放头。 */
function updateAiFrame(playerStates) {
  const frame = aiFrameAt(currentSampleIdx);
  // 3D 里只有对枪弧线；存活率、下一杀 / 下一死这些都在右栏指标表里。
  updateAiOverlay({
    players: playerStates,
    duel: frame ? frame.duel : null,
    showDuel: $('toggle-ai-duel').checked && !!frame,
  });
  updateAiPanel(frame);
  updateAiTable(frame, playerStates);
  // 曲线开着的时候，播放头跟着走（时间没变时 update() 自己会跳过重画）
  if (aiChart && aiChart.state.open) aiChart.update(currentTime);
}

// ═══════════════════════════════════════════════════════════════════════
// 图权 s(v)
//
// 服务端在导入 / 一键分析时把每回合的 4Hz 位图写进 .obs/rNN.sv.npz。这里不在
// 浏览器里算可见性：打开开关或换回合才拉一条 JSON，按 currentSampleIdx 取最近
// 的 4Hz 检查点。播放时同一档内不会重复改 GPU。
// ═══════════════════════════════════════════════════════════════════════

let mapControlData = null;          // 当前回合的 /api/map-control 响应
let mapControlDataRound = -1;
let mapControlLoadingRound = -1;
let mapControlLoadPromise = null;
let mapControlSeq = 0;
let mapControlError = '';
let mapControlFilter = -1;          // -1 = 全部；否则只看 s(v) 含该玩家
let mapControlPaintKey = '';
let mapControlXrayOwned = false;    // 透视地图是不是本开关自动打开的
const MAP_CONTROL_MODE_KEY = 'csnet.mapControlMode';
let mapControlMode = 'shell';       // 'shell' = 体素外壳，'vertex' = 顶点染色
try {
  if (localStorage.getItem(MAP_CONTROL_MODE_KEY) === 'vertex') mapControlMode = 'vertex';
} catch { /* 隐私模式 / 无 localStorage 时就用默认的 shell */ }
let mapControlVertexLoadingMap = '';
let mapControlVertexError = '';
let mapControlVertexPromise = null;
let mapControlVertexSeq = 0;
let mapControlModePaintKey = '';

function mapControlWanted() {
  return !!$('toggle-map-control')?.checked;
}

function setTextIfChanged(el, text) {
  if (el && el.textContent !== text) el.textContent = text;
}

function mapControlVertexReady() {
  if (!mapControlData) return false;
  const v = mapControlVertexDebug();
  return !!(v.loaded && v.map === mapControlData.map);
}

function mapControlPlayerName(i) {
  return (mapControlData && mapControlData.players?.[i]?.name)
    || playerName(i) || `P${i + 1}`;
}

function paintMapControlPlayers() {
  const host = $('mc-players');
  if (!host) return;
  if (!mapControlData) {
    host.innerHTML = '';
    return;
  }
  const parts = [`
    <button type="button" class="mc-player mc-player-all${mapControlFilter < 0 ? ' active' : ''}"
      data-mc-player="-1" aria-pressed="${mapControlFilter < 0}"
      title="${escHtml(t('replay.mapControl.playerAllTitle'))}">${escHtml(t('replay.mapControl.allPlayers'))}</button>`];
  const n = mapControlData.n_tiles ? mapControlData.teams.length : 0;
  for (let i = 0; i < n; i++) {
    const name = mapControlPlayerName(i);
    const team = String(mapControlData.teams[i] || '').toUpperCase();
    parts.push(`
      <button type="button" class="mc-player ${team === 'CT' ? 'ct' : 't'}${mapControlFilter === i ? ' active' : ''}"
        data-mc-player="${i}" aria-pressed="${mapControlFilter === i}"
        title="${escHtml(t('replay.mapControl.playerTitle', { name }))}">
        <i></i>${escHtml(name)}
      </button>`);
  }
  host.innerHTML = parts.join('');
}

function paintMapControlMode(force = false) {
  const bar = $('mc-modes');
  if (!bar) return;
  const ready = mapControlVertexReady();
  const loading = !!mapControlData
    && mapControlVertexLoadingMap === mapControlData.map && !ready;
  const error = mapControlMode === 'vertex' ? mapControlVertexError : '';
  const key = `${mapControlWanted() ? 1 : 0}|${mapControlMode}|${ready ? 1 : 0}|${loading ? 1 : 0}|${error}`;
  if (!force && key === mapControlModePaintKey) return;
  mapControlModePaintKey = key;
  for (const btn of bar.querySelectorAll('[data-mc-mode]')) {
    const on = btn.dataset.mcMode === mapControlMode;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  const note = $('mc-mode-note');
  if (!note) return;
  let text = '';
  if (mapControlWanted() && mapControlMode === 'vertex') {
    if (error) text = t('replay.mapControl.vertexLoadFail');
    else if (loading) text = t('replay.mapControl.vertexLoading');
  }
  setTextIfChanged(note, text);
  note.title = error || '';
  note.classList.toggle('error', !!error);
}

function paintMapControlPanel() {
  const panel = $('map-control-panel');
  if (!panel) return;
  const on = mapControlWanted();
  panel.classList.toggle('hidden', !on);
  if (!on) return;

  const body = $('mc-body');
  const message = $('mc-message');
  const msgText = $('mc-message-text');
  const retry = $('mc-retry');
  const loading = mapControlLoadingRound === activeRoundIdx && !mapControlData;
  const ready = !!mapControlData && mapControlDataRound === activeRoundIdx;
  if (ready) {
    body?.classList.remove('hidden');
    message?.classList.add('hidden');
    setTextIfChanged($('mc-state'), '');
    paintMapControlMode();
    return;
  }
  body?.classList.add('hidden');
  message?.classList.remove('hidden');
  if (loading) {
    setTextIfChanged(msgText, t('replay.mapControl.loading'));
    retry?.classList.add('hidden');
    setTextIfChanged($('mc-state'), t('replay.mapControl.loadingShort'));
  } else if (mapControlError) {
    setTextIfChanged(msgText, mapControlError);
    retry?.classList.remove('hidden');
    setTextIfChanged($('mc-state'), '');
  } else if (!currentRound) {
    setTextIfChanged(msgText, t('replay.mapControl.noRound'));
    retry?.classList.add('hidden');
  } else {
    setTextIfChanged(msgText, t('replay.mapControl.loading'));
    retry?.classList.add('hidden');
  }
}

function paintMapControlResult(result) {
  if (!result || !mapControlData) return;
  const key = `${mapControlDataRound}|${result.stateIndex}|${result.filter}|${result.counts.join(',')}`;
  if (key === mapControlPaintKey) return;
  mapControlPaintKey = key;
  setTextIfChanged($('mc-count-ct'), String(result.counts[0]));
  setTextIfChanged($('mc-count-t'), String(result.counts[1]));
  setTextIfChanged($('mc-count-both'), String(result.counts[2]));
  setTextIfChanged($('mc-count-empty'),
    mapControlFilter < 0 ? String(mapControlData.n_tiles - result.total) : '—');
  setTextIfChanged($('mc-summary'),
    t('replay.mapControl.summary', { drawn: result.total, total: mapControlData.n_tiles }));
  const sec = Number(mapControlData.sample_seconds?.[result.stateIndex] || 0);
  setTextIfChanged($('mc-state'), t('replay.mapControl.clock', { s: sec.toFixed(2) }));
  setTextIfChanged($('mc-filter-note'), mapControlFilter < 0
    ? t('replay.mapControl.filterAllNote')
    : t('replay.mapControl.filterOneNote', { name: mapControlPlayerName(mapControlFilter) }));
}

function updateMapControlFrame() {
  if (!mapControlWanted()) {
    setMapControlVisible(false);
    setMapControlVertexVisible(false);
    return;
  }
  if (!mapControlData || mapControlDataRound !== activeRoundIdx) {
    setMapControlVisible(false);
    setMapControlVertexVisible(false);
    return;
  }
  const wantVertex = mapControlMode === 'vertex' && mapControlVertexReady();
  // 顶点染色只需要 classes / counts，不重建隐藏着的外壳。这样 4Hz 状态切换
  // 不会跑 1189 个体素的网格生成，只更新 1189 项调色板。
  let result = updateMapControlLayer(currentSampleIdx, mapControlFilter, { geometry: !wantVertex });
  let vertexActive = false;
  if (wantVertex) {
    const vr = updateMapControlVertexLayer(result.classes, result.stateIndex, result.filter);
    vertexActive = !!(vr && vr.boundMeshes > 0);
    if (!vertexActive) {
      // 地图还没加载完 / 刚切过去：先用外壳兜底，下一帧绑上几何再切。
      result = updateMapControlLayer(currentSampleIdx, mapControlFilter);
    }
  }
  paintMapControlResult(result);
  if (vertexActive) {
    setMapControlVisible(false);
    setMapControlVertexVisible(true);
  } else {
    setMapControlVertexVisible(false);
    setMapControlVisible(true);
  }
  paintMapControlMode();
}

function resetMapControlForMatch() {
  mapControlSeq++;
  mapControlVertexSeq++;
  mapControlData = null;
  mapControlDataRound = -1;
  mapControlLoadingRound = -1;
  mapControlLoadPromise = null;
  mapControlError = '';
  mapControlVertexLoadingMap = '';
  mapControlVertexError = '';
  mapControlVertexPromise = null;
  mapControlFilter = -1;
  mapControlPaintKey = '';
  mapControlModePaintKey = '';
  clearMapControlVertexLayer();
  clearMapControlLayer();
  paintMapControlPlayers();
  paintMapControlPanel();
}

function resetMapControlForRound() {
  mapControlSeq++;
  mapControlData = null;
  mapControlDataRound = -1;
  mapControlLoadingRound = -1;
  mapControlLoadPromise = null;
  mapControlError = '';
  mapControlPaintKey = '';
  mapControlModePaintKey = '';
  clearMapControlLayer();
  setMapControlVertexVisible(false);
  paintMapControlPlayers();
  paintMapControlPanel();
}

/** 拉当前回合的图权缓存。同一回合已经加载 / 正在加载时不重复发请求。 */
function ensureMapControl(force = false) {
  if (!mapControlWanted() || !currentRound) return Promise.resolve(null);
  const idx = activeRoundIdx;
  if (!force && mapControlData && mapControlDataRound === idx) return Promise.resolve(mapControlData);
  if (!force && mapControlLoadingRound === idx && mapControlLoadPromise) return mapControlLoadPromise;

  const seq = ++mapControlSeq;
  mapControlLoadingRound = idx;
  mapControlError = '';
  mapControlPaintKey = '';
  paintMapControlPanel();
  mapControlLoadPromise = (async () => {
    let body = null;
    let ok = false;
    try {
      const res = await fetch(`/api/map-control/round/${idx}`, { cache: 'no-store' });
      try { body = await res.json(); } catch { body = null; }
      ok = res.ok && !!body && body.ok !== false;
      if (!ok) {
        const missing = body && body.code === 'map_control_missing';
        const text = missing
          ? t('replay.mapControl.missing')
          : ((body && (body.error || body.message)) || `HTTP ${res.status}`);
        throw new Error(text);
      }
    } catch (err) {
      if (seq !== mapControlSeq || activeRoundIdx !== idx) return null;
      mapControlLoadingRound = -1;
      mapControlLoadPromise = null;
      mapControlError = err.message || t('replay.mapControl.loadFail');
      paintMapControlPanel();
      return null;
    }
    if (seq !== mapControlSeq || activeRoundIdx !== idx) return null;
    try {
      setMapControlData(body);
    } catch (err) {
      mapControlLoadingRound = -1;
      mapControlLoadPromise = null;
      mapControlError = err.message || t('replay.mapControl.loadFail');
      paintMapControlPanel();
      return null;
    }
    mapControlData = body;
    mapControlDataRound = idx;
    mapControlLoadingRound = -1;
    mapControlLoadPromise = null;
    mapControlError = '';
    if (mapControlFilter >= (body.teams || []).length) mapControlFilter = -1;
    paintMapControlPlayers();
    paintMapControlPanel();
    // 顶点归属按地图预处理；打开图权就开始读（如果用户待会儿选「顶点染色」，
    // 这里已经读完/正在读，不用在点击那一刻再等）。
    ensureMapControlVertex();
    updateMapControlFrame();
    // 数据到齐后 mc-body 才展开，右栏内容会变高。前面在 loading 小卡片阶段
    // 滚到的位置受当时 maxScroll 限制，展开后要再对齐一次，才能让图例和选手
    // 筛选完整露出来。
    if (mapControlWanted()) revealMapControlPanel();
    return body;
  })();
  return mapControlLoadPromise;
}

/** 拉当前地图的顶点归属缓存。同一张图只读一次 NPZ，后续都复用。 */
function ensureMapControlVertex(force = false) {
  if (!mapControlWanted() || !mapControlData) return Promise.resolve(null);
  const name = String(mapControlData.map || '');
  if (!name) {
    mapControlVertexError = t('replay.mapControl.vertexLoadFail');
    paintMapControlMode();
    return Promise.resolve(null);
  }
  const cur = mapControlVertexDebug();
  if (!force && cur.loaded && cur.map === name) return Promise.resolve(cur);
  if (!force && mapControlVertexLoadingMap === name && mapControlVertexPromise) {
    return mapControlVertexPromise;
  }

  const seq = ++mapControlVertexSeq;
  mapControlVertexLoadingMap = name;
  mapControlVertexError = '';
  mapControlModePaintKey = '';
  paintMapControlMode();
  mapControlVertexPromise = (async () => {
    try {
      const res = await fetch(`/api/map/${encodeURIComponent(name)}/vertex-tile`, { cache: 'no-store' });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body && (body.error || body.message)) detail = body.error || body.message;
        } catch { /* 非 JSON 错误就保留 HTTP 状态 */ }
        throw new Error(detail);
      }
      const buf = await res.arrayBuffer();
      const ids = new Uint16Array(buf);
      const want = Number(res.headers.get('X-Vertex-Count') || 0);
      const tileCount = Number(res.headers.get('X-Vertex-Tile-Count') || 0);
      if (!want || ids.length !== want || !tileCount) {
        throw new Error(t('replay.mapControl.vertexBadData'));
      }
      const knownTiles = Number(mapControlData?.n_tiles || 0);
      if (knownTiles && knownTiles !== tileCount) {
        throw new Error(t('replay.mapControl.vertexBadData'));
      }
      if (seq !== mapControlVertexSeq) return null;
      setMapControlVertexIds(ids, tileCount, name);
      mapControlVertexLoadingMap = '';
      mapControlVertexPromise = null;
      mapControlVertexError = '';
      mapControlModePaintKey = '';
      paintMapControlMode();
      if (mapControlWanted()) updateMapControlFrame();
      return ids;
    } catch (err) {
      if (seq !== mapControlVertexSeq) return null;
      mapControlVertexLoadingMap = '';
      mapControlVertexPromise = null;
      mapControlVertexError = String((err && err.message) || err || t('replay.mapControl.vertexLoadFail'));
      mapControlModePaintKey = '';
      paintMapControlMode();
      if (mapControlWanted()) updateMapControlFrame();
      return null;
    }
  })();
  return mapControlVertexPromise;
}

function selectMapControlMode(mode) {
  if (mode !== 'shell' && mode !== 'vertex') return;
  if (mapControlMode === mode) {
    // 上一次失败后再点一次就是重试。
    if (mode === 'vertex' && mapControlVertexError) ensureMapControlVertex(true);
    return;
  }
  mapControlMode = mode;
  try { localStorage.setItem(MAP_CONTROL_MODE_KEY, mode); } catch { /* 隐私模式 */ }
  mapControlModePaintKey = '';
  paintMapControlMode(true);
  if (!mapControlWanted()) return;
  syncMapControlXrayForMode();
  if (mode === 'vertex') ensureMapControlVertex();
  updateAllVisuals();
}

function revealMapControlPanel() {
  const panel = $('map-control-panel');
  const host = $('right-panel');
  if (!panel || !host || panel.classList.contains('hidden')) return;
  const delta = panel.getBoundingClientRect().top - host.getBoundingClientRect().top - 10;
  host.scrollTop = Math.max(0, host.scrollTop + delta);
}

/**
 * 图层面板用到的三处计数：触发键上的总数、逐组开启数、面板抬头。
 * 图权会自动开关「透视地图」（不派发 change，见 syncMapControlXrayForMode），
 * 那几个动作也要调用这里，否则面板上的数会和可见状态差一项。
 */
function paintDisplayLayerCounts() {
  const panel = $('display-layers-panel');
  if (!panel) return;
  const all = [...panel.querySelectorAll('input[type="checkbox"]')];
  let onAll = 0;
  for (const group of panel.querySelectorAll('[data-layer-group]')) {
    const inputs = [...group.querySelectorAll('input[type="checkbox"]')];
    const on = inputs.reduce((n, input) => n + (input.checked ? 1 : 0), 0);
    onAll += on;
    group.querySelector('[data-layer-group-count]').textContent = `${on} / ${inputs.length}`;
  }
  $('display-layers-count').textContent = String(onAll);
  $('display-layers-total').textContent = t('replay.layers.total', { on: onAll, total: all.length });
  $('btn-display-layers').setAttribute('aria-label', t('replay.layers.triggerAria', { on: onAll, total: all.length }));
}

function restoreMapControlXray() {
  if (!mapControlXrayOwned) return;
  mapControlXrayOwned = false;
  const xbox = $('toggle-xray');
  if (xbox && xbox.checked) {
    xbox.checked = false;
    setXRayMode(false);
    paintDisplayLayerCounts();
  }
}

/**
 * 体素外壳是透视图层，需要半透明地图；顶点染色是不透明地图上的颜色，
 * 不需要把建筑削成 30% 透明。只在“是图权自己开的透视”时切换，用户自己
 * 点过「透视地图」就尊重他的选择（用户改过之后 mapControlXrayOwned=false）。
 * 切回体素外壳时，同一份 ownership 会把它再打开。
 */
function syncMapControlXrayForMode() {
  if (!mapControlWanted()) return;
  const xbox = $('toggle-xray');
  if (!xbox || !mapControlXrayOwned) return;
  if (mapControlMode === 'vertex' && xbox.checked) {
    xbox.checked = false;
    setXRayMode(false);
    paintDisplayLayerCounts();
  } else if (mapControlMode === 'shell' && !xbox.checked) {
    xbox.checked = true;
    setXRayMode(true);
    paintDisplayLayerCounts();
  }
}

// ═══════════════════════════════════════════════════════════════════════
// 主循环
// ═══════════════════════════════════════════════════════════════════════

let lastTime = performance.now();
let frameCount = 0;
let lastInspectorTick = -1;

/**
 * 一帧：推进回放 → 相机 → 视觉层 → 面板。
 *
 * 从 `animate()` 里拆出来是为了让测试能用**固定 dt** 驱动它（`__v5.stepFrame`）：
 * headless 里 rAF 只有 1~3 fps，而 dt 又被 `if (dt > 0.25) dt = 0.25` 削平，
 * 按墙钟量相机跟随会量到帧率而不是跟随本身。在同一个 JS 任务里连调它，
 * rAF 插不进来，推进量就是确定的。
 *
 * @param {number} dt   真实 dt（秒）
 * @param {{draw?: boolean}} [opts] `draw: false` = 不碰 GPU（相机的位移计算在
 *   `renderFrame` 里，和绘不绘制无关），大批量步进时用它免得一次几百毫秒。
 */
function runFrame(dt, opts = {}) {
  const draw = opts.draw !== false;
  // 曳光按 (上一帧 tick, 这一帧 tick] 的开火事件生成，所以要在推进**之前**
  // 记住上一帧的 tick
  const prevTick = currentTick();
  const result = advanceReplay(dt);
  if (result.advanced) {
    handleReplayEvents(result.events);
    spawnTracersBetween(prevTick, currentTick());
    drawTimeline();
  }
  if (result.roundEnded) {
    setPlaying(false);
    updatePlayButton();
  }

  renderFrame(dt, (idx) => getPlayerState(idx, currentSampleIdx), { skipRender: !draw });
  updateAllVisuals();
  updateTimeDisplay();
  updateSmokeAnimations(dt, currentTime);
  updateInfernoAnimations(dt, currentTime);
  updateTracers(dt);

  const tick = currentTick();
  if (tick !== lastInspectorTick) {
    lastInspectorTick = tick;
    if (currentRound) renderRoundInspector();
  }

  if (draw && frameCount % 3 === 0 && matchData && currentRound) {
    try {
      renderMinimap(getAllPlayerStates(currentSampleIdx), currentRound.teams, getBombPosition(currentSampleIdx));
    } catch (_) {}
  }
  frameCount++;
}

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  let dt = (now - lastTime) / 1000;
  lastTime = now;
  if (dt > 0.25) dt = 0.25;

  try {
    runFrame(dt);
  } catch (err) {
    if (frameCount < 5 || frameCount % 600 === 0) console.warn('[v5] render error:', err);
  }
}

// ═══════════════════════════════════════════════════════════════════════
// 事件绑定
// ═══════════════════════════════════════════════════════════════════════

function bindEvents() {
  // 回放
  $('btn-play').addEventListener('click', togglePlay);
  $('speed-select').addEventListener('change', (e) => setPlaySpeed(parseFloat(e.target.value)));
  $('btn-prev-round').addEventListener('click', () => {
    if (activeRoundIdx > 0) setRound(activeRoundIdx - 1);
  });
  $('btn-next-round').addEventListener('click', () => {
    if (activeRoundIdx < totalRounds - 1) setRound(activeRoundIdx + 1);
  });
  $('round-grid').addEventListener('click', (e) => {
    const btn = e.target.closest('.round-btn');
    if (!btn) return;
    const idx = Number(btn.dataset.round);
    if (Number.isInteger(idx) && idx !== activeRoundIdx) setRound(idx);
  });

  // 重置视角 = 退出第一人称（如果有）并回到默认 orbit 机位
  $('btn-reset-cam').addEventListener('click', () => {
    if (isFirstPerson()) exitFirstPerson({ restore: false, toast: false, refresh: false });
    resetCamera('free');
  });

  // ── 显示图层弹层 ───────────────────────────────────────────────────────
  // 底部原来平铺的 23 个开关现在只剩一个入口；图权与两个 AI 开关在右栏
  // 「分析显示」里。这里只负责弹层的开合、组内开启数和恢复默认——
  // 各复选框原来的 change 监听、3D 渲染和请求逻辑都还在原处，没搬家。
  const dlPanel = $('display-layers-panel');
  const dlTrigger = $('btn-display-layers');
  const dlInputs = [...dlPanel.querySelectorAll('input[type="checkbox"]')];

  function setDisplayLayersOpen(open, restoreFocus = false) {
    dlPanel.classList.toggle('hidden', !open);
    dlTrigger.setAttribute('aria-expanded', String(open));
    if (open) {
      dlPanel.scrollTop = 0;
      paintDisplayLayerCounts();
      dlInputs[0]?.focus();
    } else if (restoreFocus) {
      dlTrigger.focus();
    }
  }

  dlTrigger.addEventListener('click', () => {
    setDisplayLayersOpen(dlPanel.classList.contains('hidden'));
  });
  $('display-layers-close').addEventListener('click', () => setDisplayLayersOpen(false, true));
  dlPanel.addEventListener('change', (e) => {
    if (e.target.matches('input[type="checkbox"]')) paintDisplayLayerCounts();
  });
  $('btn-display-layers-reset').addEventListener('click', () => {
    for (const input of dlInputs) {
      if (input.checked === input.defaultChecked) continue;
      input.checked = input.defaultChecked;
      input.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
  document.addEventListener('pointerdown', (e) => {
    if (dlPanel.classList.contains('hidden')) return;
    if (dlPanel.contains(e.target) || dlTrigger.contains(e.target)) return;
    setDisplayLayersOpen(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || dlPanel.classList.contains('hidden')) return;
    setDisplayLayersOpen(false, true);
  });
  paintDisplayLayerCounts();

  // HUD 上的退出按钮
  $('fp-exit').addEventListener('click', () => exitFirstPerson({ toast: true }));

  // 相机跟随开关（默认开）。取消勾选 = 立刻停止当前跟随；重新勾选不会自己
  // 开始跟，要再点一次玩家卡片。
  $('toggle-cam-follow').addEventListener('change', (e) => {
    followEnabled = e.target.checked;
    if (!followEnabled) setFollowPlayer(-1);
  });

  $('btn-download').addEventListener('click', async () => {
    try {
      const res = await fetch('/api/download');
      if (!res.ok) throw new Error((await res.json()).error || 'HTTP ' + res.status);
      const blob = await res.blob();
      const a = document.createElement('a');
      const url = URL.createObjectURL(blob);
      a.href = url;
      a.download = (loadedSource.replace(/\.[^.]+$/, '') || 'replay') + '.csz';
      a.click();
      URL.revokeObjectURL(url);
      showToast(t('replay.toast.downloaded'));
    } catch (err) {
      showToast(t('replay.toast.downloadFail', { msg: err.message }), true);
    }
  });

  // 开关只影响画面，重算一次即时的几何/材质。
  const refreshVisuals = () => updateAllVisuals();
  $('toggle-trails').addEventListener('change', (e) => setTrailsVisible(e.target.checked));
  $('toggle-names').addEventListener('change', (e) => setNamesVisible(e.target.checked));
  $('toggle-player-ids').addEventListener('change', (e) => setPlayerIdsVisible(e.target.checked));
  // 浏览器可能恢复上次的表单状态（刷新 / 后退）：让模块状态跟 DOM 对齐，
  // 否则勾选框显示"关"、头顶却还挂着编号。
  setPlayerIdsVisible($('toggle-player-ids').checked);
  $('toggle-smokes').addEventListener('change', refreshVisuals);
  $('toggle-fire').addEventListener('change', refreshVisuals);
  $('toggle-solid').addEventListener('change', refreshVisuals);
  // 真实资产层：sprite 只影响画面，图标/模型开关立刻生效
  $('toggle-smoke-sprites').addEventListener('change', (e) => {
    setSmokeSpritesVisible(e.target.checked);
    updateAllVisuals();
  });
  $('toggle-fire-sprites').addEventListener('change', (e) => {
    setFireSpritesVisible(e.target.checked);
    updateAllVisuals();
  });
  $('toggle-weapon-models').addEventListener('change', refreshVisuals);
  // 投掷物模型：关掉 = 退回改造前那个圆点（不是不画），所以不用重建轨迹
  $('toggle-nade-models').addEventListener('change', (e) => {
    setNadeModelsVisible(e.target.checked);
    updateAllVisuals();
  });
  $('toggle-weapon-icons').addEventListener('change', (e) => {
    setWeaponIconsVisible(e.target.checked);
  });
  $('toggle-crouch').addEventListener('change', (e) => {
    setCrouchDebugVisible(e.target.checked);
    updateAllVisuals();
  });
  $('toggle-aim').addEventListener('change', async (e) => {
    if (e.target.checked) {
      // 地图 BVH 是懒建的：823k 三角形要一两秒。建的时候先把按钮禁用，
      // 免得用户以为卡死了，建完再画。
      const label = e.target.closest('label');
      if (label) label.classList.add('busy');
      try {
        const bvh = await ensureMapBVH();
        if (!bvh) console.warn('[aim] 地图还没加载好，射线只会截断到玩家');
      } finally {
        if (label) label.classList.remove('busy');
      }
    }
    setAimRaysVisible(e.target.checked);
    updateAllVisuals();
  });
  $('toggle-tracers').addEventListener('change', async (e) => {
    setTracersVisible(e.target.checked);
    if (!e.target.checked) return;
    // 曳光要在墙上停下来就得有 BVH。和瞄准射线一样是懒建的：建的时候先把
    // 标签标成 busy，免得用户以为卡死了。建好之前曳光只截断到玩家。
    const label = e.target.closest('label');
    if (label) label.classList.add('busy');
    try {
      const bvh = await ensureMapBVH();
      if (!bvh) console.warn('[tracer] 地图还没加载好，曳光只会截断到玩家');
    } finally {
      if (label) label.classList.remove('busy');
    }
  });
  $('toggle-xray').addEventListener('change', (e) => {
    // 用户自己改了透视地图：以后关掉图权时不要再把它的选择抢回去。
    mapControlXrayOwned = false;
    setXRayMode(e.target.checked);
  });

  // 选手 X 光：默认开，所以这里多半是"关掉"。判定要有地图 BVH 才知道谁被墙
  // 挡着（BVH 是懒建的，823k 三角形要一两秒），和瞄准射线一样先标 busy。
  $('toggle-player-xray').addEventListener('change', async (e) => {
    showPlayerXray = e.target.checked;
    setPlayerXRayMode(showPlayerXray);
    if (showPlayerXray) await ensureVisBVH(e.target.closest('label'));
    updateAllVisuals();
  });

  // 眼睛图标：**几何驱动**，所以要有地图 BVH 才准（不然只能按视锥 + 烟雾判）。
  // BVH 是懒建的（823k 三角形要一两秒），和瞄准射线一样先标 busy。
  $('toggle-spotted').addEventListener('change', async (e) => {
    showSpottedIcons = e.target.checked;
    setSpotIconsVisible(showSpottedIcons);
    if (showSpottedIcons) await ensureVisBVH(e.target.closest('label'));
    updateAllVisuals();
  });
  // 视锥只看朝向，不需要 BVH —— 所以是同步的，立刻生效
  $('toggle-frustum').addEventListener('change', (e) => {
    showFrustum = e.target.checked;
    setViewFrustumVisible(showFrustum);
    updateAllVisuals();
  });
  $('toggle-vis-corners').addEventListener('change', async (e) => {
    geoVisCorners = e.target.checked;
    setVisCornerRaysVisible(geoVisCorners);
    if (geoVisCorners) await ensureVisBVH(e.target.closest('label'));
    updateAllVisuals();
  });

  // AI 预测：打开任意一个就把**当前回合**的预测拉下来（已经算过就是读缓存）。
  // 关掉只是不画，`aiRound` 留着 —— 再打开不用重新等。
  for (const id of ['toggle-ai-spatial', 'toggle-ai-duel']) {
    $(id).addEventListener('change', (e) => {
      if (aiWanted()) ensureAiRound();
      updateAllVisuals();
      // AI 区在传统数据下面：刚打开时如果右栏还停在顶部，会看不到反馈。
      // 先滚到面板（此时表格还没数据）；预测到了以后 ensureAiRound 再滚一次，
      // 把整张选手指标表一起露出来。只在上勾时滚，关的时候不抢用户的位置。
      if (e.target.checked) {
        // 表格已显示（缓存回合再开开关）就一次到位，不用等下一次成功回调。
        aiRevealPending = $('ai-table').classList.contains('hidden');
        revealAiPanel();
      } else if (!aiWanted()) {
        aiRevealPending = false;
      }
    });
  }

  // ── 图权 s(v)：开关 + 选手筛选 + 失败重试 ───────────────────────────────
  $('toggle-map-control').addEventListener('change', (e) => {
    if (e.target.checked) {
      // 图层是透过墙看的：地图和人物一起切成半透明，空间体素才不会全被墙挡住。
      // 如果透视本来不是用户开的，关掉图权时再恢复原样（见 restoreMapControlXray）。
      if (!$('toggle-xray').checked) mapControlXrayOwned = true;
      // 但顶点染色是不透明地图上的顶点颜色，不要替它打开透视。仅自动管的
      // 透视会随模式切换；用户手动点过之后 ownership=false，不再抢他的选择。
      syncMapControlXrayForMode();
      paintMapControlPanel();
      ensureMapControl();
      ensureMapControlVertex();
      revealMapControlPanel();
    } else {
      restoreMapControlXray();
      setMapControlVisible(false);
      mapControlPaintKey = '';
    }
    paintMapControlPanel();
    updateAllVisuals();
  });
  $('mc-players').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-mc-player]');
    if (!btn) return;
    const idx = Number(btn.dataset.mcPlayer);
    mapControlFilter = Number.isInteger(idx) ? idx : -1;
    mapControlPaintKey = '';
    paintMapControlPlayers();
    updateAllVisuals();
  });
  $('mc-retry').addEventListener('click', () => ensureMapControl(true));
  $('mc-modes').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-mc-mode]');
    if (!btn) return;
    selectMapControlMode(btn.dataset.mcMode);
  });
  paintMapControlMode(true);

  // 等待分析时用户自己滚了右栏：别等算完再把他拽回来。
  $('right-panel').addEventListener('wheel', () => { aiRevealPending = false; }, { passive: true });

  // ── 右栏指标表上的三种交互 ────────────────────────────────────────────
  const aiCols = document.querySelector('#ai-table .ai-table-cols');
  aiCols?.addEventListener('pointerover', (e) => {
    const col = e.target.closest('.ai-col, .ai-col-name');
    if (col) showAiTip(col);
  });
  aiCols?.addEventListener('pointerout', (e) => {
    if (!e.target.closest('.ai-col, .ai-col-name')) return;
    const to = e.relatedTarget;
    // 从一列直接挪到下一列时也会先 out：别把刚弹出的下一张释义闪掉
    if (to && to.closest && to.closest('.ai-col, .ai-col-name')) return;
    hideAiTip();
  });
  $('ai-table-body').addEventListener('click', (e) => {
    const row = e.target.closest('.ai-row');
    if (!row) return;
    const idx = Number(row.dataset.player);
    if (!Number.isInteger(idx)) return;
    if (e.target.closest('.ai-row-name')) {
      hideAiTip();
      focusPlayerFromAi(idx);
      return;
    }
    const cell = e.target.closest('.ai-cell');
    if (!cell) return;
    if (cell.dataset.metric === 'duel') {
      // 对枪只有死前 3 秒有值：一张整回合的曲线在这里没有意义
      showToast(t('replay.toast.duelNoChart'), true);
      return;
    }
    toggleAiChart(idx, cell.dataset.metric);
  });
  window.addEventListener('resize', () => {
    hideAiTip();
    // 侧栏宽度会随断点变：重算 canvas 的后备分辨率
    if (aiChart && aiChart.state.open) aiChart.place();
  });

  // ── 右栏 AI 面板的胜率：同一张曲线卡，不锁镜头 ─────────────────────────
  const aiWin = document.querySelector('#ai-panel .ai-win');
  aiWin?.addEventListener('pointerover', (e) => {
    const el = e.target.closest('.ai-pct[data-metric]');
    if (el) showAiTip(el);
  });
  aiWin?.addEventListener('pointerout', (e) => {
    if (!e.target.closest('.ai-pct[data-metric]')) return;
    const to = e.relatedTarget;
    // 从 CT 直接挪到 T 时也会先 out：别把刚弹出的下一张释义闪掉
    if (to && to.closest && to.closest('.ai-pct[data-metric]')) return;
    hideAiTip();
  });
  aiWin?.addEventListener('click', (e) => {
    const el = e.target.closest('.ai-pct[data-metric]');
    if (el) toggleAiChart(-1, el.dataset.metric);
  });
  // tabindex="0" 给了键盘用户一条同样的路（Enter / 空格 = 点一下）。
  // 必须 stopPropagation：document 的 Space 是"播放/暂停"，不拦住会同时触发。
  aiWin?.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const el = e.target.closest('.ai-pct[data-metric]');
    if (!el) return;
    e.preventDefault();
    e.stopPropagation();
    toggleAiChart(-1, el.dataset.metric);
  });

  // 比赛统计弹窗
  $('btn-stats').addEventListener('click', openStats);
  $('btn-stats-close').addEventListener('click', closeStats);
  $('btn-stats-share').addEventListener('click', shareMatchImage);
  // 点弹窗外面的暗色区域也算关闭（点卡片内部不关）
  $('stats-modal').addEventListener('click', (e) => {
    if (e.target === $('stats-modal')) closeStats();
  });
  // 两个页签（传统数据 / AI 数据）。AI 那一页在 switchStatsTab 里才发请求。
  document.querySelectorAll('.stats-tab').forEach((btn) => {
    btn.addEventListener('click', () => switchStatsTab(btn.dataset.tab));
  });
  document.querySelectorAll('.stats-subtab').forEach((btn) => {
    btn.addEventListener('click', () => switchStatsView(btn.dataset.statsView));
  });
  // 折线图 / 经济柱状图里的回合列都是同一个动作：跳到那一回合，弹窗不关，
  // 高亮和 AI 逐击杀卡片一起换。要看画面按 ✕ / Esc。
  $('stats-body').addEventListener('click', (e) => {
    const col = e.target.closest('[data-round-col]');
    if (col && currentRound) {
      const idx = Number(col.dataset.roundCol);
      // 先挪高亮（round 加载是异步的），再把回放跳过去
      paintActiveRound(idx);
      if (idx !== activeRoundIdx) setRound(idx);
      return;
    }
    const player = e.target.closest('[data-chart-player]');
    if (player) {
      const idx = Number(player.dataset.chartPlayer);
      if (statsSelectedPlayers.has(idx)) statsSelectedPlayers.delete(idx);
      else statsSelectedPlayers.add(idx);
      rerenderStatsView(`[data-chart-player="${idx}"]`);
      return;
    }
    const clear = e.target.closest('[data-chart-clear]');
    if (clear) {
      if (clear.disabled) return;
      statsSelectedPlayers.clear();
      rerenderStatsView('.trend-player');
      return;
    }
    const group = e.target.closest('[data-stats-chart-group]');
    if (group) {
      const chart = group.closest('[data-stats-chart-kind]');
      const kind = chart ? chart.dataset.statsChartKind : '';
      const nextGroups = TREND_GROUPS[kind] || [];
      const next = nextGroups.find((g) => g.id === group.dataset.statsChartGroup);
      if (next) {
        statsChartState[kind] = { group: next.id, metric: next.metrics[0].id };
        rerenderStatsView(`[data-stats-chart-group="${next.id}"]`);
      }
      return;
    }
    if (e.target.closest('[data-stats-summary-toggle]')) {
      statsSummaryExpanded = !statsSummaryExpanded;
      rerenderStatsView('[data-stats-summary-toggle]');
      return;
    }
    const matchupMode = e.target.closest('[data-matchup-mode]');
    if (matchupMode) {
      const next = matchupMode.dataset.matchupMode;
      if (STATS_MATCHUP_MODES.includes(next) && next !== statsMatchupMode) {
        statsMatchupMode = next;
        rerenderStatsView(`[data-matchup-mode="${next}"]`);
      }
      return;
    }
    if (e.target.closest('#stats-ai-retry')) loadAiStats(true);
  });
  $('stats-body').addEventListener('change', (e) => {
    const sel = e.target.closest('[data-stats-chart-metric]');
    if (!sel) return;
    const kind = sel.dataset.statsChartMetric;
    const state = statsChartState[kind];
    if (!state) return;
    state.metric = sel.value;
    rerenderStatsView(`[data-stats-chart-metric="${kind}"]`);
  });
  // 头像缺图（或独立运行时没有 /api/library/avatar 这条路由）：保留名字首字兜底。
  $('stats-body').addEventListener('error', (e) => {
    const img = e.target;
    if (img instanceof HTMLImageElement) img.classList.add('is-broken');
  }, true);
  // 玩家面板的头像和装备剪影也会遇到缺图（独立运行没有头像路由 / 新武器无图标）。
  $('player-list').addEventListener('error', (e) => {
    const img = e.target;
    if (img instanceof HTMLImageElement) img.classList.add('is-broken');
  }, true);
  mountTips();

  // ── 小地图：点一下放大成 2D 回放 ──────────────────────────────────────
  // 放大的是**同一块画布、同一个正交相机**：scene.js::renderMinimap 每帧按显示
  // 尺寸同步后备分辨率，所以变的只是容器大小 —— 位置 / 朝向不用另算一套，
  // 3D 场景照常在后面跑，收起来就回到角落那块小地图。
  //
  // 放大态还多两件事（`setMinimapMode2D`）：取景锁死成整张地图、不跟着存活玩家
  // 缩放平移；标记换成小一号的固定尺寸 + 每个箭头旁边写上名字。这是一块「回放」
  // 而不是「跟着镜头走的雷达」，位置关系要稳定，箭头也不能长得把房间盖住。
  const mmBox = $('minimap-container');
  const mmIsExpanded = () => mmBox.classList.contains('mm-expanded');
  let mmDrag = null;
  let mmSuppressClick = false;
  /**
   * 普通地图放大态是正方形：视口短边留 32px（雷达底图是方的，拉伸只会露出图外）。
   * Nuke 的分栏容器由 scene.js 标成 `mm-layered` 并给出 `--mm-aspect`：放大时按
   * 这个长宽比把整块宽矩形装进视口（左右留 32px，必要时以高度为准反算宽度）。
   */
  const layoutMinimap = () => {
    if (!mmIsExpanded()) return;
    const vp = $('viewport');
    if (mmBox.classList.contains('mm-layered')) {
      const aspect = Number(mmBox.style.getPropertyValue('--mm-aspect')) || 1;
      const maxW = Math.max(1, vp.clientWidth - 32);
      const maxH = Math.max(1, vp.clientHeight - 32);
      let width = maxW;
      let height = width / aspect;
      if (height > maxH) {
        height = maxH;
        width = height * aspect;
      }
      mmBox.style.width = `${Math.max(1, Math.round(width))}px`;
      mmBox.style.height = `${Math.max(1, Math.round(height))}px`;
      return;
    }
    const side = Math.max(240, Math.min(vp.clientWidth, vp.clientHeight) - 32);
    mmBox.style.width = `${side}px`;
    mmBox.style.height = `${side}px`;
  };
  const setMinimapExpanded = (on) => {
    if (on === mmIsExpanded()) return;
    mmBox.classList.toggle('mm-expanded', on);
    $('viewport').classList.toggle('mm-2d', on);
    setMinimapMode2D(on);
    if (on) {
      // 第一人称的准星 / 血量 HUD 是压在 3D 视野上的，2D 地图一打开就没意义了 ——
      // 先退出去（机位不还原，收起来还是刚才那个位置）。
      if (isFirstPerson()) exitFirstPerson({ restore: false, toast: false, refresh: false });
      layoutMinimap();
    } else {
      mmBox.style.width = '';
      mmBox.style.height = '';
      mmBox.style.cursor = '';
    }
  };

  /**
   * 在 2D 回放里点中一名选手：和点左边那张卡片**同一个动作**（展开他的详情卡 +
   * 镜头飞过去并开始跟随），然后把 2D 视图收起来 —— 镜头是在 3D 那边飞的，地图
   * 开着的话你只能看到一块 0.16 透明度的背景，等于没跳。第一人称是锁定模式，
   * 和点卡片一样只弹提示、不换目标。
   */
  const focusPlayerFromMinimap = (idx) => {
    if (isFirstPerson()) {
      showToast(t('replay.toast.fpLocked'), true);
      return;
    }
    togglePlayerDetail(idx, true);
    focusCameraOnPlayer(idx);
    setMinimapExpanded(false);
  };

  mmBox.addEventListener('click', (e) => {
    if (mmSuppressClick) {
      // A drag must not also count as "click blank space to collapse" or
      // "click a player name to jump"; the next pointerdown starts fresh.
      mmSuppressClick = false;
      return;
    }
    if (mmIsExpanded()) {
      // 放大态：点箭头 / 名字 = 选中这名选手，点空白处才是收起。坐标要按
      // `#minimap-overlay` 算 —— 容器有 1px 边框，直接拿容器的 rect 会差一点。
      const r = $('minimap-overlay').getBoundingClientRect();
      const idx = minimapPlayerAt(e.clientX - r.left, e.clientY - r.top);
      if (idx >= 0) { focusPlayerFromMinimap(idx); return; }
    }
    setMinimapExpanded(!mmIsExpanded());
  });
  // 放大后按住左键拖动平移。先观察 4px 阈值，只有真的移动才算拖动；
  // 没放大的小地图仍保持原来的“点一下开合 / 点名字选人”。
  mmBox.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    if (e.target.closest?.('#minimap-close')) return;
    mmSuppressClick = false;
    mmDrag = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      panning: false,
      checked: false,
    };
  });
  mmBox.addEventListener('pointermove', (e) => {
    const drag = mmDrag;
    if (drag && drag.pointerId === e.pointerId) {
      if (!drag.panning && !drag.checked) {
        const dx = e.clientX - drag.startX;
        const dy = e.clientY - drag.startY;
        if (dx * dx + dy * dy >= 16) {
          if (panMinimapBy(drag.startX, drag.startY, dx, dy)) {
            drag.panning = true;
            drag.lastX = e.clientX;
            drag.lastY = e.clientY;
            mmSuppressClick = true;
            try { mmBox.setPointerCapture(e.pointerId); } catch (_) { /* old browser */ }
            mmBox.style.cursor = 'grabbing';
            e.preventDefault();
          } else {
            drag.checked = true;
          }
        }
      } else if (drag.panning) {
        const dx = e.clientX - drag.lastX;
        const dy = e.clientY - drag.lastY;
        drag.lastX = e.clientX;
        drag.lastY = e.clientY;
        if (panMinimapBy(drag.startX, drag.startY, dx, dy)) e.preventDefault();
        mmBox.style.cursor = 'grabbing';
      }
      // 拖动期间不要用“指针下面是名字”覆盖成小手。
      if (drag.panning) return;
    }
    if (!mmIsExpanded()) {
      if (!drag?.panning) mmBox.style.cursor = '';
      return;
    }
    if (drag?.panning) return;
    const r = $('minimap-overlay').getBoundingClientRect();
    mmBox.style.cursor = minimapPlayerAt(e.clientX - r.left, e.clientY - r.top) >= 0 ? 'pointer' : '';
  });
  const endMinimapDrag = (e) => {
    if (!mmDrag || mmDrag.pointerId !== e.pointerId) return;
    const wasPanning = mmDrag.panning;
    mmDrag = null;
    if (wasPanning) {
      mmSuppressClick = true;
      try { mmBox.releasePointerCapture(e.pointerId); } catch (_) { /* already released */ }
    }
    mmBox.style.cursor = '';
  };
  mmBox.addEventListener('pointerup', endMinimapDrag);
  mmBox.addEventListener('pointercancel', endMinimapDrag);
  // 滚轮只缩放那一块小地图：页面不应跟着滚。Nuke 只缩指针所在的楼层；
  // 单层地图缩到 1× 时重新接回原来的自动跟随取景。标记在独立 2D 层上按
  // CSS 像素定尺寸，所以相机放大后箭头和炸弹仍然是同样大小。
  mmBox.addEventListener('wheel', (e) => {
    if (e.ctrlKey) return;                  // Ctrl+滚轮留给浏览器缩放
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    const delta = e.deltaY * unit;
    if (!delta) return;
    if (!zoomMinimapAt(e.clientX, e.clientY, delta)) return;
    e.preventDefault();
  }, { passive: false });
  // 容器是 role=button：键盘用户和点表格里的数字一样，Enter / 空格也能开合
  mmBox.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    e.stopPropagation();          // 空格在文档上是「播放 / 暂停」，不拦住会一起触发
    setMinimapExpanded(!mmIsExpanded());
  });
  $('minimap-close').addEventListener('click', (e) => {
    e.stopPropagation();          // 别再冒泡到容器上把它翻回去
    setMinimapExpanded(false);
  });
  window.addEventListener('resize', layoutMinimap);
  // 雷达底图异步载入后 scene.js 会切到 / 切回 `mm-layered`；放大态的内联宽高
  // 必须跟着换，否则会停在旧的正方形尺寸。
  window.addEventListener('minimap-layout-change', layoutMinimap);

  // 键盘
  document.addEventListener('keydown', (e) => {
    if (e.code === 'Escape') closeStats();
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    // Esc 优先退出第一人称；它和"关闭统计弹窗"共用同一个键，两个都开时一起关。
    if (e.code === 'Escape' && isFirstPerson()) { exitFirstPerson({ toast: true }); return; }
    // 再其次是放大成 2D 回放的小地图：它盖住了大半个视口
    if (e.code === 'Escape' && mmIsExpanded()) { setMinimapExpanded(false); return; }
    // 最后是右栏里的曲线卡：Esc 关掉比去够卡片右上角的 ✕ 快
    if (e.code === 'Escape' && aiChart && aiChart.state.open) { aiChart.close(); return; }
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    if (e.code === 'ArrowLeft' && currentRound) seekTo(Math.max(0, currentTime - 1));
    if (e.code === 'ArrowRight' && currentRound) seekTo(Math.min(getRoundDuration(), currentTime + 1));
    if (e.code === 'KeyR') {
      if (isFirstPerson()) exitFirstPerson({ restore: false, toast: false, refresh: false });
      resetCamera('free');
    }
  });

  // 点击玩家
  const vpCanvas = $('three-canvas');
  let down = null;
  vpCanvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
  vpCanvas.addEventListener('pointerup', (e) => {
    if (!down) return;
    const dx = e.clientX - down.x, dy = e.clientY - down.y;
    down = null;
    if (dx * dx + dy * dy > 25) return;
    if (cameraMode === 'fly') return;
    // 第一人称下点 3D 视口不再换人：换目标会把镜头带离当前选手，
    // 和"进入后无法移动相机"冲突。退出后再点。
    if (isFirstPerson()) return;
    pickPlayerAt(e.clientX, e.clientY);
  });

  // 时间线 seek：点一下跳过去，按住拖动实时跟手。
  //
  // 拖动时每次 `pointermove` 都是一次 `seekTo()`，一帧里可能跳几十个采样点 ——
  // 轨迹以前就是在这里坏掉的（见 visuals.js 的「轨迹」注释），修完之后每一次
  // 跳转都按历史重算，拖多快都不会拖出一条横穿地图的线。
  const tl = $('timeline-canvas');
  let scrubbing = false;

  const seekFromPointer = (e) => {
    if (!currentRound) return;
    const rect = tl.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    seekTo(f * getRoundDuration());
    drawTimeline();
  };

  tl.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || !currentRound) return;
    scrubbing = true;
    // 按住拖动期间先暂停，否则播放头会和手指抢同一个 currentTime
    if (isPlaying) { setPlaying(false); updatePlayButton(); }
    // 捕获指针：拖到时间线外面（甚至窗口外）也继续跟手，松手才算结束
    try { tl.setPointerCapture(e.pointerId); } catch (_) { /* 老浏览器 */ }
    seekFromPointer(e);
  });
  tl.addEventListener('pointermove', (e) => { if (scrubbing) seekFromPointer(e); });
  const endScrub = (e) => {
    if (!scrubbing) return;
    scrubbing = false;
    try { tl.releasePointerCapture(e.pointerId); } catch (_) { /* 已经释放 */ }
  };
  tl.addEventListener('pointerup', endScrub);
  tl.addEventListener('pointercancel', endScrub);
}

function fitCameraToMap() {
  const bounds = getMapBounds();
  if (!bounds) return;
  // 地图是几百毫秒 ~ 几秒后才加载完的。用户已经选中了某个玩家（镜头正跟着他）
  // 时不要抢镜头 —— 那次自动"把整张图装进画面"会把跟随直接掀掉。
  if (getFollowPlayer() >= 0) return;
  // 第一人称的相机由 scene.js 每帧按选手状态接管，这里抢镜头会让视角瞬移。
  if (isFirstPerson()) return;
  const center = new THREE.Vector3();
  bounds.getCenter(center);
  const size = new THREE.Vector3();
  bounds.getSize(size);
  const maxDim = Math.max(size.x, size.z, 1);
  const dist = maxDim * 0.42;
  camera.position.set(
    center.x + dist,
    center.y + size.y * 2.6 + maxDim * 0.18,
    center.z + dist
  );
  controls.target.copy(center);
  controls.update();
}

function showLoading(show, text) {
  const ov = $('loading-overlay');
  if (show) {
    $('loading-overlay-text').textContent = text || t('common.action.loading');
    ov.classList.remove('hidden');
    startLoadingAnimation();
  } else {
    ov.classList.add('hidden');
    stopLoadingAnimation();
  }
}

// ═══════════════════════════════════════════════════════════════════════
// 初始化
// ═══════════════════════════════════════════════════════════════════════

function init() {
  initParticles();
  bindEvents();
  try {
    initScene($('three-canvas'));
    // WASD 手动推机位 = 用户自己接管镜头：取消选中（卡片收起）+ 停止跟随。
    // 注册在 scene.js 的**移动回调**上，而不是再听一次 keydown —— 只有镜头真的
    // 被推动了才取消选中（焦点在下拉框里时不会误伤）。
    setManualMoveHandler(deselectPlayer);
    createPlayers();
    createAimRays();
    createVisCornerRays();
    createViewFrustum();
    // 轨迹的重算要读"第 i 个采样点上所有人在哪"，只有 replay-core 知道；视觉层
    // 不认识它，所以用一个回调注入（见 visuals.js 的 setTrailHistorySource）。
    // 拖时间轴之后按历史整条重算，轨迹才不会把跳转前后的位置连成一条线。
    setTrailHistorySource(rawPositionsAt);
  } catch (err) {
    console.error('[v5] 3D init failed:', err);
    showToast(t('replay.toast.initFail', { msg: err.message }), true);
  }
  // 真实 sprite 序列（烟雾 128 帧 + 火焰三张）体积不小，趁用户还在选文件就先拉。
  // 不 await：拿不到就退回程序生成的兜底贴图，不阻塞启动。
  preloadSpriteSequences([
    'smokeloop_i_0_sc_hardedge', 'flames', 'flame_omni', 'flame_wisp',
  ]);
  // AI 模型在不在（只扫目录，不加载权重）：不可用就把两个开关禁掉并说明原因。
  loadAiStatus().catch(() => {});
  // 序列到齐后预热火焰/烟雾的 shader。不做的话，第一次出现火的那一帧要同步
  // 编译 3 个 program，停顿正好落在"火刚烧起来"的瞬间。详见 prewarmFireShaders。
  prewarmFireShaders().then((ok) => {
    if (ok) console.info('[v5] 火焰 / 烟雾 shader 已预热');
  }).catch(() => {});
  // 投掷物模型（6 个，GLB ~4.5 MB + 贴图 ~10 MB）。预热是为了**第一个回合开始
  // 播放时飞行中的投掷物就已经是真模型**，而不是先闪一下兜底球。
  // 失败无所谓：`_installNadeModel` 会保留那个球。
  preloadNadeModels().then((ms) => {
    const ok = ms.filter(Boolean).length;
    console.info(`[v5] 投掷物模型已预热 ${ok}/${ms.length}`);
  }).catch(() => {});
  // 服务端已经有一份解析好的数据（比如刚才那次 .dem 提取）→ 直接接管，不用重传
  // Demo 库批次优先：?batch=<id> 时由它决定加载哪一场。
  initBatch().then((state) => {
    // 只有"根本没有 ?batch="时才能接管服务端已有的会话；失效的批次停在空态
    if (state !== 'none') return;
    fetch('/api/session').then(r => r.json()).then((st) => {
      if (st && st.loaded) {
        showToast(t('replay.toast.session', { source: st.source, sampling: st.sampling }));
        onDataReady(st);
      }
    }).catch(() => {});
  }).catch(() => {});
  requestAnimationFrame(animate);
  // 调试钩子：控制台里可以直接查场景 / 当前回合（写测试脚本也用得上）
  window.__v5 = {
    get scene() { return scene; },
    get camera() { return camera; },
    // OrbitControls：截图脚本要自己摆机位（拍 AI 弧线、拍某个玩家）时用它
    get controls() { return controls; },
    // 小地图渲染器：截图脚本用它把 256px 的画布临时放大，拍出能看清对齐的照片
    get minimapRenderer() { return minimapRenderer; },
    get minimapCamera() { return minimapCamera; },
    get radar() { return currentMinimapRadar(); },
    /**
     * 同步重画一次小地图并返回它的 dataURL。
     *
     * 截图脚本必须这么取：小地图是 WebGL 画布且没开 preserveDrawingBuffer，
     * 隔一个 JS 任务再去读就是空的/旧的；在同一个任务里画完立刻读才拿到真帧。
     */
    redrawMinimap: () => {
      if (!currentRound) return null;
      renderMinimap(
        getAllPlayerStates(currentSampleIdx),
        currentRound.teams,
        getBombPosition(currentSampleIdx),
      );
      // 底图和标记分在两张画布上（`#minimap-canvas` 是 WebGL，`#minimap-overlay`
      // 是 2D），叠一下再导出，否则截出来的图没有玩家箭头。
      const base = document.getElementById('minimap-canvas');
      const overlay = document.getElementById('minimap-overlay');
      if (!overlay) return base.toDataURL('image/png');
      const c = document.createElement('canvas');
      c.width = base.width;
      c.height = base.height;
      const ctx = c.getContext('2d');
      ctx.drawImage(base, 0, 0);
      ctx.drawImage(overlay, 0, 0);
      return c.toDataURL('image/png');
    },
    /**
     * 小地图：放大态 / 容器尺寸 / 标记的实际显示尺寸（CSS 像素）。
     * 测试用它核对「点一下真的放大了」和「炸弹比箭头小」。
     */
    get minimap() {
      const box = $('minimap-container');
      const r = box.getBoundingClientRect();
      const radar = currentMinimapRadar();
      return {
        expanded: box.classList.contains('mm-expanded'),
        layered: box.classList.contains('mm-layered'),
        size: [Math.round(r.width), Math.round(r.height)],
        canvas: $('minimap-canvas').width,
        overlay: $('minimap-overlay').width,
        canvasSize: [$('minimap-canvas').width, $('minimap-canvas').height],
        glyph: minimapGlyphMetrics(),
        layers: (radar?.layers ?? []).map((layer) => ({
          id: layer.id,
          crop: layer.crop,
          aspect: layer.aspect,
        })),
        floorBelowZ: radar?.lowerBelowZ ?? null,
        cameraBoxes: minimapCameraDebug(),
        zoom: minimapZoomDebug(),
        // 2D 回放里每个箭头 + 名字的点击热区（相对画布的 CSS 像素）：测试照着它点
        hits: minimapHitDebug(),
      };
    },
    get round() { return currentRound; },
    get summary() { return matchData; },
    // 地图配色来源：'game' = 用 CS2 材质烘的颜色，'synthetic' = 退回水泥灰
    get mapColors() { return getMapColorStats(); },
    // 换一套配色（换调色板时用）：只重涂顶点色，不重载 130 MB 的 OBJ
    mapColorsFrom: (name) => reloadMapColors(name),
    get smoke() { return smokeDebugStats(); },
    get fire() { return fireDebugStats(); },
    /**
     * AI 预测：状态 / 当前回合的载荷概要 / 插值后的这一帧 / 3D 层真实画了什么。
     *
     * `frame.duel = {a, b, p, t0, t1, fade, names}`，其中 `a` 是**这场对枪
     * 会死的那个**（弧线靠近他的那一端）、`p = P(a 赢)` —— 弧线就是从 a 到 b
     * 按它切成两段落色的，数字在右栏指标表的「对枪」那一格。
     * `frame.players[p] = {alive, canKill, nextDeath, nextKill}` 是指标表的五列。
     */
    get ai() {
      const frame = aiFrameAt(currentSampleIdx);
      return {
        status: aiStatus,
        round: aiRound ? {
          round: aiRound.round,
          stride: aiRound.stride,
          samples: aiRound.samples.length,
          cached: aiRound.cached,
          ms: aiRound.ms,
          duels: (aiRound.duels || []).length,
          points: aiRound.duel.a.filter((v) => v != null).length,
        } : null,
        loadedFor: aiRoundFor,
        activeRound: activeRoundIdx,
        analyzing: aiAnalyzing,
        progress: {
          target: aiProgressTarget,
          shown: aiProgressShown,
          stage: aiStage,
          elapsed: aiElapsed,
        },
        frame,
        overlay: aiOverlayDebug(),
        // 表头释义 / 曲线卡：测试要能读到"弹没弹、画没画"，而不只是状态变量
        tip: aiTipMetric
          ? {
            metric: aiTipMetric,
            title: $('ai-tip-title').textContent,
            body: $('ai-tip-body').textContent,
            hint: $('ai-tip-hint').textContent,
            shown: $('ai-tip').classList.contains('show'),
          }
          : null,
        chart: aiChart ? aiChart.state : { open: false },
      };
    },
    /** 测试 / 调试：手动保证当前回合有预测（`true` = 跳过缓存重算）。 */
    ensureAi: (force = false) => ensureAiRound(!!force),
    /**
     * 图权 s(v)：状态 / 当前检查点实际画了多少个体素。
     * `counts` 的下标是 [仅 CT, 仅 T, 双方共有]。
     */
    get mapControl() {
      return {
        ...mapControlDebug(),
        enabled: mapControlWanted(),
        loadedFor: mapControlDataRound,
        loadingFor: mapControlLoadingRound,
        error: mapControlError,
        filter: mapControlFilter,
        mode: mapControlMode,
        vertex: mapControlVertexDebug(),
        vertexError: mapControlVertexError,
        vertexLoadingFor: mapControlVertexLoadingMap,
        players: (mapControlData?.players || []).map((p) => p.name),
        teams: (mapControlData?.teams || []).slice(),
        sampleFrames: mapControlData ? mapControlData.sample_frames.slice() : [],
      };
    },
    /** 测试 / 调试：手动拉当前回合的图权缓存（true = 重试）。 */
    ensureMapControl: (force = false) => ensureMapControl(!!force),
    setMapControlMode: (mode) => {
      selectMapControlMode(mode);
      return mapControlMode;
    },
    setMapControlFilter: (i) => {
      mapControlFilter = Number.isInteger(i) && i >= 0 ? i : -1;
      mapControlPaintKey = '';
      paintMapControlPlayers();
      updateAllVisuals();
      return mapControlFilter;
    },
    // 真实资产层：清单/图标/序列加载状态 + 每个玩家挂的武器模型
    get assets() { return assetDebugStats(); },
    get weapons() { return weaponModelStats(); },
    // 飞行中的投掷物：多少条轨迹用上了真模型 / 还在等 / 没有映射
    get nades() { return nadeModelDebugStats(); },
    // 给脚本用的驱动入口：加载一个本机文件、跳到某个采样点、读当前玩家状态
    loadPath: (p) => startLoad(p),
    seekSample: (i) => {
      if (!currentRound) return false;
      seekTo(currentRound.round_seconds[
        Math.min(Math.max(0, i | 0), currentRound.ticks.length - 1)] || 0);
      updateAllVisuals();
      return true;
    },
    get players() { return currentRound ? getAllPlayerStates(currentSampleIdx) : []; },
    /** 头顶的选手编号牌（「选手 ID」开关）：文字 / 显隐 / 是否 Sprite / 位置。 */
    get playerIds() { return playerIdDebug(); },
    /**
     * 玩家轨迹（`轨迹` 开关画的那条折线）：每条的画出来的点 / 点数 / 对应的采样点。
     *
     * 拖时间轴之后这里必须是"按历史重算过的"轨迹 —— 同一条轨迹同一个采样点，
     * 换一种到达方式（一路播过来 / 直接跳过来）读出来的点要一模一样。
     */
    get trails() { return trailDebugStats(); },
    get sampleIdx() { return currentSampleIdx; },
    get currentTime() { return currentTime; },
    get playSpeed() { return playSpeed; },
    get isPlaying() { return isPlaying; },
    /**
     * 测试用：手动按固定 dt 推进回放（一次调用 = 一帧）。
     *
     * 和 `tickTracers` 同一个套路：主循环也在按真实 dt 推进，但测试是在**同一个
     * JS 任务里**连着调它，rAF 插不进来 —— 所以推进量是确定性的，不受 headless
     * 帧率影响。量倍速只能这么量：headless + swiftshader 只有 ~2 fps，而主循环
     * 里有 `if (dt > 0.25) dt = 0.25` 防掉帧跳太远，按墙钟量出来的高倍速会被
     * 这个 clamp 削掉。
     */
    stepReplay: (dt) => {
      if (!currentRound) return null;
      const before = currentTime;
      const r = advanceReplay(dt);
      updateAllVisuals();
      updateTimeDisplay();
      return {
        delta: currentTime - before,
        time: currentTime,
        sample: currentSampleIdx,
        advanced: r.advanced,
        roundEnded: r.roundEnded,
      };
    },
    /**
     * 测试用：按固定 dt 走**一帧完整主循环**（和 animate 里那一趟一模一样，
     * 见 runFrame）—— 只有它会把相机一起推。相机跟随要量「人和镜头的位移是不是
     * 同一个」，必须这么走：headless 下 rAF 只有 1~3 fps。
     *
     * 第二个参数传 false = 这一帧不画（相机逻辑照跑，只是省掉一次几百毫秒的
     * 绘制），大批量步进时用。
     */
    stepFrame: (dt, draw = true) => {
      runFrame(dt || 1 / 60, { draw: draw !== false });
      return {
        time: currentTime,
        sample: currentSampleIdx,
        cameraAnimating: isCameraAnimating(),
        camera: [camera.position.x, camera.position.y, camera.position.z],
        target: [controls.target.x, controls.target.y, controls.target.z],
      };
    },
    // 相机模式（第一人称的眼高也要跟着下蹲走，见 scene.js）
    setCameraMode, setFocusedPlayer,
    get mapBVHStats() { return getMapBVHStats(); },
    /**
     * 直接问一次地图 BVH（不经过渲染管线）。测试用它当"独立参考"，
     * 验证画出来的射线终点确实落在 BVH 的命中点上。
     */
    rawRaycast: (ox, oy, oz, dx, dy, dz, maxDist) => {
      const bvh = getMapBVH();
      return bvh ? raycastBVH(bvh, ox, oy, oz, dx, dy, dz, maxDist) : -1;
    },
    /** 画出来的瞄准射线（真实几何，不是数据）：起点 / 终点 / 命中类型 / 颜色 */
    get aimRays() {
      const out = [];
      for (let i = 0; i < 10; i++) {
        const r = aimRayAt(i);
        if (!r) { out.push(null); continue; }
        const a = r.line.geometry.attributes.position;
        out.push({
          visible: r.line.visible,
          start: a ? [a.getX(0), a.getY(0), a.getZ(0)] : null,
          end: a ? [a.getX(1), a.getY(1), a.getZ(1)] : null,
          hitPlayer: r.hitPlayer != null ? r.hitPlayer : -1,
          distance: r.distance != null ? r.distance : -1,
          color: r.line.material.color.getHex(),
          markVisible: r.mark.visible,
          markPos: [r.mark.position.x, r.mark.position.y, r.mark.position.z],
        });
      }
      return out;
    },
    // ── 子弹曳光 ────────────────────────────────────────────────────────
    /** 当前在飞的曳光（真实几何：起点 / 方向 / 已飞距离 / 命中类型 / 段长） */
    get tracers() { return tracerDebugStats(); },
    /** 本回合的开火事件（精确 tick + 开枪者）；老 .csz 没有就是空表 */
    get fireEvents() { return roundFireEvents || []; },
    /** 测试用：手动让某个玩家在当前采样点打一发曳光，返回它的调试信息 */
    spawnTracer: (playerIdx) => {
      if (!currentRound) return null;
      const tracer = spawnTracer(getAllPlayerStates(currentSampleIdx), playerIdx);
      return tracer ? tracerInfo(tracer) : null;
    },
    /** 测试用：走一遍主循环里的"这段 tick 里有谁开了枪"逻辑，返回生成条数 */
    stepTracers: (fromTick, toTick) => spawnTracersBetween(fromTick, toTick),
    /**
     * 测试用：手动按固定 dt 推进曳光（一次调用 = 一帧）。
     * 主循环也在按真实 dt 推进，但测试是在**同一个 JS 任务里**连着调它，
     * rAF 插不进来 —— 所以动画是确定性的，不受 headless 帧率影响。
     */
    tickTracers: (dt) => { updateTracers(dt || 1 / 60); return tracerDebugStats(); },
    // 下蹲调试层：直接读每个玩家画出来的碰撞盒高度 / 眼高，验证渲染而不只看数据
    get crouchDebug() {
      const out = [];
      for (let i = 0; i < 10; i++) {
        const pg = playerGroupAt(i);
        if (!pg || !pg.hull) { out.push(null); continue; }
        // 小人的世界坐标：身体组被非等比压缩过，所以量头顶要用世界包围盒，
        // 不能只看 scale。注意要减掉 group 的世界 y（= 地图高度），
        // 否则量到的是"海拔"而不是"离地多高"。
        const headW = pg.head.getWorldPosition(new THREE.Vector3());
        const bodyScale = pg.body.scale.y;
        out.push({
          hullH: pg.hull.scale.y / SCALE,
          hullBaseY: (pg.hull.position.y - pg.hull.scale.y / 2) / SCALE,
          eyeY: pg.eye.position.y / SCALE,
          rulerY: pg.ruler.scale.y / SCALE,
          visible: pg.hull.visible && pg.eye.visible && pg.ruler.visible,
          bodyRatio: bodyScale,
          figureH: bodyScale * 72,                       // 压缩后的名义身高（HU）
          headY: (headW.y - pg.group.position.y) / SCALE, // 头心离地高度（HU）
          headScaleY: pg.head.scale.y,                   // 必须恒为 1：头不能被压扁
          hpY: pg.hpBg.position.y / SCALE,               // 血条离地高度（HU）
          // 步态：直接读画出来的腿
          legSwingL: pg.legPivotL.rotation.x,             // 弧度，+ 是往前
          legSwingR: pg.legPivotR.rotation.x,
          hipY: pg.legPivotL.position.y / SCALE,          // 胯高（HU）
          // 两只脚各自离地多高、前后差多远（HU）—— 用来验证"真的在迈步"。
          // 注意不能用 getWorldPosition()：那给的是腿的**中心**。脚底是腿网格
          // 局部坐标里的 (0, -P_LEG_HALF, 0)，要走完整条链（含网格自己的 scale.y）。
          ...(() => {
            const V = pg.group.position.constructor;
            // 脚底 = 腿网格局部坐标的 (0, -P_LEG_HALF, 0)，要走完整条链
            // （含网格自己的 scale.y）。不能用 getWorldPosition()，那给的是腿的**中心**。
            const fl = pg.legL.localToWorld(new V(0, -0.39, 0));
            const fr = pg.legR.localToWorld(new V(0, -0.39, 0));
            const gy = pg.group.position.y;
            // 前后差必须在**模型局部坐标**里量：group 是按 yaw 转过的，
            // 世界 z 差里混了 yaw（还有 ±0.13 的左右腿间距），会看出一个假相移。
            const ll = pg.group.worldToLocal(fl.clone());
            const lr = pg.group.worldToLocal(fr.clone());
            return {
              footL: (fl.y - gy) / SCALE,
              footR: (fr.y - gy) / SCALE,
              footSpread: (ll.z - lr.z) / SCALE,          // 沿模型正前方的前后差
              footLateral: (ll.x - lr.x) / SCALE,         // 左右间距（应该恒定 -0.26 m）
            };
          })(),
        });
      }
      return out;
    },
    // ── 「可见敌人」眼睛 ─────────────────────────────────────────────────
    /** 左侧卡片里当前选中的玩家下标；-1 = 没选中（此时不画任何眼睛） */
    get selectedPlayer() { return expandedPlayerIdx; },
    /** 测试用：等价于点一下某张玩家卡（选中 + 展开详情），传 -1 取消选中 */
    selectPlayer: (i) => {
      if (i < 0) { togglePlayerDetail(expandedPlayerIdx); }
      else { togglePlayerDetail(i, true); }
      updateAllVisuals();
      return expandedPlayerIdx;
    },

    // ── 第一人称摄像机（左侧卡片 → 摄像机 → 第一人称摄像机）──────────────
    firstPerson: {
      /** 正在观察的玩家下标；-1 = 没开 */
      get player() { return firstPersonIdx; },
      get active() { return isFirstPerson(); },
      /** 镜头真的锁住了吗：first 模式 + OrbitControls 已禁用 */
      get locked() { return cameraMode === 'first' && controls.enabled === false; },
      /** HUD 是否可见（DOM 状态，不是变量） */
      get hudVisible() {
        const el = $('fp-hud');
        return !!el && !el.classList.contains('hidden');
      },
      /** 当前 HUD 上写着的数字（从 DOM 读，验证渲染而不只看状态） */
      get hud() {
        return {
          name: $('fp-name').textContent,
          team: $('fp-team').textContent,
          hp: $('fp-hp').textContent,
          hpFill: $('fp-hpfill').style.width,
          armor: $('fp-armor').textContent,
          helmet: $('fp-helmet').textContent,
          weapon: $('fp-weapon').textContent,
          inventory: $('fp-inventory').textContent,
        };
      },
      /** 进入某个选手的第一人称（等价于卡片下拉里选「第一人称摄像机」） */
      enter(i) { return enterFirstPerson(i); },
      /** 退出并恢复进入前的 orbit 机位 */
      exit(opts) { return exitFirstPerson(opts); },
    },

    // ── 相机跟随（选中玩家之后镜头跟着他走，见 scene.js）────────────────
    cameraFollow: {
      /** 开关（`toggle-cam-follow`，默认开） */
      get enabled() { return followEnabled; },
      /** 正在跟的玩家下标；-1 = 没在跟 */
      get player() { return getFollowPlayer(); },
      /** 真的在跟吗（orbit 模式下且有人可跟） */
      get active() { return cameraMode === 'orbit' && getFollowPlayer() >= 0; },
      /** 飞向玩家那 0.7s 的动画还在跑吗 */
      get animating() { return isCameraAnimating(); },
      /** 摄像机相对视角中心的偏移；跟随期间它必须恒定 */
      get offset() {
        return [
          camera.position.x - controls.target.x,
          camera.position.y - controls.target.y,
          camera.position.z - controls.target.z,
        ];
      },
      /** 视角中心（controls.target）的世界坐标 */
      target() {
        return [controls.target.x, controls.target.y, controls.target.z];
      },
      /** 测试用：等价于点一下某张玩家卡（选中 + 飞过去 + 开始跟随） */
      focus(i) {
        if (i >= 0) togglePlayerDetail(i, true);
        focusCameraOnPlayer(i);
        return getFollowPlayer();
      },
      stop() { setFollowPlayer(-1); return getFollowPlayer(); },
    },
    /** 当前采样点下，某个玩家能看到的敌人（已按队伍过滤，升序） */
    visibleEnemiesOf: (viewer) => visibleEnemiesOf(viewer, currentSampleIdx),
    /** 当前选中玩家的可见敌人；没选中就是空表 */
    get visibleEnemies() {
      return expandedPlayerIdx >= 0 ? visibleEnemiesOf(expandedPlayerIdx, currentSampleIdx) : [];
    },
    /** 这份数据到底有没有 spotted 列（`--no-spotted` 提取的没有） */
    get hasSpotted() { return hasSpottedData(); },
    /** 画出来的眼睛图标（真实 sprite：可见性 / 世界坐标 / 高度） */
    get spotIcons() { return spotIconDebug(); },
    spotIconAt,

    // ── 几何可观测性（visibility.js）─────────────────────────────────────
    visibility: {
      /** 眼睛图标开着吗（`toggle-spotted`）。图标**只有几何这一个来源** */
      get iconsEnabled() { return showSpottedIcons; },
      /** 视锥开关（`toggle-frustum`） */
      get frustumEnabled() { return showFrustum; },
      /** 角落调试射线开关（`toggle-vis-corners`） */
      get cornersEnabled() { return geoVisCorners; },
      /** 最近一次 evaluate() 的统计：pairs / rays / mapHits / smokeHits / ms … */
      get stats() { return visStats; },
      /** 原始结果：visible / clear / reason 都是 Uint8Array，下标 `b*n+a` = 「b 看得见 a」 */
      get result() { return visResult; },
      /** 当前 tick 的烟雾遮挡体个数 */
      get occluderCount() { return visOccluders.length; },

      /**
       * 整张 10×10 矩阵，`matrix[b][a]` = 「b 看得见 a」；对角线是 null。
       * 开关没打开时会**按需算一次**（结果也会灌进 `stats` / `result`）。
       */
      matrix() {
        if (!currentRound) return null;
        if (!visResult) computeGeoVisibility(getAllPlayerStates(currentSampleIdx), currentTick());
        const r = visResult;
        const rows = [];
        for (let b = 0; b < r.n; b++) {
          const row = new Array(r.n);
          for (let a = 0; a < r.n; a++) row[a] = a === b ? null : r.visible[b * r.n + a];
          rows.push(row);
        }
        return rows;
      },
      /** 强制重算一次（不管开关） */
      recompute() {
        if (!currentRound) return null;
        computeGeoVisibility(getAllPlayerStates(currentSampleIdx), currentTick());
        return visStats;
      },
      /** 某个观察者能观测到的全部其他人（含队友，升序）。默认用当前选中的那个 */
      visibleOf(viewerIdx) {
        const i = viewerIdx == null ? expandedPlayerIdx : viewerIdx;
        return geoVisibleOf(i, visResult);
      },
      /** 每个角落的明细（给脚本/测试用）：`{viewer, target, eye, corners:[…]}` */
      pairsOf(viewerIdx) {
        if (!currentRound) return [];
        const states = getAllPlayerStates(currentSampleIdx);
        const out = [];
        for (let a = 0; a < states.length; a++) {
          if (a === viewerIdx) continue;
          if (!states[a] || !states[a].alive) continue;
          if (!states[viewerIdx] || !states[viewerIdx].alive) continue;
          const d = pairVisibility(states[viewerIdx], states[a], {
            castMapRay: visCastMapRay, occluders: visOccluders, viewerIdx, targetIdx: a,
          });
          out.push({ viewer: viewerIdx, target: a, visible: d.visible, clear: d.clear, reason: d.reason, corners: d.corners });
        }
        return out;
      },
      /** 画出来的角落调试射线（段数 / drawRange） */
      cornerRays: visCornerRayDebug,
      /** 画出来的视锥（远端 4 个角的世界坐标 / 张角 / 起点） */
      frustum: viewFrustumDebug,
    },

    // ── 选手 X 光（player-xray.js）：从**摄像机**量谁被墙挡住 ────────────
    playerXray: {
      /** 开关（`toggle-player-xray`，默认开） */
      get enabled() { return showPlayerXray; },
      /** 最近一次判定的统计：players / rays / blocked / mapHits / smokeHits / ms */
      get stats() { return playerXrayStats; },
      /** `[i] = 1` 表示第 i 个选手被挡住，只能透视看到 */
      get flags() { return Array.from(playerXrayFlags); },
      /** 判定用的摄像机位置（**game 空间**，和玩家状态同一套坐标） */
      get cameraGame() { const c = cameraGamePos(); return { x: c.x, y: c.y, z: c.z }; },
      /** 画出来的幽灵状态：读**真实材质**（不透明度 / 测不测深度 / 绘制顺序） */
      get ghosts() { return playerXRayDebug(); },
      /** 不管开关，按当前摄像机强制重算一次 */
      recompute() {
        if (!currentRound) return null;
        const tester = ensurePlayerXrayTester();
        tester.setOccluders(smokeOccludersAt(currentRound.smoke, currentTick()));
        playerXrayStats = tester.classify(
          cameraGamePos(), getAllPlayerStates(currentSampleIdx)).stats;
        setPlayerXRayFlags(playerXrayFlags);
        return playerXrayStats;
      },
    },
  };
  console.log('[v5] cs-net-v5 demo_extract studio ready');
}

init();
