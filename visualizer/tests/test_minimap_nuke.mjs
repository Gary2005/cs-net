/**
 * test_minimap_nuke.mjs — Nuke 小地图「上下层并排」的浏览器回归。
 *
 * 验证的不是「有一张叫 Nuke 的图」，而是双层真的各归各的：
 *
 *   1. 角落小地图和 2D 回放都是宽矩形，`lower | upper` 两块底板各自铺满；
 *   2. 每块的玩家箭头只收本层高度（z 阈值来自 map.json），命中范围也不越过分隔线；
 *   3. 主场景人物 / 烟雾 / 爆炸物在小地图那一趟用世界空间 clipping plane 筛楼层，
 *      底图 scene 不裁切；画完 renderer 的裁切、viewport、scissor、autoClear 全部还原；
 *   4. 层名标签可见、顺序是 lower → upper；标签不抢鼠标，点下层箭头仍能选中并收起。
 *
 * 用法：
 *     node visualizer/tests/test_minimap_nuke.mjs <server-url> <nuke-match.csz> [shot.png]
 *
 * 需要先起服务并选好 demo 库（`python -m app.server --port 5099 --no-watch`），
 * 传入的比赛必须是 de_nuke。脚本自己 POST /api/load 装会话。
 */

import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const CANDIDATES = [
  process.env.CHROME_PATH,
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].filter(Boolean);

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const BASE = process.argv[2] || 'http://127.0.0.1:5099';
const CSZ = process.argv[3];
const SHOT = process.argv[4] || join(ROOT, '.build', 'minimap_nuke.png');

if (!CSZ) {
  console.error('用法: node visualizer/tests/test_minimap_nuke.mjs <server-url> <nuke-match.csz> [shot.png]');
  process.exit(2);
}
const CHROME = CANDIDATES.find((p) => existsSync(p));
if (!CHROME) {
  console.log('SKIP: no Chrome found (set CHROME_PATH)');
  process.exit(2);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let passed = 0, failed = 0, skipped = 0;
const check = (name, ok, detail = '') => {
  if (ok) { passed++; console.log(`  ok   ${name}`); }
  else { failed++; console.log(`  FAIL ${name}${detail ? '   ' + detail : ''}`); }
};
const skip = (name, why) => { skipped++; console.log(`  SKIP ${name}   ${why}`); };

// ── 载入 Nuke 比赛 ───────────────────────────────────────────────────────────
const loadRes = await fetch(`${BASE}/api/load`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ path: CSZ }),
}).catch((err) => { console.error('无法连接服务: ' + err.message); process.exit(1); });
const load = await loadRes.json().catch(() => null);
if (loadRes.status !== 200 || !load?.job_id) {
  console.error(`FAIL 无法加载 ${CSZ}: ${loadRes.status} ${JSON.stringify(load)}`);
  process.exit(1);
}

let summary = null;
for (let i = 0; i < 900; i++) {
  const st = await (await fetch(`${BASE}/api/load/status?job_id=${load.job_id}`)).json();
  if (st.state === 'done') { summary = st.summary; break; }
  if (st.state === 'error') { console.error('FAIL 解析失败: ' + st.error); process.exit(1); }
  await sleep(1000);
}
if (!summary) { console.error('FAIL 解析超时'); process.exit(1); }
if (summary.map !== 'de_nuke') {
  console.error(`FAIL ${CSZ} 的地图是 ${summary.map}，这条回归只测 de_nuke`);
  process.exit(1);
}

// ── 起无头 Chrome + CDP（和 test_minimap_zoom.mjs 用同一套办法） ──────────────
const PORT = Number(process.env.CDP_PORT || (20000 + Math.floor(Math.random() * 20000)));
const profile = mkdtempSync(join(tmpdir(), 'mmnuke-'));
const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--no-sandbox',
  '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--window-size=1600,1000', 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] });

let wsUrl = null;
for (let i = 0; i < 80 && !wsUrl; i++) {
  await sleep(250);
  try {
    const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    wsUrl = list.find((t) => t.type === 'page')?.webSocketDebuggerUrl;
  } catch { /* Chrome 还没起来 */ }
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
const runtimeErrors = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === 'Runtime.exceptionThrown') {
    runtimeErrors.push(m.params.exceptionDetails.exception?.description
      || m.params.exceptionDetails.text);
  }
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
    const text = m.params.args.map((a) => a.value || a.description).join(' ');
    // 没有头像 / 缩略图的临时库会 404；这不是小地图 JS 的错误。
    if (!/Failed to load resource/.test(text)) runtimeErrors.push(text);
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
    throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 600));
  }
  return r.result?.result?.value;
};
const shot = async (file, clip) => {
  const r = await send('Page.captureScreenshot', clip
    ? { format: 'png', clip: { ...clip, scale: 2 } }
    : { format: 'png' });
  if (r.result?.data) writeFileSync(file, Buffer.from(r.result.data, 'base64'));
};

await send('Runtime.enable');
await send('Page.enable');
await send('Page.navigate', { url: `${BASE}/replay` });

let ready = false;
for (let i = 0; i < 240 && !ready; i++) {
  await sleep(500);
  ready = await evaluate(`(() => {
    const app = document.getElementById('app');
    return !!app && !app.classList.contains('hidden')
      && !!window.__v5 && !!window.__v5.round
      && window.__v5.radar?.layers?.length === 2
      && document.getElementById('minimap-container')?.classList.contains('mm-layered');
  })()`).catch(() => false);
}
check('Nuke 双层小地图初始化完成（回放页 + 两层雷达）', ready);
if (!ready) {
  console.log('SKIP: 页面没起来，后面的检查没法做');
  ws.close();
  chrome.kill();
  process.exit(1);
}

// 固定时间轴，避免在「先取命中点再点击」之间玩家还在动。
if (await evaluate('window.__v5.isPlaying')) {
  await evaluate("document.getElementById('btn-play').click()");
  await sleep(250);
}

// 真实比赛的第 0 回合经常全员都在上层（例如手枪局没人下 B）。扫一遍当前回合，
// 跳到一个上下层都有存活玩家的采样点；当前回合没有就换到下两个回合再找。
// 双层标记 / 点击的断言必须在「两层同时有人」的时刻才有意义。
const findFloorSample = () => evaluate(`(() => {
  const v = window.__v5;
  const r = v.round;
  const threshold = v.radar.lowerBelowZ;
  const n = r?.ticks?.length || 0;
  for (let i = 0; i < n; i += 16) {
    let lower = 0, upper = 0;
    for (const p of r.players || []) {
      if (!p.alive?.[i]) continue;
      const z = p.z?.[i];
      if (!Number.isFinite(z)) continue;
      if (z < threshold) lower++; else upper++;
    }
    if (lower > 0 && upper > 0) {
      v.seekSample(i);
      return { found: true, sample: i, lower, upper, n, round: r.idx };
    }
  }
  return { found: false, sample: -1, n, round: r?.idx };
})()`);
const roundTotal = await evaluate('window.__v5.summary?.rounds?.length ?? 0');
let floorSample = { found: false, sample: -1 };
for (let roundIdx = 0; roundIdx < Math.min(roundTotal, 4) && !floorSample.found; roundIdx++) {
  if (roundIdx > 0) {
    const clicked = await evaluate(`(() => {
      const btn = document.querySelector('#round-grid .round-btn[data-round="${roundIdx}"]');
      if (btn) btn.click();
      return !!btn;
    })()`);
    if (!clicked) break;
    for (let wait = 0; wait < 150; wait++) {
      await sleep(200);
      if (await evaluate(`window.__v5.round?.idx === ${roundIdx}`).catch(() => false)) break;
    }
    if (await evaluate('window.__v5.isPlaying')) {
      await evaluate("document.getElementById('btn-play').click()");
      await sleep(200);
    }
  }
  floorSample = await findFloorSample();
}
if (floorSample.found) {
  await sleep(300);
} else {
  skip('找到上下层同时有存活玩家的采样点', '前 4 个回合都没有两层同时有人的时刻');
}

await sleep(700);
/** 同步重画一次，保证接下来读到的命中 / 像素是这一时刻的。 */
const redraw = () => evaluate('window.__v5.redrawMinimap()');
const mm = async () => {
  await redraw();
  return evaluate('window.__v5.minimap');
};

// ── 1. 双层配置和初始小地图 ──────────────────────────────────────────────────
const radar = await evaluate(`(() => {
  const r = window.__v5.radar;
  return {
    layers: r.layers.map((l) => ({ id: l.id, crop: l.crop, aspect: l.aspect })),
    lowerBelowZ: r.lowerBelowZ,
  };
})()`);
check('雷达两层顺序是 lower → upper',
  radar.layers.length === 2 && radar.layers[0].id === 'lower' && radar.layers[1].id === 'upper',
  radar.layers.map((l) => l.id).join(','));
check('lower 裁切比 upper 窄（B 点侧栏）',
  radar.layers[0].aspect < 1 && radar.layers[1].aspect > 1,
  JSON.stringify(radar.layers.map((l) => l.aspect)));
check('下层判定沿用 map.json 的 lower_below_z',
  typeof radar.lowerBelowZ === 'number', String(radar.lowerBelowZ));

const labelInfo = await evaluate(`(() => {
  const box = document.getElementById('minimap-container');
  return [...document.querySelectorAll('.mm-floor-label')].map((n) => ({
    floor: n.dataset.floor,
    text: n.textContent.trim(),
    display: getComputedStyle(n).display,
    parentDisplay: getComputedStyle(n.parentElement).display,
    pointerEvents: getComputedStyle(n).pointerEvents,
    font: getComputedStyle(n).fontSize,
  }));
})()`);
check('层名标签可见、顺序 lower → upper',
  labelInfo.length === 2
  && labelInfo[0].floor === 'lower' && labelInfo[1].floor === 'upper'
  && labelInfo.every((l) => l.display !== 'none' && l.parentDisplay !== 'none'),
  JSON.stringify(labelInfo));
check('层名标签不拦截鼠标（点击仍归小地图）',
  labelInfo.every((l) => l.pointerEvents === 'none'), JSON.stringify(labelInfo.map((l) => l.pointerEvents)));
check('层名是「下层 B / 上层」（或英文标签）',
  labelInfo[0].text && labelInfo[1].text && labelInfo[0].text !== labelInfo[1].text,
  `${labelInfo[0]?.text} / ${labelInfo[1]?.text}`);

const m0 = await mm();
const wantAspect = radar.layers.reduce((s, l) => s + l.aspect, 0);
check('Nuke 角落小地图是宽矩形（不再是 200²）',
  m0.layered && m0.expanded === false && m0.size[0] > m0.size[1] * 1.8,
  JSON.stringify(m0.size));
check('角落小地图的宽高比 = 两层裁切宽高比之和',
  Math.abs(m0.size[0] / m0.size[1] - wantAspect) / wantAspect < 0.03,
  `${m0.size[0]}/${m0.size[1]} vs ${wantAspect.toFixed(4)}`);
check('后备画布也变成横向分辨率',
  m0.canvasSize && m0.canvasSize[0] > m0.canvasSize[1] * 1.8,
  JSON.stringify(m0.canvasSize));
check('角落态标记尺寸保持原样（箭头 14 / 炸弹 7）',
  m0.glyph?.mode === 'small' && m0.glyph.arrow === 14 && m0.glyph.bomb === 7,
  JSON.stringify(m0.glyph));

const smallClip = await evaluate(`(() => {
  const c = document.getElementById('minimap-container').getBoundingClientRect();
  return c.left >= 0 && c.top >= 0 && c.right <= innerWidth + 1;
})()`);
check('角落小地图不超出页面横向范围', smallClip);

if (SHOT) {
  await shot(SHOT.replace(/\.png$/i, '_small.png'), await evaluate(`(() => {
    const r = document.getElementById('minimap-container').getBoundingClientRect();
    return { x: r.left - 4, y: r.top - 4, width: r.width + 8, height: r.height + 8 };
  })()`));
}

// ── 2. 双层真的分两趟画：底图不裁切，主场景各用一张楼层裁切面 ────────────────
const drawPasses = await evaluate(`(() => {
  const v = window.__v5;
  const r = v.minimapRenderer;
  const calls = [];
  const orig = r.render;
  r.render = function (s, c) {
    calls.push({
      main: s === v.scene,
      clipY: r.clippingPlanes.map((p) => p.normal.y),
      clipC: r.clippingPlanes.map((p) => p.constant),
    });
    return orig.call(this, s, c);
  };
  v.redrawMinimap();
  r.render = orig;
  return {
    calls,
    restore: {
      clipping: r.clippingPlanes.length,
      autoClear: r.autoClear,
      scissorTest: r.getScissorTest(),
    },
  };
})()`);
const radarPasses = drawPasses.calls.filter((c) => !c.main);
const mainPasses = drawPasses.calls.filter((c) => c.main);
check('每层先画底图再画主场景（共 4 趟）',
  radarPasses.length === 2 && mainPasses.length === 2 && drawPasses.calls.length === 4,
  JSON.stringify(drawPasses.calls));
check('两层底图都不带楼层裁切面',
  radarPasses.every((c) => c.clipY.length === 0), JSON.stringify(radarPasses));
check('主场景下层用「只留下层」的裁切面，上层用反向裁切面',
  mainPasses.length === 2
  && mainPasses[0].clipY.length === 1 && mainPasses[0].clipY[0] < 0
  && mainPasses[1].clipY.length === 1 && mainPasses[1].clipY[0] > 0,
  JSON.stringify(mainPasses));
check('小地图画完后裁切面 / autoClear / scissor 全部还原',
  drawPasses.restore.clipping === 0
  && drawPasses.restore.autoClear === true
  && drawPasses.restore.scissorTest === false,
  JSON.stringify(drawPasses.restore));

// ── 3. 放大成 2D 回放：仍是上下层并排，不是回到正方形 ───────────────────────
const clickAt = async (x, y) => {
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
};
const center = async () => evaluate(`(() => {
  const r = document.getElementById('minimap-container').getBoundingClientRect();
  return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
})()`);

const c0 = await center();
await clickAt(c0.x, c0.y);
await sleep(350);
const m1 = await mm();
const vp = await evaluate(`(() => {
  const v = document.getElementById('viewport').getBoundingClientRect();
  return { x: v.left, y: v.top, w: v.width, h: v.height };
})()`);
const box = await evaluate(`(() => {
  const r = document.getElementById('minimap-container').getBoundingClientRect();
  return { x: r.left, y: r.top, w: r.width, h: r.height };
})()`);
check('点一下进入放大态，仍保留双层 class',
  m1.expanded === true && m1.layered === true, JSON.stringify(m1));
check('放大态继续是宽矩形，比例 = 两层裁切之和',
  Math.abs(m1.size[0] / m1.size[1] - wantAspect) / wantAspect < 0.03,
  `${m1.size[0]}/${m1.size[1]} vs ${wantAspect.toFixed(4)}`);
check('放大态用 2D 档的固定标记（箭头 10 / 炸弹 5）',
  m1.glyph?.mode === '2d' && m1.glyph.arrow === 10 && m1.glyph.bomb === 5,
  JSON.stringify(m1.glyph));
check('放大态整个装进视口，没有横向溢出',
  box.x >= vp.x - 1 && box.y >= vp.y - 1
  && box.x + box.w <= vp.x + vp.w + 1 && box.y + box.h <= vp.y + vp.h + 1,
  JSON.stringify({ box, vp }));
check('放大态层名标签仍在（字号切换成 2D 档）',
  await evaluate(`[...document.querySelectorAll('.mm-floor-label')]
    .every((n) => getComputedStyle(n).display !== 'none')`));
const modeLabel = await evaluate(`(() => {
  const n = document.querySelector('.minimap-label');
  return {
    text: n?.textContent?.replace(/\\s+/g, ' ').trim() ?? '',
    visible: !!n && getComputedStyle(n).display !== 'none',
  };
})()`);
check('Nuke 放大态顶部仍显示「2D 回放」模式标签',
  modeLabel.visible && /2D/i.test(modeLabel.text), JSON.stringify(modeLabel));

// ── 4. 每层只收本层高度，且横向不越过分隔线 ──────────────────────────────────
// ── 3b. wheel zoom: only the pane under the pointer zooms; 2D glyphs stay fixed ──
const wheelAt = async (x, y, deltaY) => {
  await send('Input.dispatchMouseEvent', {
    type: 'mouseWheel', x, y, deltaX: 0, deltaY,
  });
};
const zoomLayout = await evaluate('window.__v5.minimap.zoom.lastLayout');
const upperPane = zoomLayout.panes.find((pane) => pane.id === 'upper');
const zoomOrigin = await evaluate(`(() => {
  const r = document.getElementById('minimap-overlay').getBoundingClientRect();
  return { x: r.left, y: r.top };
})()`);
const zx = Math.round(zoomOrigin.x + upperPane.cssX + upperPane.cssW * 0.5);
const zy = Math.round(zoomOrigin.y + zoomLayout.cssH * 0.45);
const scrollBeforeZoom = await evaluate('window.scrollY');
await wheelAt(zx, zy, -300);
await sleep(300);
const mZoom = await mm();
check('Nuke wheel zooms the upper pane under the pointer only',
  mZoom.zoom.layers.upper?.zoom > 1.05 && !mZoom.zoom.layers.lower,
  JSON.stringify(mZoom.zoom.layers));
check('Nuke wheel zoom leaves the lower-floor camera untouched',
  ['left', 'right', 'bottom', 'top'].every((key) => (
    Math.abs(mZoom.cameraBoxes.lower[key] - m1.cameraBoxes.lower[key]) < 1e-9
  )), JSON.stringify({ before: m1.cameraBoxes.lower, after: mZoom.cameraBoxes.lower }));
check('Nuke wheel zoom narrows the upper-floor camera box',
  (mZoom.cameraBoxes.upper.right - mZoom.cameraBoxes.upper.left)
    < (m1.cameraBoxes.upper.right - m1.cameraBoxes.upper.left) * 0.9,
  `${(m1.cameraBoxes.upper.right - m1.cameraBoxes.upper.left).toFixed(3)} -> `
  + `${(mZoom.cameraBoxes.upper.right - mZoom.cameraBoxes.upper.left).toFixed(3)}`);
check('Nuke wheel zoom keeps the 2D arrow / bomb CSS sizes',
  mZoom.glyph.mode === m1.glyph.mode
  && mZoom.glyph.arrow === m1.glyph.arrow
  && mZoom.glyph.bomb === m1.glyph.bomb,
  `${JSON.stringify(m1.glyph)} -> ${JSON.stringify(mZoom.glyph)}`);
check('Nuke wheel zoom does not scroll the page',
  Math.abs((await evaluate('window.scrollY')) - scrollBeforeZoom) <= 1,
  `${scrollBeforeZoom} -> ${await evaluate('window.scrollY')}`);
// Dragging on the zoomed upper pane pans that pane's camera without changing
// its framing size, the lower floor, or the fact that the 2D view is open.
const mmDrag = async (x, y, dx, dy) => {
  await send('Input.dispatchMouseEvent', {
    type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: 1,
  });
  await send('Input.dispatchMouseEvent', {
    type: 'mouseMoved', x: x + dx, y: y + dy, button: 'left', buttons: 1,
  });
  await sleep(200);
  await send('Input.dispatchMouseEvent', {
    type: 'mouseReleased', x: x + dx, y: y + dy, button: 'left', buttons: 0, clickCount: 1,
  });
  await sleep(200);
};
await mmDrag(zx, zy, -80, -30);
const mPanned = await mm();
const upperBefore = mZoom.cameraBoxes.upper;
const upperPanned = mPanned.cameraBoxes.upper;
const upperSpanBefore = upperBefore.right - upperBefore.left;
const upperSpanAfter = upperPanned.right - upperPanned.left;
check('Nuke zoomed upper pane can be dragged with the left button',
  (Math.abs((upperPanned.left + upperPanned.right) / 2
    - (upperBefore.left + upperBefore.right) / 2) > 0.05
    || Math.abs((upperPanned.top + upperPanned.bottom) / 2
      - (upperBefore.top + upperBefore.bottom) / 2) > 0.05)
  && Math.abs(upperSpanAfter - upperSpanBefore) < 1e-6,
  `${JSON.stringify(upperBefore)} -> ${JSON.stringify(upperPanned)}`);
check('Nuke drag leaves the lower-floor camera and zoom untouched',
  ['left', 'right', 'bottom', 'top'].every((key) => (
    Math.abs(mPanned.cameraBoxes.lower[key] - m1.cameraBoxes.lower[key]) < 1e-9
  )) && !mPanned.zoom.layers.lower
  && mPanned.expanded === true,
  JSON.stringify({ layers: mPanned.zoom.layers, expanded: mPanned.expanded }));
await wheelAt(zx, zy, 300);
await sleep(300);
const mZoomOut = await mm();
check('Nuke wheel-out restores both floors to their initial framing',
  !mZoomOut.zoom.layers.upper && !mZoomOut.zoom.layers.lower
  && ['left', 'right', 'bottom', 'top'].every((key) => (
    Math.abs(mZoomOut.cameraBoxes.upper[key] - m1.cameraBoxes.upper[key]) < 1e-6
  )), JSON.stringify(mZoomOut.zoom.layers));

const hits0 = m1.hits;
const players = await evaluate('window.__v5.players.map((p) => ({ alive: p.alive, z: p.z }))');
const overlay = await evaluate(`(() => {
  const r = document.getElementById('minimap-overlay').getBoundingClientRect();
  return { width: r.width, height: r.height };
})()`);
const separatorX = overlay.width * (radar.layers[0].aspect / wantAspect);
const wrongFloor = hits0.filter((h) => {
  const s = players[h.idx];
  if (!s || !s.alive) return true;
  const expected = s.z < radar.lowerBelowZ ? 'lower' : 'upper';
  return h.floor !== expected;
});
check('每个命中的 floor 都和该玩家的 z 一致（没有把上层人放到下层）',
  wrongFloor.length === 0, JSON.stringify(wrongFloor.slice(0, 3)));
const lowerHits = hits0.filter((h) => h.floor === 'lower');
const upperHits = hits0.filter((h) => h.floor === 'upper');
if (floorSample.found) {
  check('两层都有本层的可见标记',
    lowerHits.length > 0 && upperHits.length > 0,
    `lower=${lowerHits.length} upper=${upperHits.length} all=${hits0.length}`);
} else {
  skip('两层都有本层的可见标记', '当前回合没有上下层同时有人的采样点');
}
if (lowerHits.length && upperHits.length) {
  check('下层的命中都在左边 pane，上层都在右边 pane',
    lowerHits.every((h) => h.x < separatorX + 2)
    && upperHits.every((h) => h.x > separatorX - 2),
    `separator=${separatorX.toFixed(1)} lowerMax=${Math.max(...lowerHits.map((h) => h.x)).toFixed(1)}`
    + ` upperMin=${Math.min(...upperHits.map((h) => h.x)).toFixed(1)}`);
}

if (SHOT) {
  await shot(SHOT, await evaluate(`(() => {
    const r = document.getElementById('minimap-container').getBoundingClientRect();
    return { x: r.left, y: r.top, width: r.width, height: r.height };
  })()`));
}

// ── 5. 点下层箭头 = 选中他 + 收起地图（层名标签不抢点击） ──────────────────────
if (lowerHits.length) {
  const target = lowerHits[0];
  const origin = await evaluate(`(() => {
    const r = document.getElementById('minimap-overlay').getBoundingClientRect();
    return { x: r.left, y: r.top };
  })()`);
  const before = await evaluate('window.__v5.selectedPlayer');
  await clickAt(Math.round(origin.x + target.x), Math.round(origin.y + target.y));
  await sleep(400);
  const picked = await evaluate(`({
    sel: window.__v5.selectedPlayer,
    follow: window.__v5.cameraFollow.player,
    expanded: window.__v5.minimap.expanded,
    layered: window.__v5.minimap.layered,
    card: document.getElementById('player-card-${target.idx}')?.classList.contains('expanded') ?? false,
  })`);
  check('点下层箭头选中该玩家（即使有层名标签覆盖也不影响）',
    picked.sel === target.idx && picked.card,
    `before=${before} picked=${JSON.stringify(picked)}`);
  check('选中后 2D 视图收起，仍保持双层小地图',
    picked.expanded === false && picked.layered === true, JSON.stringify(picked));
} else {
  skip('点下层箭头', '当前帧下层没有存活的可见玩家');
}

// ── 6. 重新展开后 Esc 收起 ────────────────────────────────────────────────────
await clickAt(c0.x, c0.y);
await sleep(300);
const reopened = await evaluate('window.__v5.minimap.expanded');
if (reopened) {
  await send('Input.dispatchKeyEvent', {
    type: 'rawKeyDown', code: 'Escape', key: 'Escape', windowsVirtualKeyCode: 27, nativeVirtualKeyCode: 27,
  });
  await send('Input.dispatchKeyEvent', {
    type: 'keyUp', code: 'Escape', key: 'Escape', windowsVirtualKeyCode: 27, nativeVirtualKeyCode: 27,
  });
  await sleep(250);
  const m2 = await mm();
  check('Esc 收起后回到双层角落小地图',
    m2.expanded === false && m2.layered === true && m2.size[0] > m2.size[1],
    JSON.stringify(m2.size));
} else {
  skip('Esc 收起', '重新展开未成功（前一步选中后页面可能滚动了小地图）');
}

// ── 7. 窄窗口：下层 pane 不写名字，但箭头不能因此失去点击热区 ─────────────────
await send('Emulation.setDeviceMetricsOverride', {
  width: 600, height: 800, deviceScaleFactor: 1, mobile: false,
});
await sleep(400);
await evaluate('window.scrollTo(0, 0)');
await evaluate("document.getElementById('minimap-container').click()");
await sleep(350);
const mNarrow = await mm();
const narrowLower = mNarrow.hits.filter((h) => h.floor === 'lower');
const narrowLowerCss = mNarrow.size[0] * (radar.layers[0].aspect / wantAspect);
check('600px 视口放大后，下层 pane 窄于 120px（名字会隐藏）',
  mNarrow.expanded && narrowLowerCss < 120,
  `lowerPane=${narrowLowerCss.toFixed(1)} size=${JSON.stringify(mNarrow.size)}`);
if (narrowLower.length > 0) {
  check('下层不写名字时仍有本层箭头的点击热区',
    narrowLower.every((h) => Number.isFinite(h.x) && Number.isFinite(h.y)),
    `hits=${narrowLower.length}`);
} else {
  skip('下层不写名字时仍有本层箭头的点击热区', '当前帧下层没有存活玩家');
}
if (narrowLower.length) {
  const selectedNow = await evaluate('window.__v5.selectedPlayer');
  const target = narrowLower.find((h) => h.idx !== selectedNow) || narrowLower[0];
  const origin = await evaluate(`(() => {
    const r = document.getElementById('minimap-overlay').getBoundingClientRect();
    return { x: r.left, y: r.top };
  })()`);
  await clickAt(Math.round(origin.x + target.x), Math.round(origin.y + target.y));
  await sleep(400);
  const narrowPick = await evaluate(`({
    sel: window.__v5.selectedPlayer,
    expanded: window.__v5.minimap.expanded,
  })`);
  check('窄窗口点下层箭头仍能选中并收起（只有箭头、没有名字可点）',
    narrowPick.sel === target.idx && narrowPick.expanded === false,
    `target=${target.idx} picked=${JSON.stringify(narrowPick)}`);
}
await send('Emulation.clearDeviceMetricsOverride');

check('没有 JS 异常',
  runtimeErrors.length === 0, runtimeErrors.slice(0, 3).join(' | '));

console.log('');
if (SHOT && existsSync(SHOT)) console.log(`截图: ${SHOT}`);
if (SHOT && existsSync(SHOT.replace(/\.png$/i, '_small.png'))) {
  console.log(`截图: ${SHOT.replace(/\.png$/i, '_small.png')}`);
}
console.log(`${passed} passed, ${failed} failed${skipped ? `, ${skipped} skipped` : ''}`);
ws.close();
chrome.kill();
process.exit(failed === 0 ? 0 : 1);
