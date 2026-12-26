#!/usr/bin/env node
/**
 * test_map_control.mjs — 图权 s(v) 的 3D 层 / 右栏面板的浏览器测试（headless Chrome + CDP）。
 *
 * 先决条件：服务端已经给该 demo 的回合算过 `.obs/rNN.sv.npz`（导入或一键分析）。
 * 用法：
 *   node visualizer/tests/test_map_control.mjs http://127.0.0.1:5099 path/to/a.csz
 *
 * 核对的是“浏览器真的画了什么”，不是算法本身：
 *   * 打开「图权」→ 当前回合缓存被拉取、右栏出现图例/选手筛选
 *   * 三个类别（仅 CT 蓝 / 仅 T 黄 / 双方共有绿）的颜色、半透明度
 *   * 空集合不画：外壳覆盖的体素数 < 体素总数（N - 空）
 *   * 两个相邻同色体素合成一张封闭网格：没有内部面、内部描边或空隙
 *   * 跳到有双方共有的状态 → 颜色/数量切换；选某位选手 → 只剩含它的体素
 *   * 关闭开关 → 整层和面板藏掉，并还原自动打开的「透视地图」
 *   * 全程没有 JS 异常
 */

import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
].filter(Boolean);
const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const BASE = process.argv[2] || 'http://127.0.0.1:5099';
const CSZ = process.argv[3];
const SHOT = process.argv[4] || join(ROOT, '.build', 'map_control_test.png');
if (!CSZ) {
  console.error('用法: node visualizer/tests/test_map_control.mjs <server-url> <match.csz>');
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

function expected(payload, stateIndex, filter = -1) {
  const raw = Buffer.from(payload.sv_b64, 'base64');
  const sv = new Uint16Array(raw.buffer, raw.byteOffset, raw.length >> 1);
  let ct = 0; let t = 0;
  for (let i = 0; i < payload.teams.length; i++) {
    if (payload.teams[i] === 'CT') ct |= 1 << i;
    else if (payload.teams[i] === 'T') t |= 1 << i;
  }
  const counts = [0, 0, 0];
  const base = stateIndex * payload.n_tiles;
  const bit = filter >= 0 ? 1 << filter : 0;
  for (let v = 0; v < payload.n_tiles; v++) {
    const m = sv[base + v];
    if (!m || (bit && !(m & bit))) continue;
    const hc = !!(m & ct); const ht = !!(m & t);
    if (hc && ht) counts[2]++;
    else if (hc) counts[0]++;
    else if (ht) counts[1]++;
  }
  return counts;
}

// 建好当前会话（visualizer 的 /api/load 是异步任务）
const loadRes = await fetch(BASE + '/api/load', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: CSZ }),
});
const load = await loadRes.json();
if (loadRes.status !== 200 || !load.job_id) throw new Error(`无法加载 csz: ${JSON.stringify(load)}`);
for (let i = 0; i < 900; i++) {
  const st = await (await fetch(`${BASE}/api/load/status?job_id=${load.job_id}`)).json();
  if (st.state === 'done') break;
  if (st.state === 'error') throw new Error('解析失败: ' + st.error);
  await sleep(1000);
}
const summary = await (await fetch(BASE + '/api/session')).json();
check('会话已载入', !!summary.loaded);
const round0 = await (await fetch(BASE + '/api/map-control/round/0')).json();
check('回合 0 有图权缓存', !!round0.ok, JSON.stringify(round0).slice(0, 200));
if (!round0.ok) process.exit(1);

// 找一个“双方共有”最多的状态当第二次取样（不依赖某一张图的具体数值）
function bestMixed(payload) {
  const raw = Buffer.from(payload.sv_b64, 'base64');
  const sv = new Uint16Array(raw.buffer, raw.byteOffset, raw.length >> 1);
  let ct = 0; let t = 0;
  for (let i = 0; i < payload.teams.length; i++) {
    if (payload.teams[i] === 'CT') ct |= 1 << i;
    else if (payload.teams[i] === 'T') t |= 1 << i;
  }
  let bestI = 0; let bestN = -1;
  for (let k = 0; k < payload.n_states; k++) {
    let n = 0;
    for (let v = 0; v < payload.n_tiles; v++) {
      const m = sv[k * payload.n_tiles + v];
      if ((m & ct) && (m & t)) n++;
    }
    if (n > bestN) { bestN = n; bestI = k; }
  }
  return bestI;
}
const mixedState = bestMixed(round0);
const mixedFrame = round0.sample_frames[mixedState];

// ── Chrome + CDP ────────────────────────────────────────────────────────────
const PORT = 20000 + Math.floor(Math.random() * 20000);
const profile = mkdtempSync(join(tmpdir(), 'csmc-'));
const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--no-sandbox',
  '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--window-size=1440,1000', 'about:blank',
], { stdio: ['ignore', 'ignore', 'ignore'] });
let wsUrl = null;
for (let i = 0; i < 80 && !wsUrl; i++) {
  await sleep(250);
  try {
    const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    wsUrl = list.find((t) => t.type === 'page')?.webSocketDebuggerUrl;
  } catch { /* retry */ }
}
if (!wsUrl) throw new Error('Chrome CDP 不可用');
const ws = new WebSocket(wsUrl);
await new Promise((r) => { ws.onopen = r; });
let msgId = 0;
const pending = new Map();
const jsErrors = [];
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.method === 'Runtime.exceptionThrown') jsErrors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') jsErrors.push(m.params.args.map((a) => a.value || a.description).join(' '));
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
const send = (method, params = {}) => new Promise((res) => {
  const id = ++msgId; pending.set(id, res); ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.result?.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 600));
  return r.result?.result?.value;
};
await send('Runtime.enable');
await send('Page.enable');
await send('Page.navigate', { url: `${BASE}/replay` });
let ready = false;
for (let i = 0; i < 120 && !ready; i++) {
  await sleep(500);
  ready = await evaluate(`!!window.__v5 && !!document.getElementById('player-card-0') && !document.getElementById('app').classList.contains('hidden')`).catch(() => false);
}
check('回放页已起来', ready);
if (!ready) { chrome.kill(); process.exit(1); }
const xrayBefore = await evaluate(`document.getElementById('toggle-xray').checked`);
await sleep(3000);   // 让 OBJ / 地图 BVH 有空加载，截图才有地图背景
let mapReady = false;
for (let i = 0; i < 120 && !mapReady; i++) {
  mapReady = await evaluate(`(() => {
    const root=window.__v5.scene.getObjectByName('map-root'); let meshes=0;
    root?.traverse(o=>{if(o.isMesh) meshes++;});
    return meshes>0;
  })()`).catch(() => false);
  if (!mapReady) await sleep(500);
}
check('地图 OBJ 已加载（下面才能核对图权下的建筑可见度）', mapReady);

// The OBJ is a triangle soup from the game's world geometry. Some walls (notably
// the T-spawn boundary on Inferno) only have a face pointing away from the
// playable area. The old FrontSide material culled that face and made the wall
// look single-sided see-through. The map material must render both sides.
const mapSides = await evaluate(`(() => {
  const root=window.__v5.scene.getObjectByName('map-root');
  const meshes=[]; root?.traverse(o=>{if(o.isMesh) meshes.push(o);});
  return { n:meshes.length, sides:[...new Set(meshes.map(m=>m.material?.side))],
    types:[...new Set(meshes.map(m=>m.material?.type))] };
})()`);
check('地图常规材质双面渲染：背面不因默认 FrontSide 剔除而消失',
  mapSides.n > 0 && mapSides.sides.length === 1 && mapSides.sides[0] === 2,
  JSON.stringify(mapSides));

// ── 显示选项收口：底部一个「图层」入口，图权 / AI 三个开关在右栏 ──────────
const layers0 = await evaluate(`(() => {
  const p=document.getElementById('display-layers-panel');
  const inputs=[...p.querySelectorAll('input[type="checkbox"]')];
  return {
    hidden:p.classList.contains('hidden'),
    n:inputs.length, on:inputs.filter(i=>i.checked).length,
    count:document.getElementById('display-layers-count').textContent,
    total:document.getElementById('display-layers-total').textContent,
    inRight:['toggle-map-control','toggle-ai-spatial','toggle-ai-duel'].every(id=>document.getElementById(id).closest('#right-panel')),
    notInPanel:['toggle-map-control','toggle-ai-spatial','toggle-ai-duel'].every(id=>!p.contains(document.getElementById(id))),
    groups:[...p.querySelectorAll('[data-layer-group-count]')].map(x=>x.textContent),
  };
})()`);
check('底部 23 个开关收口成 20 个图层 + 右栏 3 个分析开关',
  layers0.hidden && layers0.n === 20 && layers0.on === 15 && layers0.count === '15'
    && layers0.total === '15 / 20 已显示' && layers0.inRight && layers0.notInPanel,
  JSON.stringify(layers0));
check('三组的开启数一开始是 7/7、7/8、1/5', JSON.stringify(layers0.groups) === JSON.stringify(['7 / 7','7 / 8','1 / 5']), JSON.stringify(layers0.groups));

await evaluate(`document.getElementById('btn-display-layers').click()`);
await sleep(120);
const layersOpen = await evaluate(`(() => {
  const p=document.getElementById('display-layers-panel');
  return { hidden:p.classList.contains('hidden'), expanded:document.getElementById('btn-display-layers').getAttribute('aria-expanded'), focus:document.activeElement?.id };
})()`);
check('点「图层」打开面板，并让焦点进到第一个开关',
  !layersOpen.hidden && layersOpen.expanded === 'true' && layersOpen.focus === 'toggle-trails', JSON.stringify(layersOpen));

await evaluate(`document.getElementById('toggle-trails').closest('label').click()`);
await sleep(120);
const trailsOff = await evaluate(`(() => ({
  checked:document.getElementById('toggle-trails').checked,
  count:document.getElementById('display-layers-count').textContent,
  total:document.getElementById('display-layers-total').textContent,
  group:document.querySelector('[data-layer-group="players"] [data-layer-group-count]').textContent,
  on:getComputedStyle(document.querySelector('#toggle-trails ~ .dl-eye .dl-eye-on')).display,
  off:getComputedStyle(document.querySelector('#toggle-trails ~ .dl-eye .dl-eye-off')).display,
}))()`);
check('点整行可关掉轨迹：计数、组头、眼睛图标跟着变',
  !trailsOff.checked && trailsOff.count === '14' && trailsOff.total === '14 / 20 已显示'
    && trailsOff.group === '6 / 7' && trailsOff.on === 'none' && trailsOff.off === 'block',
  JSON.stringify(trailsOff));
await evaluate(`document.getElementById('btn-display-layers-reset').click()`);
await sleep(120);
const layersReset = await evaluate(`({checked:document.getElementById('toggle-trails').checked,count:document.getElementById('display-layers-count').textContent})`);
check('「恢复默认」把图层状态和计数一起还原', layersReset.checked && layersReset.count === '15', JSON.stringify(layersReset));

await evaluate(`document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',code:'Escape',bubbles:true}))`);
await sleep(120);
const layersEsc = await evaluate(`({hidden:document.getElementById('display-layers-panel').classList.contains('hidden'),expanded:document.getElementById('btn-display-layers').getAttribute('aria-expanded'),focus:document.activeElement?.id})`);
check('Esc 收起面板并把焦点还给「图层」键',
  layersEsc.hidden && layersEsc.expanded === 'false' && layersEsc.focus === 'btn-display-layers', JSON.stringify(layersEsc));
await evaluate(`document.getElementById('btn-display-layers').click()`);
await sleep(100);
await evaluate(`document.body.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true}))`);
await sleep(100);
check('点面板外面也收起',
  await evaluate(`document.getElementById('display-layers-panel').classList.contains('hidden')`));

// 真正点开开关（走 change 事件）
await evaluate(`(() => { const el=document.getElementById('toggle-map-control'); el.checked=true; el.dispatchEvent(new Event('change')); })()`);
let mc = null;
for (let i = 0; i < 60; i++) {
  await sleep(500);
  mc = await evaluate('window.__v5.mapControl').catch(() => null);
  if (mc && mc.loaded) break;
}
check('勾上「图权」后载入当前回合的缓存', !!mc?.loaded && mc.loadedFor === 0, JSON.stringify(mc));
check('空 s(v) 不画：外壳覆盖体素数 = 有控制的体素数', mc?.fills?.reduce((a, b) => a + b, 0) === mc?.total, JSON.stringify(mc?.fills));
check('三类计数和原始 sv 逐体素重算一致',
  JSON.stringify(mc?.counts) === JSON.stringify(expected(round0, 0)),
  `${JSON.stringify(mc?.counts)} vs ${JSON.stringify(expected(round0, 0))}`);
check('自动开启了半透明地图透视', (await evaluate(`document.getElementById('toggle-xray').checked`)) === true);
check('图权自动开透视地图后，「图层」计数同步变为 16（不是停在旧值 15）',
  (await evaluate(`document.getElementById('display-layers-count').textContent`)) === '16'
  && (await evaluate(`document.getElementById('display-layers-total').textContent`)) === '16 / 20 已显示');
const mapXray = await evaluate(`(() => {
  const root=window.__v5.scene.getObjectByName('map-root');
  const meshes=[]; root.traverse(o=>{if(o.isMesh) meshes.push(o);});
  const mats=new Set(meshes.map(m=>m.material));
  const mat=mats.values().next().value;
  return { meshes:meshes.length, withVertexColors:meshes.filter(m=>m.geometry.getAttribute('color')).length,
    materials:mats.size, type:mat?.type, opacity:mat?.opacity, transparent:mat?.transparent,
    vertexColors:mat?.vertexColors, color:mat?.color?.getHexString(), side:mat?.side };
})()`);
check('图权模式下建筑仍看得出形状：保留顶点色明暗、透明度从 15% 提到 30%',
  mapXray.meshes > 0 && mapXray.withVertexColors === mapXray.meshes && mapXray.materials === 1
  && mapXray.type === 'MeshBasicMaterial' && mapXray.transparent === true
  && mapXray.vertexColors === true && mapXray.color === 'ffffff'
  && mapXray.opacity >= 0.28 && mapXray.opacity <= 0.4 && mapXray.side === 2,
  JSON.stringify(mapXray));
const layer = await evaluate(`(() => {
  const g=window.__v5.scene.getObjectByName('map-control-layer');
  const meshes=g.children.filter(c=>c.isMesh);
  const lines=g.children.filter(c=>c.isLineSegments);
  return { visible:g.visible, isMesh:meshes.every(c=>c.isMesh),
    colors:meshes.map(c=>c.material.color.getHexString()),
    opacities:meshes.map(c=>c.material.opacity),
    meshes:meshes.length, lines:lines.length,
    filled:meshes.filter(c=>c.geometry.index && c.geometry.index.count>0).length };
})()`);
check('3D 层是合并后的半透明表面网格 + 轮廓线',
  layer.visible && layer.isMesh && layer.meshes === 3 && layer.lines === 3 && layer.filled > 0, JSON.stringify(layer));
check('颜色：仅 CT 蓝 / 仅 T 黄 / 共有绿', JSON.stringify(layer.colors) === JSON.stringify(['55b7ff', 'ffd24a', '4de3a1']), JSON.stringify(layer.colors));
check('填充是半透明', layer.opacities.every((v) => v > 0 && v < 1), JSON.stringify(layer.opacities));
check('右栏图例的数字和网格覆盖的体素数一致',
  Number(await evaluate(`document.getElementById('mc-count-ct').textContent`)) === mc.counts[0]
  && Number(await evaluate(`document.getElementById('mc-count-t').textContent`)) === mc.counts[1]
  && Number(await evaluate(`document.getElementById('mc-count-both').textContent`)) === mc.counts[2]);
const shells = await evaluate(`(() => {
  const g=window.__v5.scene.getObjectByName('map-control-layer');
  return g.children.filter(c=>c.isMesh && c.visible && c.geometry.index).map(mesh=>{
    const p=mesh.geometry.getAttribute('position').array;
    const ix=mesh.geometry.index.array;
    const key=(x,y,z)=>Math.round(x*100000)+','+Math.round(y*100000)+','+Math.round(z*100000);
    const edges=new Map();
    for(let i=0;i<ix.length;i+=3){
      const ids=[ix[i],ix[i+1],ix[i+2]];
      for(let e=0;e<3;e++){
        const a=ids[e]*3,b=ids[(e+1)%3]*3;
        const ka=key(p[a],p[a+1],p[a+2]),kb=key(p[b],p[b+1],p[b+2]);
        const ek=ka<kb?ka+'|'+kb:kb+'|'+ka;
        edges.set(ek,(edges.get(ek)||0)+1);
      }
    }
    let rim=0; for(const n of edges.values()) if(n===1) rim++;
    return {name:mesh.name,triangles:ix.length/3,rim};
  });
})()`);
check('实际回合的三类外壳都没有破洞（不存在只属于一个面的边）',
  shells.length > 0 && shells.every(s=>s.rim===0), JSON.stringify(shells));

// 跳到双方共有最多的状态，核对绿块确实画出来了
const beforeShot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(SHOT, Buffer.from(beforeShot.result.data, 'base64'));
await evaluate(`window.__v5.seekSample(${mixedFrame})`);
await sleep(250);
const mc2 = await evaluate('window.__v5.mapControl');
const exp2 = expected(round0, mixedState);
check('跳到双方共有的检查点', mc2?.stateIndex === mixedState, `${mc2?.stateIndex} vs ${mixedState}`);
check('双方共有的体素被画出来（绿色）', exp2[2] > 0 && mc2.counts[2] === exp2[2], `${JSON.stringify(mc2?.counts)} vs ${JSON.stringify(exp2)}`);
check('状态切换后三类计数一致', JSON.stringify(mc2?.counts) === JSON.stringify(exp2));

// 真正点一个选手芯片：找到该状态含此人最多的那一位
let bestP = 0; let bestPn = -1;
{
  const raw = Buffer.from(round0.sv_b64, 'base64');
  const sv = new Uint16Array(raw.buffer, raw.byteOffset, raw.length >> 1);
  const base = mixedState * round0.n_tiles;
  for (let p = 0; p < round0.teams.length; p++) {
    let n = 0;
    for (let v = 0; v < round0.n_tiles; v++) if (sv[base + v] & (1 << p)) n++;
    if (n > bestPn) { bestPn = n; bestP = p; }
  }
}
await evaluate(`document.querySelector('#mc-players [data-mc-player="${bestP}"]').click()`);
await sleep(100);
const mc3 = await evaluate('window.__v5.mapControl');
check('点选手芯片 → 只画 s(v) 包含他的体素',
  JSON.stringify(mc3.counts) === JSON.stringify(expected(round0, mixedState, bestP)),
  JSON.stringify(mc3.counts));
check('选手筛选被高亮成 active', await evaluate(`document.querySelector('#mc-players [data-mc-player="${bestP}"]').classList.contains('active')`));
const afterShot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(SHOT.replace(/\.png$/, '_filter.png'), Buffer.from(afterShot.result.data, 'base64'));

// 换回合：旧层先清掉，新回合的缓存异步加载；选手筛选保留。
const round1 = await (await fetch(BASE + '/api/map-control/round/1')).json();
check('回合 1 也有图权缓存', !!round1.ok);
await evaluate(`document.querySelectorAll('#round-grid .round-btn')[1].click()`);
let mc4 = null;
for (let i = 0; i < 60; i++) {
  await sleep(500);
  mc4 = await evaluate('window.__v5.mapControl').catch(() => null);
  if (mc4?.loadedFor === 1) break;
}
check('换回合后载入新的图权缓存', mc4?.loadedFor === 1 && mc4?.round === 1, JSON.stringify({ loadedFor: mc4?.loadedFor, round: mc4?.round }));
check('换回合后筛选仍只画该选手的体素',
  JSON.stringify(mc4?.counts) === JSON.stringify(expected(round1, mc4.stateIndex, bestP)),
  JSON.stringify(mc4?.counts));

// 用两个相邻的蓝色体素做接缝回归：外壳应是单个 2×1×1 长方体。
// 10 个外露面（20 个三角形）而不是两颗方块的 12 个面，12 条外轮廓边；
// 每条三角形边恰好被两个面共享（封闭、没有缺口，也没有内部共享面 / 平面拼缝）。
const seam = await evaluate(`(async () => {
  const mod = await import('/static/js/map-control.js');
  const payload = { ok:true, round:77, n_tiles:2, n_states:1, n_frames:1, rate_hz:4,
    sample_frames:[0], sample_seconds:[0], teams:['CT'],
    players:[{name:'A'}], tiles:[[0,0,0],[1,0,0]], origin_hu:[0,0,0],
    cell_size_hu:[128,128,128], sv_b64:btoa(String.fromCharCode(1,0,1,0)) };
  mod.setMapControlData(payload);
  const result = mod.updateMapControlLayer(0, -1);
  const g = window.__v5.scene.getObjectByName('map-control-layer');
  const mesh = g.children.find(c=>c.name==='map-control-fill-ct');
  const line = g.children.find(c=>c.name==='map-control-edge-ct');
  const p = mesh.geometry.getAttribute('position').array;
  const ix = mesh.geometry.index.array;
  const lp = line.geometry.getAttribute('position').array;
  const key = (x,y,z) => Math.round(x*100000)+','+Math.round(y*100000)+','+Math.round(z*100000);
  const lo=[Infinity,Infinity,Infinity], hi=[-Infinity,-Infinity,-Infinity];
  for (let i=0;i<p.length;i+=3) for (let a=0;a<3;a++) {
    const v=p[i+a]; if(v<lo[a])lo[a]=v; if(v>hi[a])hi[a]=v;
  }
  const edges = new Map();
  for (let i=0;i<ix.length;i+=3) {
    const ids=[ix[i],ix[i+1],ix[i+2]];
    for (let e=0;e<3;e++) {
      const a=ids[e]*3, b=ids[(e+1)%3]*3;
      const ka=key(p[a],p[a+1],p[a+2]), kb=key(p[b],p[b+1],p[b+2]);
      const ek=ka<kb?ka+'|'+kb:kb+'|'+ka;
      edges.set(ek,(edges.get(ek)||0)+1);
    }
  }
  let twice=0, other=0;
  for (const n of edges.values()) { if(n===2)twice++; else other++; }
  return { counts:result.counts, triangles:ix.length/3, lineSegments:lp.length/6,
    distinctEdges:edges.size, twice, other,
    dims:[hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]].map(v=>Math.round(v*10000)/10000) };
})()`);
check('相邻同色体素合并：2×1×1 只有一个外壳（20 个三角形，无内部面）',
  JSON.stringify(seam.counts) === '[2,0,0]' && seam.triangles === 20, JSON.stringify(seam));
check('相邻同色体素之间无空隙：外壳尺寸是完整的两个格子',
  Math.abs(seam.dims[0] - 3.2512) < 0.001
  && Math.abs(seam.dims[1] - 3.2512) < 0.001
  && Math.abs(seam.dims[2] - 6.5024) < 0.001, JSON.stringify(seam.dims));
check('合并后的外壳封闭无缝：每条边恰好两个面共享',
  seam.twice === seam.distinctEdges && seam.other === 0, JSON.stringify(seam));
check('描边只留外轮廓：12 条边而不是每颗体素的 24 条', seam.lineSegments === 12, JSON.stringify(seam));

// 合成 payload 只用于上面的几何检查，恢复真实回合并继续做开关检查。
await evaluate('window.__v5.ensureMapControl(true)');
let restored = null;
for (let i=0; i<60; i++) {
  await sleep(250);
  restored = await evaluate('window.__v5.mapControl').catch(() => null);
  if (restored?.loadedFor === 1 && restored?.round === 1 && restored?.loadingFor === -1) break;
}
check('接缝回归后恢复真实回合图层', restored?.round === 1 && restored?.triangles > 0,
  JSON.stringify({ round: restored?.round, triangles: restored?.triangles }));

// ── 第二种显示方式：顶点染色（GPU 顶点查表）──────────────────────────────
let vbase = await evaluate('window.__v5.mapControl');
for (let i=0; i<80 && !vbase?.vertex?.loaded; i++) {
  await sleep(250);
  vbase = await evaluate('window.__v5.mapControl');
}
check('顶点归属 NPZ 已随图权读入，默认仍是体素外壳',
  vbase?.vertex?.loaded === true && vbase.vertex.map === round1.map
  && vbase.vertex.nVertices > 0 && vbase.mode === 'shell');
await evaluate(`document.querySelector('#mc-modes [data-mc-mode="vertex"]').click()`);
let vv = null;
for (let i=0; i<40; i++) {
  await sleep(100);
  vv = await evaluate('window.__v5.mapControl');
  if (vv?.mode === 'vertex' && vv?.vertex?.enabled && vv?.vertex?.boundMeshes > 0) break;
}
check('点「顶点染色」：切到顶点着色，并挂上当前地图的顶点属性',
  vv?.mode === 'vertex' && vv.vertex.enabled === true && vv.vertex.boundMeshes === 1,
  JSON.stringify({mode: vv?.mode, vertex: vv?.vertex}));
const vOpaque = await evaluate(`(() => {
  let m=null; window.__v5.scene.getObjectByName('map-root')?.traverse(o=>{if(o.isMesh&&!m)m=o;});
  return { xray:document.getElementById('toggle-xray').checked,
    type:m?.material?.type, transparent:m?.material?.transparent, opacity:m?.material?.opacity };
})()`);
check('顶点染色自动取消原来的透视地图，建筑恢复不透明',
  vOpaque.xray === false && vOpaque.type === 'MeshStandardMaterial'
  && vOpaque.transparent === false && vOpaque.opacity === 1, JSON.stringify(vOpaque));
check('顶点染色读取的是刚查到的真实体素编号',
  vv?.vertex?.nVertices > 0 && vv?.vertex?.nVertices === vbase.vertex.nVertices
  && vv?.vertex?.nTiles === round1.n_tiles
  && vv?.vertex?.paletteCounts?.length === 3
  && JSON.stringify(vv.vertex.paletteCounts) === JSON.stringify(vv.counts),
  JSON.stringify(vv?.vertex));
const vgeom = await evaluate(`(() => {
  const root=window.__v5.scene.getObjectByName('map-root');
  const meshes=[]; root.traverse(o=>{if(o.isMesh) meshes.push(o);});
  const mesh=meshes[0];
  const a=mesh.geometry.getAttribute('mcTileId');
  const p=mesh.geometry.getAttribute('position').array;
  const tiles=${JSON.stringify(round0.tiles)};
  const origin=${JSON.stringify(round0.origin_hu)};
  const cell=${JSON.stringify(round0.cell_size_hu)};
  const lookup=new Map();
  for(let i=0;i<tiles.length;i++) lookup.set(tiles[i][0]+','+tiles[i][1]+','+tiles[i][2],i);
  let bad=0, checked=0, hit=0;
  for(let i=0;i<p.length/3;i+=997){
    const i3=i*3;
    const tx=Math.floor((p[i3+2]/0.0254-origin[0])/cell[0]);
    const ty=Math.floor((p[i3]/0.0254-origin[1])/cell[1]);
    const tz=Math.floor((p[i3+1]/0.0254-origin[2])/cell[2]);
    const got=lookup.get(tx+','+ty+','+tz);
    const want=got===undefined?65535:got;
    if(a.array[i]!==want) bad++;
    if(want!==65535) hit++;
    checked++;
  }
  const o=mesh.userData._origMat;
  return {count:a?.count,itemSize:a?.itemSize,kind:a?.array?.constructor?.name,
    bad,checked,hit,
    mats:[mesh.material,o].filter(Boolean).map(m=>({type:m.type,key:m.customProgramCacheKey?.()}))};
})()`);
check('顶点属性 Uint16，按浏览器 position 的顺序逐点对上了可行走体素（抽样）',
  vgeom.count === vv.vertex.nVertices && vgeom.itemSize === 1 && vgeom.kind === 'Uint16Array'
  && vgeom.bad === 0 && vgeom.checked > 9000 && vgeom.hit > 0,
  JSON.stringify(vgeom));
check('正常地图材质与透视地图材质都挂上了顶点查色 shader',
  vgeom.mats.length === 2 && vgeom.mats.every(m=>m.key === 'csnet-map-control-vertex-v1'),
  JSON.stringify(vgeom.mats));
check('切到顶点染色后外壳隐身，只留 GPU 顶点色图层',
  (await evaluate(`window.__v5.scene.getObjectByName('map-control-layer').visible`)) === false
  && (await evaluate(`document.querySelector('#mc-modes [data-mc-mode="vertex"]').getAttribute('aria-pressed')`)) === 'true');

// 选手筛选 / 4Hz 状态切换都要让调色板跟着变，且和外壳计数完全一致。
await evaluate('window.__v5.setMapControlFilter(-1)');
await sleep(120);
const vAll = await evaluate('window.__v5.mapControl');
check('顶点染色也会跟随选手筛选 / 时间：调色板三类计数等于当前状态',
  vAll?.vertex?.enabled && vAll.vertex.coloredTiles === vAll.counts.reduce((a,b)=>a+b,0)
  && JSON.stringify(vAll.vertex.paletteCounts) === JSON.stringify(vAll.counts),
  JSON.stringify({counts:vAll?.counts, vertex:vAll?.vertex}));
await evaluate(`window.__v5.seekSample(${round1.sample_frames[round1.sample_frames.length-1]})`);
await sleep(150);
const vLast = await evaluate('window.__v5.mapControl');
check('顶点染色跟随 4Hz 检查点切换，且不重建隐藏的外壳网格', vLast.stateIndex === round1.n_states - 1
  && vLast.vertex.stateIndex === vLast.stateIndex
  && JSON.stringify(vLast.vertex.paletteCounts) === JSON.stringify(vLast.counts)
  && vLast.triangles === 0 && vLast.lineSegments === 0,
  JSON.stringify({triangles: vLast.triangles, lines: vLast.lineSegments, v: vLast.vertex}));
const vertexShot = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(SHOT.replace(/\.png$/, '_vertex.png'), Buffer.from(vertexShot.result.data, 'base64'));

// 切回第一种方法，外壳重新出现，顶点色层关掉。
await evaluate(`document.querySelector('#mc-modes [data-mc-mode="shell"]').click()`);
await sleep(100);
const vBack = await evaluate('window.__v5.mapControl');
check('切回体素外壳：外壳恢复显示，顶点染色关闭',
  vBack?.mode === 'shell' && vBack.vertex.enabled === false && vBack.triangles > 0
  && (await evaluate(`window.__v5.scene.getObjectByName('map-control-layer').visible`)) === true
  && (await evaluate(`document.getElementById('toggle-xray').checked`)) === true,
  JSON.stringify({mode: vBack?.mode, vertex: vBack?.vertex}));

// 关掉开关：整层 / 面板藏掉 + 自动透视还原
await evaluate(`(() => { const el=document.getElementById('toggle-map-control'); el.checked=false; el.dispatchEvent(new Event('change')); })()`);
await sleep(150);
const off = await evaluate(`({ panelHidden:document.getElementById('map-control-panel').classList.contains('hidden'), visible:window.__v5.scene.getObjectByName('map-control-layer').visible, xray:document.getElementById('toggle-xray').checked, enabled:window.__v5.mapControl.enabled, vertexEnabled:window.__v5.mapControl.vertex.enabled })`);
check('关掉图权：图层和面板都隐藏', off.panelHidden && !off.visible && !off.enabled && !off.vertexEnabled, JSON.stringify(off));
check('关掉图权：自动开的透视地图也还原', off.xray === xrayBefore, `${off.xray} vs ${xrayBefore}`);
check('关掉图权后「图层」计数也跟着回到 15',
  (await evaluate(`document.getElementById('display-layers-count').textContent`)) === layers0.count);
check('全程无 JS 异常', jsErrors.length === 0, JSON.stringify(jsErrors).slice(0, 500));

console.log(`\n${passed} passed, ${failed} failed`);
console.log('screenshot:', SHOT);
chrome.kill();
process.exit(failed ? 1 : 0);
