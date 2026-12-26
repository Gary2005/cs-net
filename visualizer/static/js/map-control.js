/**
 * 图权 s(v) 的 3D 层：同色的相邻体素合并成一张连续、封闭的半透明外壳。
 *
 * 只读 `/api/map-control/round/<idx>` 返回的 4Hz 位图，不在浏览器里算任何
 * 可见性。状态意义：
 *   CT + T → 绿色 / 仅 CT → 蓝色 / 仅 T → 黄色 / 空 → 完全不画（透明）。
 *
 * 以前每颗体素各画一个缩小的方块和一圈描边，相邻方块之间会露出空隙，
 * 平面上的描边也会被看成接缝。现在每个颜色类别都按当前状态重建外壳：
 *   - 只生成没有被同类体素挡住的边界面，共享的内部面完全不生成；
 *   - 相邻面都严格贴住体素边界，共享边 / 角点完全重合，不留 T 型拼缝；
 *   - 描边只留在整张外壳的轮廓 / 折角上，平面内部不画线。
 * 两个挨着的蓝色体素因此就是一个完整的长方体，没有缝、没有重叠面，
 * 也不会出现“一颗颗方块”的网格线。
 *
 * 透明块用 `depthTest:false`，所以它是“透视图层”：被墙挡住的地图里也看得见，
 * 配合地图的透视模式使用。这里只做渲染；DOM / 请求 / 播放头由 main.js 管。
 */

import * as THREE from 'three';
import { scene, SCALE } from './scene.js';

/** 固定顺序：0 = 仅 CT，1 = 仅 T，2 = CT + T。 */
export const MC_KINDS = ['ct', 't', 'both'];

const MC_STYLE = [
  { color: 0x55b7ff, fill: 0.15, edge: 0.50 },   // CT：蓝
  { color: 0xffd24a, fill: 0.15, edge: 0.52 },   // T：黄
  { color: 0x4de3a1, fill: 0.16, edge: 0.50 },   // 双方共有：绿
];

// 六邻域方向的下标：axis * 2 + (正方向 ? 1 : 0)。方向本身是游戏坐标的轴。
const NEIGHBOR_DIRS = [
  [-1, 0, 0], [1, 0, 0],
  [0, -1, 0], [0, 1, 0],
  [0, 0, -1], [0, 0, 1],
];

let group = null;
let data = null;
let objects = null;
let ctMask = 0;
let tMask = 0;
let stateFrames = null;
let lastStateIdx = -1;
let lastFilter = -1;
// 外壳网格上次真正重建时对应的状态 / 筛选。顶点染色模式只要 classes + counts，
// 不需要外壳时不重建网格（同一状态的笔画数量也照样正确）；切回外壳时再补。
let geometryStateIdx = -1;
let geometryFilter = -2;
let lastResult = null;
let lastRound = -1;

function tileKey(x, y, z) {
  return `${x},${y},${z}`;
}

function makeGroup() {
  if (group) return group;
  group = new THREE.Group();
  group.name = 'map-control-layer';
  group.visible = false;
  scene.add(group);
  return group;
}

function disposeObjects() {
  if (!objects) return;
  for (const m of objects.meshes) {
    group.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  }
  for (const l of objects.lines) {
    group.remove(l);
    l.geometry.dispose();
    l.material.dispose();
  }
  objects = null;
  lastStateIdx = -1;
  lastFilter = -1;
  geometryStateIdx = -1;
  geometryFilter = -2;
  lastResult = null;
}

/** 清掉上一场的网格（换回合 / 换比赛 / 关闭开关用）。 */
export function clearMapControlLayer() {
  if (objects) disposeObjects();
  data = null;
  stateFrames = null;
  ctMask = tMask = 0;
  lastRound = -1;
  if (group) group.visible = false;
}

/**
 * 安装一整个回合的图权数据。
 * @param {object} payload `/api/map-control/round/<idx>` 的 JSON
 */
export function setMapControlData(payload) {
  makeGroup();
  disposeObjects();

  const nTiles = Number(payload.n_tiles);
  const nStates = Number(payload.n_states);
  const tilesPayload = payload.tiles || [];
  const origin = (payload.origin_hu || [0, 0, 0]).map(Number);
  const cell = (payload.cell_size_hu || [128, 128, 128]).map(Number);
  if (!nTiles || !nStates || tilesPayload.length !== nTiles) {
    throw new Error('图权 payload 不完整');
  }

  // base64 → Uint16Array（numpy 端写成小端 <u2；和 x86 的 JS 端一致）。
  const bin = atob(payload.sv_b64 || '');
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const sv = new Uint16Array(bytes.buffer, bytes.byteOffset, nStates * nTiles);

  ctMask = 0;
  tMask = 0;
  for (let i = 0; i < (payload.teams || []).length; i++) {
    const team = String(payload.teams[i] || '').toUpperCase();
    if (team === 'CT') ctMask |= 1 << i;
    else if (team === 'T') tMask |= 1 << i;
  }

  // 体素坐标是整数网格的下标，先展开成 typed array，再把六个邻域的下标
  // 预先查好。重建网格时每个体素要查很多次邻居，避免反复拼字符串。
  const tiles = new Int32Array(nTiles * 3);
  for (let i = 0; i < nTiles; i++) {
    const t = tilesPayload[i];
    tiles[i * 3] = Number(t[0]);
    tiles[i * 3 + 1] = Number(t[1]);
    tiles[i * 3 + 2] = Number(t[2]);
  }
  const lookup = new Map();
  for (let i = 0; i < nTiles; i++) {
    lookup.set(tileKey(tiles[i * 3], tiles[i * 3 + 1], tiles[i * 3 + 2]), i);
  }
  const neighbors = new Int32Array(nTiles * 6).fill(-1);
  for (let i = 0; i < nTiles; i++) {
    const x = tiles[i * 3], y = tiles[i * 3 + 1], z = tiles[i * 3 + 2];
    for (let d = 0; d < 6; d++) {
      const dir = NEIGHBOR_DIRS[d];
      const hit = lookup.get(tileKey(x + dir[0], y + dir[1], z + dir[2]));
      if (hit !== undefined) neighbors[i * 6 + d] = hit;
    }
  }

  // 边界角点的 Three 世界坐标缓存。相邻体素共享同一个边界角点时坐标完全
  // 一样，这样合并出来的面不会因为浮点误差裂开。缓存跨帧复用。
  const cornerCache = new Map();

  const meshMaterials = [];
  const lineMaterials = [];
  const meshes = [];
  const lines = [];
  for (let k = 0; k < 3; k++) {
    const st = MC_STYLE[k];
    meshMaterials.push(new THREE.MeshBasicMaterial({
      color: st.color, transparent: true, opacity: st.fill,
      depthTest: false, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.NormalBlending,
    }));
    lineMaterials.push(new THREE.LineBasicMaterial({
      color: st.color, transparent: true, opacity: st.edge,
      depthTest: false, depthWrite: false,
    }));
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), meshMaterials[k]);
    mesh.name = `map-control-fill-${MC_KINDS[k]}`;
    mesh.frustumCulled = false;
    mesh.renderOrder = 940;
    group.add(mesh);
    meshes.push(mesh);

    const line = new THREE.LineSegments(new THREE.BufferGeometry(), lineMaterials[k]);
    line.name = `map-control-edge-${MC_KINDS[k]}`;
    line.frustumCulled = false;
    line.renderOrder = 945;
    group.add(line);
    lines.push(line);
  }

  data = { payload, sv, nTiles, nStates, tiles, neighbors, cornerCache, origin, cell };
  stateFrames = Int32Array.from(payload.sample_frames || []);
  objects = { meshes, lines, stats: [] };
  lastRound = Number(payload.round);
  lastStateIdx = -1;
  lastFilter = -1;
  lastResult = null;
  group.visible = false;
  return { nTiles, nStates, nFrames: Number(payload.n_frames || 0), round: lastRound };
}

function stateIndexForSample(sampleIdx) {
  if (!stateFrames || !stateFrames.length) return -1;
  let lo = 0;
  let hi = stateFrames.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (stateFrames[mid] <= sampleIdx) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo - 1);
}

/**
 * 为单个颜色类别建一整张外壳。
 *
 * cls[v] = 该体素在这个状态 / 筛选下的颜色类别（-1 表示不画）。
 * 返回的 positions / indices 是去掉内部面后的外壳网格，linePositions 是轮廓。
 */
function buildClassGeometry(k, cls, d) {
  const { nTiles, tiles, neighbors, cornerCache } = d;
  const positions = [];
  const indices = [];
  const linePositions = [];
  const linesSeen = new Map();
  let count = 0;

  function cornerWorld(p) {
    const key = tileKey(p[0], p[1], p[2]);
    let w = cornerCache.get(key);
    if (w) return w;
    w = [
      (d.origin[1] + p[1] * d.cell[1]) * SCALE,
      (d.origin[2] + p[2] * d.cell[2]) * SCALE,
      (d.origin[0] + p[0] * d.cell[0]) * SCALE,
    ];
    cornerCache.set(key, w);
    return w;
  }

  function addLine(a, b) {
    const ka = tileKey(a[0], a[1], a[2]);
    const kb = tileKey(b[0], b[1], b[2]);
    const key = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
    if (linesSeen.has(key)) return;
    linesSeen.set(key, [a, b]);
  }

  /** 该体素沿 dir 的边界面是否露在外面（对面没有同色体素）。 */
  function exposed(v, dir) {
    const n = neighbors[v * 6 + dir];
    return n < 0 || cls[n] !== k;
  }

  /** 同一平面上的邻居是否还有同方向的外露面（用于跳过平面内部描边）。 */
  function faceContinues(n, dir) {
    return n >= 0 && cls[n] === k && exposed(n, dir);
  }

  function addQuad(axis, uAxis, wAxis, plane, u0, u1, w0, w1) {
    const p00 = [0, 0, 0], p10 = [0, 0, 0], p11 = [0, 0, 0], p01 = [0, 0, 0];
    p00[axis] = p10[axis] = p11[axis] = p01[axis] = plane;
    p00[uAxis] = p01[uAxis] = u0; p10[uAxis] = p11[uAxis] = u1;
    p00[wAxis] = p10[wAxis] = w0; p01[wAxis] = p11[wAxis] = w1;
    const a = cornerWorld(p00), b = cornerWorld(p10);
    const c = cornerWorld(p11), d0 = cornerWorld(p01);
    const base = positions.length / 3;
    positions.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d0[0], d0[1], d0[2]);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  for (let v = 0; v < nTiles; v++) {
    if (cls[v] !== k) continue;
    count++;
    const x = tiles[v * 3], y = tiles[v * 3 + 1], z = tiles[v * 3 + 2];
    const lo = [x, y, z];
    const hi = [x + 1, y + 1, z + 1];
    for (let axis = 0; axis < 3; axis++) {
      const uAxis = (axis + 1) % 3;
      const wAxis = (axis + 2) % 3;
      for (let side = 0; side < 2; side++) {
        const dir = axis * 2 + side;
        if (!exposed(v, dir)) continue;
        const plane = side ? hi[axis] : lo[axis];
        const u0 = lo[uAxis], w0 = lo[wAxis];
        addQuad(axis, uAxis, wAxis, plane, u0, u0 + 1, w0, w0 + 1);

        const p00 = [0, 0, 0], p10 = [0, 0, 0], p11 = [0, 0, 0], p01 = [0, 0, 0];
        p00[axis] = p10[axis] = p11[axis] = p01[axis] = plane;
        p00[uAxis] = p01[uAxis] = lo[uAxis]; p10[uAxis] = p11[uAxis] = hi[uAxis];
        p00[wAxis] = p10[wAxis] = lo[wAxis]; p01[wAxis] = p11[wAxis] = hi[wAxis];

        // 每条边的外侧邻居若是同类的同一张平面，那就是平面的内部拼缝，
        // 不画线；否则是外壳的轮廓或折角，加入线段（全局去重，只画一次）。
        if (!faceContinues(neighbors[v * 6 + wAxis * 2], dir)) addLine(p00, p10);
        if (!faceContinues(neighbors[v * 6 + uAxis * 2 + 1], dir)) addLine(p10, p11);
        if (!faceContinues(neighbors[v * 6 + wAxis * 2 + 1], dir)) addLine(p11, p01);
        if (!faceContinues(neighbors[v * 6 + uAxis * 2], dir)) addLine(p01, p00);
      }
    }
  }

  // 同一条直的轮廓边会被相邻体素拆成多个单位线段，这里按方向合并成
  // 最长的一条，避免一条完整边被画成若干小段（CPU 侧也少画很多线）。
  const lineGroups = new Map();
  for (const [a, b] of linesSeen.values()) {
    let axis = 0;
    while (axis < 3 && a[axis] === b[axis]) axis++;
    if (axis === 3) continue;
    const f1 = (axis + 1) % 3, f2 = (axis + 2) % 3;
    const key = `${axis}|${a[f1]}|${a[f2]}`;
    let g = lineGroups.get(key);
    if (!g) {
      g = { axis, f1, f2, c1: a[f1], c2: a[f2], starts: new Set() };
      lineGroups.set(key, g);
    }
    g.starts.add(Math.min(a[axis], b[axis]));
  }
  for (const g of lineGroups.values()) {
    const starts = Array.from(g.starts).sort((a, b) => a - b);
    let runStart = starts[0], runEnd = starts[0] + 1;
    const emit = (from, to) => {
      const a = [0, 0, 0], b = [0, 0, 0];
      a[g.axis] = from; b[g.axis] = to;
      a[g.f1] = b[g.f1] = g.c1;
      a[g.f2] = b[g.f2] = g.c2;
      const wa = cornerWorld(a), wb = cornerWorld(b);
      linePositions.push(wa[0], wa[1], wa[2], wb[0], wb[1], wb[2]);
    };
    for (let i = 1; i < starts.length; i++) {
      if (starts[i] === runEnd) {
        runEnd = starts[i] + 1;
      } else {
        emit(runStart, runEnd);
        runStart = starts[i];
        runEnd = starts[i] + 1;
      }
    }
    emit(runStart, runEnd);
  }

  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    linePositions: new Float32Array(linePositions),
    count,
    triangles: indices.length / 3,
    lineSegments: linePositions.length / 6,
  };
}

function meshGeometry(bytes, index) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(bytes, 3));
  if (index.length) geom.setIndex(new THREE.BufferAttribute(index, 1));
  geom.computeBoundingSphere();
  return geom;
}

function lineGeometry(bytes) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(bytes, 3));
  if (bytes.length) geom.computeBoundingSphere();
  return geom;
}

/**
 * 按当前采样点更新外壳。播放头停在同一档上时是 O(1) 的 no-op。
 * @param {number} sampleIdx currentSampleIdx
 * @param {number} filter  -1 = 全部；否则只看 s(v) 里包含这个玩家下标的体素
 * @param {{geometry?: boolean}} [opts] geometry=false 只算 classes / counts，不重建外壳
 *   （顶点染色模式用；否则会因为隐藏着的外壳白做 18ms 的网格重建）。
 * @returns {{stateIndex:number, counts:number[], total:number, drawn:number, filter:number}|null}
 */
export function updateMapControlLayer(sampleIdx, filter = -1, opts = {}) {
  if (!data || !objects) return null;
  const st = stateIndexForSample(sampleIdx);
  const fl = Number.isInteger(filter) ? filter : -1;
  const wantGeometry = opts.geometry !== false;

  if (st !== lastStateIdx || fl !== lastFilter || !lastResult) {
    lastStateIdx = st;
    lastFilter = fl;
    const { sv, nTiles } = data;
    const counts = [0, 0, 0];
    const base = st * nTiles;
    const bit = fl >= 0 ? (1 << fl) : 0;
    // 给顶点染色模式查表用：-1=无色，0=仅 CT，1=仅 T，2=双方共有。
    const cls = new Int8Array(nTiles).fill(-1);
    for (let v = 0; v < nTiles; v++) {
      const mask = sv[base + v];
      if (!mask) continue;
      if (bit && !(mask & bit)) continue;
      const hasCT = (mask & ctMask) !== 0;
      const hasT = (mask & tMask) !== 0;
      let k;
      if (hasCT && hasT) k = 2;
      else if (hasCT) k = 0;
      else if (hasT) k = 1;
      else continue;
      cls[v] = k;
      counts[k]++;
    }
    const total = counts[0] + counts[1] + counts[2];
    lastResult = {
      stateIndex: st,
      counts,
      total,
      drawn: total,
      filter: fl,
      nTiles,
      sampleFrame: stateFrames[st],
      triangles: 0,
      lineSegments: 0,
      classes: cls,
    };
    geometryStateIdx = -1;
    geometryFilter = -2;
  }

  if (wantGeometry && (geometryStateIdx !== st || geometryFilter !== fl)) {
    const { meshes, lines, stats } = objects;
    const counts = lastResult.counts;
    const cls = lastResult.classes;
    let triangles = 0;
    let lineSegments = 0;
    for (let k = 0; k < 3; k++) {
      const built = buildClassGeometry(k, cls, data);
      const mesh = meshes[k];
      mesh.geometry.dispose();
      mesh.geometry = meshGeometry(built.positions, built.indices);
      mesh.visible = counts[k] > 0;
      const line = lines[k];
      line.geometry.dispose();
      line.geometry = lineGeometry(built.linePositions);
      line.visible = counts[k] > 0;
      triangles += built.triangles;
      lineSegments += built.lineSegments;
      stats[k] = {
        triangles: built.triangles,
        vertices: built.positions.length / 3,
        lineSegments: built.lineSegments,
      };
    }
    lastResult.triangles = triangles;
    lastResult.lineSegments = lineSegments;
    geometryStateIdx = st;
    geometryFilter = fl;
    group.visible = true;
  }
  return lastResult;
}

/** 开关关闭 / 切换时藏掉整层（不销毁数据，再打开立刻能画）。 */
export function setMapControlVisible(on) {
  if (group) group.visible = !!on && !!data;
}

/** 当前图权层画了什么（测试 / 调试用）。 */
export function mapControlDebug() {
  const empty = lastResult ? lastResult.nTiles - lastResult.total : null;
  return {
    loaded: !!data,
    round: lastRound,
    stateIndex: lastStateIdx,
    filter: lastFilter,
    counts: lastResult ? lastResult.counts.slice() : null,
    total: lastResult ? lastResult.total : 0,
    empty,
    nTiles: data ? data.nTiles : 0,
    nStates: data ? data.nStates : 0,
    nFrames: data ? Number(data.payload.n_frames || 0) : 0,
    objectCount: objects ? objects.meshes.length + objects.lines.length : 0,
    fills: lastResult ? lastResult.counts.slice() : [],
    triangles: lastResult ? lastResult.triangles : 0,
    lineSegments: lastResult ? lastResult.lineSegments : 0,
    geometry: objects ? objects.stats.map((s) => ({ ...s })) : [],
  };
}
