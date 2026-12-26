/**
 * 图权 s(v) 的第二种显示方式：地图顶点染色。
 *
 * 每个地图顶点在预处理阶段存了所在可行走体素的编号（`mcTileId`）。
 * 每个 4Hz 检查点 / 选手筛选变化时，只把 1189 个体素的三类颜色写进一张
 * 很小的 DataTexture，顶点着色器拿 `mcTileId` 查它，再和原地图的顶点色混合：
 *
 *   vColor = mix(原地图色, 体素色, 是否被染色)
 *
 * 三角形内部的渐变由 GPU 光栅器自动完成（就是顶点色插值）；CPU 不遍历
 * 990 万个顶点，也不上传 118MB 的 color 属性。
 */

import * as THREE from 'three';
import { scene } from './scene.js';

/** 和 `map-control.js::MC_STYLE` 的顺序一致：0=仅 CT，1=仅 T，2=双方共有。 */
const VERTEX_COLORS = [0x55b7ff, 0xffd24a, 0x4de3a1].map((hex) => {
  const c = new THREE.Color(hex);
  return [c.r, c.g, c.b];
});

const SENTINEL = 0xffff;
const ATTR = 'mcTileId';
const SHADER_KEY = 'csnet-map-control-vertex-v1';

let tileIds = null;
let mapName = '';
let nTiles = 0;
let palette = null;
let paletteTexture = null;
let enabled = false;
let boundMeshes = 0;
let lastState = -1;
let lastFilter = -2;
let lastClasses = null;
let lastColoredTiles = 0;
let lastPaletteCounts = [0, 0, 0];
let lastUpdateMs = 0;
let patchedMaterialCount = 0;
let patched = new WeakSet();

// 所有被补丁过的材质共享这几个 uniform 对象。切状态 / 切显示方式只要改 value，
// 不需要重新编译 shader，也不用替换材质。
const uniforms = {
  uMcPalette: { value: null },
  uMcPaletteSize: { value: 1 },
  uMcEnabled: { value: 0 },
};

function mapMeshes() {
  const root = scene.getObjectByName('map-root');
  const out = [];
  if (root) root.traverse((o) => { if (o.isMesh) out.push(o); });
  return out;
}

function patchMaterial(mat) {
  if (!mat || mat.isLineBasicMaterial || patched.has(mat)) return;
  patched.add(mat);
  patchedMaterialCount++;

  const oldCompile = mat.onBeforeCompile;
  mat.onBeforeCompile = function patchedBeforeCompile(shader, renderer) {
    if (oldCompile) oldCompile.call(this, shader, renderer);
    shader.uniforms.uMcPalette = uniforms.uMcPalette;
    shader.uniforms.uMcPaletteSize = uniforms.uMcPaletteSize;
    shader.uniforms.uMcEnabled = uniforms.uMcEnabled;

    shader.vertexShader = shader.vertexShader
      .replace(
        'void main() {',
        `attribute float mcTileId;
uniform sampler2D uMcPalette;
uniform float uMcPaletteSize;
uniform float uMcEnabled;

void main() {`,
      )
      .replace(
        '#include <color_vertex>',
        `#include <color_vertex>
#ifdef USE_COLOR
  // 65535（没落在任何可行走体素内）永远不参与混合；clamp 只为了防止采样越界。
  float mcValid = 1.0 - step(uMcPaletteSize - 0.5, mcTileId);
  vec2 mcUv = vec2(clamp((mcTileId + 0.5) / uMcPaletteSize, 0.0, 1.0), 0.5);
  vec4 mcTint = texture2D(uMcPalette, mcUv);
  vColor = mix(vColor, mcTint.rgb, mcTint.a * mcValid * uMcEnabled);
#endif`,
      );
  };
  mat.customProgramCacheKey = () => SHADER_KEY;
  mat.needsUpdate = true;
}

function removeTileAttribute(mesh) {
  if (mesh.geometry && mesh.geometry.getAttribute(ATTR)) {
    mesh.geometry.deleteAttribute(ATTR);
  }
}

/**
 * 把当前预处理的 tile id 挂到地图几何上，并保证正常地图材质和透视地图材质
 * 都带顶点查色 shader。地图还没加载完时会返回 0，下一帧再试。
 */
function bindGeometry() {
  let matched = 0;
  if (!tileIds) { boundMeshes = 0; return 0; }
  for (const mesh of mapMeshes()) {
    const pos = mesh.geometry && mesh.geometry.getAttribute('position');
    if (!pos || pos.count !== tileIds.length) continue;
    const old = mesh.geometry.getAttribute(ATTR);
    if (!old || old.array !== tileIds) {
      mesh.geometry.setAttribute(ATTR, new THREE.BufferAttribute(tileIds, 1, false));
    }
    patchMaterial(mesh.material);
    if (mesh.userData && mesh.userData._origMat) patchMaterial(mesh.userData._origMat);
    matched++;
  }
  boundMeshes = matched;
  return matched;
}

function ensurePaletteTexture(size) {
  if (paletteTexture && nTiles === size) return;
  if (paletteTexture) paletteTexture.dispose();
  nTiles = size;
  palette = new Float32Array(nTiles * 4);
  paletteTexture = new THREE.DataTexture(palette, nTiles, 1, THREE.RGBAFormat, THREE.FloatType);
  paletteTexture.minFilter = THREE.NearestFilter;
  paletteTexture.magFilter = THREE.NearestFilter;
  paletteTexture.generateMipmaps = false;
  paletteTexture.wrapS = THREE.ClampToEdgeWrapping;
  paletteTexture.wrapT = THREE.ClampToEdgeWrapping;
  paletteTexture.needsUpdate = true;
  uniforms.uMcPalette.value = paletteTexture;
  uniforms.uMcPaletteSize.value = nTiles;
}

/**
 * 装入 `GET /api/map/<name>/vertex-tile` 的 Uint16 数组。
 * 数组长度必须等于地图 position.count；65535 表示无体素归属。
 */
export function setMapControlVertexIds(ids, size, name) {
  if (!(ids instanceof Uint16Array)) {
    throw new Error('vertex-tile 必须是 Uint16Array');
  }
  if (!ids.length || !size || !name) throw new Error('vertex-tile 数据不完整');
  let bad = 0;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (id !== SENTINEL && id >= size) { bad++; if (bad > 4) break; }
  }
  if (bad) throw new Error('vertex-tile 的体素编号超出范围');

  tileIds = ids;
  mapName = String(name);
  lastState = -1;
  lastFilter = -2;
  lastClasses = null;
  ensurePaletteTexture(Number(size));
  bindGeometry();
  return mapControlVertexDebug();
}

/** 取消顶点染色并撤掉当前地图几何上的属性（换比赛 / 换地图时用）。 */
export function clearMapControlVertexLayer() {
  enabled = false;
  uniforms.uMcEnabled.value = 0;
  for (const mesh of mapMeshes()) removeTileAttribute(mesh);
  tileIds = null;
  mapName = '';
  nTiles = 0;
  palette = null;
  if (paletteTexture) { paletteTexture.dispose(); paletteTexture = null; }
  uniforms.uMcPalette.value = null;
  uniforms.uMcPaletteSize.value = 1;
  boundMeshes = 0;
  lastState = -1;
  lastFilter = -2;
  lastClasses = null;
  lastColoredTiles = 0;
  lastPaletteCounts = [0, 0, 0];
  lastUpdateMs = 0;
}

/**
 * 按当前图权分类结果更新 per-tile 调色板。
 * classes[i]: -1 / 0/1/2，分别是没颜色 / 蓝 / 黄 / 绿（和外壳层同一套分类）。
 */
export function updateMapControlVertexLayer(classes, stateIndex, filter = -1) {
  if (!tileIds || !palette || !classes) return null;
  const fl = Number.isInteger(filter) ? filter : -1;
  const bound = bindGeometry();
  if (!bound) return null;

  if (stateIndex === lastState && fl === lastFilter && classes === lastClasses) {
    uniforms.uMcEnabled.value = enabled ? 1 : 0;
    return {
      stateIndex: lastState, filter: lastFilter, coloredTiles: lastColoredTiles,
      boundMeshes: bound, ms: lastUpdateMs,
    };
  }
  const t0 = performance.now();
  let colored = 0;
  const paletteCounts = [0, 0, 0];
  for (let i = 0; i < nTiles; i++) {
    const k = classes[i];
    const base = i * 4;
    if (k >= 0 && k < 3) {
      const rgb = VERTEX_COLORS[k];
      palette[base] = rgb[0];
      palette[base + 1] = rgb[1];
      palette[base + 2] = rgb[2];
      palette[base + 3] = 1;
      colored++;
      paletteCounts[k]++;
    } else {
      palette[base] = 0;
      palette[base + 1] = 0;
      palette[base + 2] = 0;
      palette[base + 3] = 0;
    }
  }
  paletteTexture.needsUpdate = true;
  uniforms.uMcEnabled.value = enabled ? 1 : 0;
  lastState = stateIndex;
  lastFilter = fl;
  lastClasses = classes;
  lastColoredTiles = colored;
  lastPaletteCounts = paletteCounts;
  lastUpdateMs = performance.now() - t0;
  return {
    stateIndex: lastState, filter: lastFilter, coloredTiles: lastColoredTiles,
    boundMeshes: bound, ms: lastUpdateMs,
  };
}

/** 打开 / 收起顶点染色层；不丢预处理数据，再打开立刻可用。 */
export function setMapControlVertexVisible(on) {
  enabled = !!on && !!tileIds;
  uniforms.uMcEnabled.value = enabled ? 1 : 0;
}

export function mapControlVertexDebug() {
  return {
    loaded: !!tileIds,
    map: mapName,
    nVertices: tileIds ? tileIds.length : 0,
    nTiles,
    boundMeshes,
    enabled,
    patchedMaterials: patchedMaterialCount,
    stateIndex: lastState,
    filter: lastFilter,
    coloredTiles: lastColoredTiles,
    paletteCounts: lastPaletteCounts.slice(),
    lastUpdateMs: Number(lastUpdateMs.toFixed(3)),
  };
}
