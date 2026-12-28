/**
 * minimap-radar.js — CS2 官方雷达图当小地图底图。
 *
 * 图和小地图的「世界坐标 → 像素」变换都来自游戏本身，不是拟合出来的：
 *
 *   visualizer/static/assets/radar/<map>.png      panorama/images/overheadmaps/<map>_radar_psd
 *   visualizer/static/assets/radar/map.json       resource/overviews/<map>.txt 里的 pos_x/pos_y/scale
 *
 * 变换（和游戏内雷达同一个式子）：
 *
 *   col = (x - pos_x) / scale
 *   row = (pos_y - y) / scale
 *
 * 也就是图左上角对应世界坐标 (pos_x, pos_y)，每个像素宽 scale 个游戏单位，+y 朝上。
 * 所以玩家标记和图上的房间、楼梯天然对得上，不需要再去调偏移。
 *
 * 这份数据已随仓库提交（`visualizer/static/assets/radar/`），和
 * `app/radar.py` 里 Demo 卡缩略图用的是同一批图、同一份 map.json。
 *
 * 关于 `rotate`：de_dust2 的 overview 里写着 `"rotate" "1"`，但导出的 vtex 已经是
 * 世界朝向的，再转 90° 反而错位 —— 用 mirage 的 100 万条真实玩家轨迹验证过朝向
 * （0° 命中 99.6%），dust2 用 100 万几何顶点验证同样是 0° 最优。map.json 不存这个
 * 字段，就是这个原因。
 */

import * as THREE from 'three';

const BASE = '/static/assets/radar';
const LAYERS_FILE = `${BASE}/layers.json`;

/** @type {Promise<object>|null} map.json（只取一次） */
let tablePromise = null;

/** @type {Promise<object>|null} layers.json（只取一次） */
let layerTablePromise = null;

/** @type {Map<string, Promise<object|null>>} 每张图的纹理，按地图名缓存 */
const textureCache = new Map();

/** @type {object|null} 当前地图的雷达数据 */
let current = null;

/** 最近一次请求的地图名：换图时旧请求可能晚到，不能让它覆盖新图 */
let requested = null;

const SCALE = 0.0254;   // 游戏单位 -> three.js，和 scene.js 保持一致

/**
 * 读 `radar/map.json`。文件不存在时返回空表 —— 那说明这批资产没抽（干净克隆的
 * 老版本），小地图退回原来的 OBJ 俯视画法。
 * @returns {Promise<object>}
 */
export function loadRadarTable() {
  if (!tablePromise) {
    tablePromise = fetch(`${BASE}/map.json`)
      .then((r) => (r.ok ? r.json() : {}))
      .catch(() => ({}));
  }
  return tablePromise;
}

/**
 * 读 `radar/layers.json`：目前只有 de_nuke 配了上下层的裁切矩形。
 *
 * 两张 1024² 官方雷达图里大部分像素是透明的（以及另一层的淡色底图），直接
 * 并排会各自浪费一大块空白。裁切矩形来自 alpha ≥ 200 的连通内容包围盒，只用于
 * 小地图分栏显示，不改变世界坐标变换，也不改原图。
 *
 * @returns {Promise<object>}
 */
export function loadRadarLayerTable() {
  if (!layerTablePromise) {
    layerTablePromise = fetch(LAYERS_FILE)
      .then((r) => (r.ok ? r.json() : {}))
      .catch(() => ({}));
  }
  return layerTablePromise;
}

/**
 * 把配置里的两层裁切与已载入的纹理拼成运行时数据。
 *
 * 目前只有「下层 B + 上层」这一对；配置不完整、少纹理或裁切越界时退回单层，
 * 老环境没有 `layers.json` 也能照常显示。每层保留源图里的像素裁切，`scene.js`
 * 据此换算出各层自己的正交相机范围。
 *
 * @param {object|null} def
 * @param {object} info
 * @param {{texture: THREE.Texture, lower: THREE.Texture|null}} textures
 * @returns {Array<object>|null}
 */
function buildLayers(def, info, textures) {
  if (!def || !Array.isArray(def.layers) || !textures.lower) return null;
  if (typeof info.lower_below_z !== 'number') return null;
  const byId = new Map();
  for (const spec of def.layers) {
    if (spec.id !== 'lower' && spec.id !== 'upper') return null;
    const crop = Array.isArray(spec.crop) ? spec.crop.map(Number) : [];
    if (crop.length !== 4 || crop.some((v) => !Number.isFinite(v)) || crop[2] <= 0 || crop[3] <= 0) {
      return null;
    }
    if (crop[0] < 0 || crop[1] < 0
      || crop[0] + crop[2] > info.width || crop[1] + crop[3] > info.height) {
      return null;
    }
    byId.set(spec.id, {
      id: spec.id,
      texture: spec.id === 'lower' ? textures.lower : textures.texture,
      crop,
      aspect: crop[2] / crop[3],
    });
  }
  if (!byId.has('lower') || !byId.has('upper')) return null;
  return ['lower', 'upper'].map((id) => byId.get(id));
}

/**
 * 载入一张地图的雷达图。
 *
 * 返回的对象同时给出像素尺寸和世界矩形，`scene.js` 据此把图贴成一块平面：
 *
 *   u0 = pos_x                 u1 = pos_x + width  * scale   (世界 x 的范围)
 *   v1 = pos_y                 v0 = pos_y - height * scale   (世界 y 的范围)
 *
 * @param {string} mapName
 * @returns {Promise<object|null>}
 */
export async function loadMinimapRadar(mapName) {
  requested = mapName;
  const [table, layerTable] = await Promise.all([loadRadarTable(), loadRadarLayerTable()]);
  const info = table[mapName];
  if (!info) {
    if (requested === mapName) current = null;
    return null;
  }

  let pending = textureCache.get(mapName);
  if (!pending) {
    const loader = new THREE.TextureLoader();
    pending = (async () => {
      const texture = await loader.loadAsync(`${BASE}/${info.image}`);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = 4;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      texture.magFilter = THREE.LinearFilter;
      let lower = null;
      if (info.lower) {
        lower = await loader.loadAsync(`${BASE}/${info.lower}`);
        lower.colorSpace = THREE.SRGBColorSpace;
        lower.anisotropy = 4;
        lower.minFilter = THREE.LinearMipmapLinearFilter;
        lower.magFilter = THREE.LinearFilter;
      }
      return { texture, lower };
    })().catch(() => null);
    textureCache.set(mapName, pending);
  }

  const tex = await pending;
  if (requested !== mapName) return null;      // 期间换了图，这次结果作废
  if (!tex) {
    current = null;
    return null;
  }

  const u0 = info.pos_x;
  const v1 = info.pos_y;
  const layers = buildLayers(layerTable?.maps?.[mapName], info, tex);
  if (layerTable?.maps?.[mapName] && !layers) {
    console.warn(`[minimap] ${mapName} 的分层雷达配置无效，退回单层显示`);
  }
  current = {
    map: mapName,
    texture: tex.texture,
    lowerTexture: tex.lower,
    layers,
    lowerBelowZ: typeof info.lower_below_z === 'number' ? info.lower_below_z : null,
    scale: info.scale,
    u0,
    u1: u0 + info.width * info.scale,
    v0: v1 - info.height * info.scale,
    v1,
  };
  return current;
}

/** 当前已载入的雷达数据；没载入返回 null（调用方走 OBJ 兜底）。 */
export function currentMinimapRadar() {
  return current;
}

/**
 * 世界矩形 -> three.js 里那块平面的四个角。
 *
 * 三个轴是置换过的（`three = (gy, gz, gx) * SCALE`）：图像列 u 对应 +Z，
 * 行 v 向下对应 -X，所以图上的「上」是 +X、「右」是 +Z。
 *
 * @param {object} radar
 * @returns {{xTop:number, xBottom:number, zLeft:number, zRight:number}}
 */
export function radarRect(radar) {
  return {
    xTop: radar.v1 * SCALE,
    xBottom: radar.v0 * SCALE,
    zLeft: radar.u0 * SCALE,
    zRight: radar.u1 * SCALE,
  };
}

/**
 * 一层雷达裁切在世界里的范围（three.js 坐标）。
 *
 * 行向下对应游戏 `-y`，也就是 three 的 `-x`；列向右对应游戏 `+x`，即 three 的
 * `+z`。相机本来就是「屏幕右 = +z、屏幕上 = +x」，所以这里每个 pane 的取景框
 * 只需要中心 + 宽高，不需要额外旋转。
 *
 * @param {object} radar
 * @param {{crop: number[]}} layer
 * @returns {{xTop:number, xBottom:number, zLeft:number, zRight:number}}
 */
export function radarLayerRect(radar, layer) {
  const [cx, cy, cw, ch] = layer.crop;
  const uLeft = radar.u0 + cx * radar.scale;
  const uRight = uLeft + cw * radar.scale;
  const vTop = radar.v1 - cy * radar.scale;
  const vBottom = vTop - ch * radar.scale;
  return {
    xTop: vTop * SCALE,
    xBottom: vBottom * SCALE,
    zLeft: uLeft * SCALE,
    zRight: uRight * SCALE,
  };
}
