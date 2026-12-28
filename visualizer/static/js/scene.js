/**
 * scene.js — Three.js scene, camera, renderer, lighting, multi-mode camera.
 *
 * Coordinate system (game → Three.js):
 *   Game (x, y, z) with z=up
 *   → Three.js (Y-up): (y * 0.0254, z * 0.0254, x * 0.0254)
 *
 *   SCALE = 0.0254  (inches per game unit)
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { eyeHeightFor, playerName } from './replay-core.js';
import { applyMinimapMapStyle, restoreMapStyle } from './map-loader.js';
import { currentMinimapRadar, radarRect, radarLayerRect } from './minimap-radar.js';

export const SCALE = 0.0254;

/** Convert game coordinates to Three.js world space */
export function gameToThree(gx, gy, gz) {
  return {
    x:  gy * SCALE,
    y:  gz * SCALE,
    z:  gx * SCALE,
  };
}

/** Convert game vector [x,y,z] to Three.js Vector3 */
export function gameVecToThree([gx, gy, gz]) {
  return new THREE.Vector3(gy * SCALE, gz * SCALE, gx * SCALE);
}

// ── Scene globals ──────────────────────────────────────────────────────────

export let scene;
export let camera;
export let renderer;
export let controls;       // OrbitControls instance (only active in 'orbit' mode)
export let mapGroup;
export let raycaster;
export let mouse;

// Minimap
export let minimapRenderer = null;
export let minimapCamera = null;

/** 单层地图沿用的小地图相机（切换地图时不能让它继承上一层的手动状态） */
let minimapDefaultCamera = null;
/** 分层地图的两台相机，按 `lower` / `upper` 缓存 */
const minimapLayerCameras = new Map();
/** 雷达底图单独一个 scene：双层绘制时只有它可以不受楼层裁切影响 */
let minimapRadarScene = null;

/** 小地图上那一层的 2D context（玩家箭头 / 炸弹），见 `drawMinimapMarkers` */
let minimapOverlay = null;

// ── Camera mode system ─────────────────────────────────────────────────────

/** @type {'orbit'|'fly'|'first'|'third'} */
export let cameraMode = 'orbit';

/** @type {number} player index for first/third person view (-1 = none) */
export let focusedPlayerIdx = -1;

/** @type {THREE.Vector3} third-person camera offset behind player */
const thirdPersonOffset = new THREE.Vector3(0, 2.5, 6);

/**
 * 视口底色（含雾色）。
 *
 * 地图几何体本身是浅灰的，暗底把它读成一张蓝图；以前这里是 0xbcd6ee 的亮蓝
 * 天空，中间那块比两侧面板亮三个档，等于把页面切成两个界面。
 * 改这一处要和 visualizer/static/css/theme.css 的 --ink-0 一起看。
 */
const VIEWPORT_BG = 0x14171c;

// Fly-mode state
const keys = {};
let flyYaw = 0;
let flyPitch = 0;
let pointerLocked = false;

// WASD 手动移动机位（orbit 模式）。单位是世界坐标的米 / 秒 —— 和 fly 模式同一
// 套速度，Shift 加速。
const PAN_SPEED = 15;
const PAN_SPEED_FAST = 40;

/**
 * 「用户手动接管镜头」的通知。main.js 注册它来**取消选中玩家并停止相机跟随** ——
 * 手动推机位和"跟着某个人"是两件事，同时成立会互相拽。
 *
 * 为什么用回调而不是在 main.js 里再听一次 keydown：谁来听键盘不重要，重要的是
 * **镜头真的被键盘推动了**。焦点在 <select> 里时（主循环/倍速下拉）我们不该动
 * 镜头，回调也就不会被调用，选中状态自然保留。
 */
let manualMoveHandler = null;
export function setManualMoveHandler(fn) { manualMoveHandler = fn || null; }

/** 有没有按着移动键（fly 模式用；orbit 的平移自己算方向）。 */
function anyMoveKeyDown() {
  return !!(keys['KeyW'] || keys['KeyA'] || keys['KeyS'] || keys['KeyD']
    || keys['KeyQ'] || keys['KeyE']);
}

const _panDir = new THREE.Vector3();   // 前（水平）
const _panRight = new THREE.Vector3(); // 右
const _panMove = new THREE.Vector3();  // 本帧位移

/**
 * orbit 模式下的 WASD 手动移动：W/S 沿**水平**视角方向前后、A/D 左右、Q/E 升降，
 * Shift 加速。
 *
 * 位移**同时**加到 `camera.position` 和 `controls.target` 上 —— 也就是说只搬机位，
 * 视角（朝向 + 俯仰 + 距离）一点不动，和右键平移、和相机跟随用的是同一个动作。
 * 只搬相机不搬 target 的话，镜头会变成绕着 target 甩，那和"移动机位"不是一回事。
 *
 * @returns {THREE.Vector3|null} 本帧位移；没有按键时是 null
 */
function keyboardPan(dt) {
  const fwd = (keys['KeyW'] ? 1 : 0) - (keys['KeyS'] ? 1 : 0);
  const str = (keys['KeyD'] ? 1 : 0) - (keys['KeyA'] ? 1 : 0);
  const vert = (keys['KeyE'] ? 1 : 0) - (keys['KeyQ'] ? 1 : 0);
  if (!fwd && !str && !vert) return null;

  const speed = (keys['ShiftLeft'] || keys['ShiftRight']) ? PAN_SPEED_FAST : PAN_SPEED;
  const step = speed * dt;

  camera.getWorldDirection(_panDir);
  _panDir.y = 0;                                  // 水平：否则一低头就会钻到地下
  if (_panDir.lengthSq() < 1e-6) _panDir.set(0, 0, 1);
  _panDir.normalize();
  _panRight.crossVectors(_panDir, camera.up).normalize();

  _panMove.set(0, 0, 0);
  _panMove.addScaledVector(_panDir, fwd * step);
  _panMove.addScaledVector(_panRight, str * step);
  _panMove.y += vert * step;
  return _panMove;
}

// Smooth camera fly-to animation (orbit mode)
let camAnim = null; // { t, dur, fromPos, toPos, fromTarget, toTarget }

export function setCameraMode(mode) {
  cameraMode = mode;
  // 跟随只有 orbit 有（first / third 自己跟着 focusedPlayerIdx）。切走就停：
  // 留着的话基准点会一直不更新，切回 orbit 的第一帧会把这一整段位移一次性
  // 搬到镜头上 —— 那是一次横跨地图的瞬移。
  if (mode !== 'orbit') {
    setFollowPlayer(-1);
    // 没跑完的飞行动画也要一起取消：它只在 orbit 分支里推进，如果留着，
    // 从第一人称切回 orbit 的第一帧会突然接着飞向一个几秒前的旧目标。
    camAnim = null;
  }
  if (mode === 'orbit') {
    controls.enabled = true;
    document.exitPointerLock?.();
    pointerLocked = false;
  } else {
    controls.enabled = false;
    if (mode === 'fly') {
      // Init fly rotation from current camera
      const dir = new THREE.Vector3();
      camera.getWorldDirection(dir);
      flyYaw = Math.atan2(dir.x, dir.z);
      flyPitch = Math.asin(Math.max(-1, Math.min(1, dir.y)));
    }
  }
}

export function setFocusedPlayer(idx) {
  focusedPlayerIdx = idx;
  if (idx >= 0 && (cameraMode === 'first' || cameraMode === 'third')) {
    controls.enabled = false;
  }
}

// ── 相机跟随（在左侧卡片 / 3D 里选中一个玩家之后，镜头跟着他走）─────────────
//
// 做法是「把玩家这一帧的位移原样搬到摄像机上」：`camera.position` 和
// `controls.target` 同时加上同一个 delta。三个直接结果：
//
//   * 相对视角完全不变 —— 用户拖 OrbitControls 转出来的角度、滚轮缩放出来的
//     距离都原样保持，所以「跟着人走」和「绕着他转 / 拉近拉远」可以同时用，
//     不会互相打架（每次拖拽只是换了这个固定的偏移量）；
//   * 不引入任何平滑 / 弹簧：位置本来就在采样点之间线性插值（见 replay-core.js
//     的 getPlayerState），所以跟着走是逐帧连续的，既不滞后也不抖；
//   * 复活 / 换回合这种瞬移会把镜头一起搬过去（偏移量不变），人不会跑出画面。
//
// 只在 orbit 模式下生效：first / third 有自己的跟法（见 renderFrame）。
let followIdx = -1;
const followLastPos = new THREE.Vector3();
let followHasLast = false;

/**
 * 让摄像机跟着某个玩家（传 -1 / null 取消跟随）。
 *
 * `worldPos` 是「基准确认点」：给了就用它当上一帧的位置，没给就在下一帧现取。
 * 必须能显式给，是因为**选中玩家那一刻镜头正飞向他点击时的位置**，而下一帧
 * 玩家又往前走了一格 —— 基准点要是从"下一帧"取，这一格的位移就丢了，镜头会
 * 永远差这一个帧的量（实测 dt=1/30 s、250 HU/s 时是 0.21 m，一直留着）。
 */
export function setFollowPlayer(idx, worldPos = null) {
  followIdx = (idx == null || idx < 0) ? -1 : idx;
  if (followIdx >= 0 && worldPos) {
    followLastPos.copy(worldPos);
    followHasLast = true;
  } else {
    followHasLast = false;
  }
}

/** 正在跟随的玩家下标；-1 = 没在跟。 */
export function getFollowPlayer() { return followIdx; }

/** 飞向玩家那 0.7s 的动画还在跑吗（测试和调试用）。 */
export function isCameraAnimating() { return camAnim != null; }

const _followDelta = new THREE.Vector3();

/**
 * 玩家这一帧走了多少（世界坐标位移）。
 *
 * 第一次调用 —— 或者刚换了跟随目标、数据刚换回合（getPlayerState 返 null）时 ——
 * 只记基准点、返回 null：否则会把「从上一个人 / 上一回合跳过来」的那一整段
 * 位移也算进去，镜头会莫名其妙地飞。
 */
function followDelta(getPlayerStateFn) {
  if (followIdx < 0 || !getPlayerStateFn) return null;
  const st = getPlayerStateFn(followIdx);
  if (!st || !isFinite(st.x) || !isFinite(st.y) || !isFinite(st.z)) {
    followHasLast = false;
    return null;
  }
  const p = gameToThree(st.x, st.y, st.z);
  if (!followHasLast) {
    followLastPos.set(p.x, p.y, p.z);
    followHasLast = true;
    return null;
  }
  _followDelta.set(p.x - followLastPos.x, p.y - followLastPos.y, p.z - followLastPos.z);
  followLastPos.set(p.x, p.y, p.z);
  return _followDelta.lengthSq() > 0 ? _followDelta : null;
}

const clock = new THREE.Clock();
let fpsFrames = 0;
let fpsTime = 0;
let currentFPS = 0;

// ── Initialization ──────────────────────────────────────────────────────────

/**
 * 小地图正交相机。相机基：右 = +Z（世界 x），上 = +X（世界 y）。
 *
 * 这是**游戏内雷达的朝向**：overview 里的 u 轴（图像列）长在世界 x 上，
 * v 轴（图像行，向下）长在世界 y 上。three 里 x=game y、z=game x，所以
 * 屏幕上「右」是 +z、「上」是 +x —— 取景框的 left/right 用 z，top/bottom 用 x。
 *
 * 顺序要紧：`up` 必须在 `lookAt` **之前**设好。`lookAt` 当场用 `this.up`
 * 算四元数，之后再改 `up` 不会重算。俯视时 up 与视线平行，写反了 three 自己
 * 挑的方向会让整张雷达转 90°；自己的灰阶底图看不出来，带 A/B 点的官方图会歪。
 */
function createMinimapCamera() {
  const cam = new THREE.OrthographicCamera(-30, 30, 30, -30, 0.1, 200);
  cam.position.set(0, 100, 0);
  cam.up.set(1, 0, 0);
  cam.lookAt(0, 0, 0);
  return cam;
}

export function initScene(canvas) {
  // Renderer
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;   // 更清晰的阴影（PCFSoft 边缘发糊）
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.82;

  // Scene — 清新明亮风格
  scene = new THREE.Scene();
  scene.background = new THREE.Color(VIEWPORT_BG);
  scene.fog = new THREE.Fog(VIEWPORT_BG, 120, 480);

  // Camera（FOV 稍大，容纳扁平地图）
  camera = new THREE.PerspectiveCamera(68, 2, 0.1, 600);
  camera.position.set(30, 25, 30);
  camera.lookAt(0, 0, 0);

  // Orbit Controls
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 0, 0);
  controls.minDistance = 1;
  controls.maxDistance = 180;
  controls.maxPolarAngle = Math.PI * 0.52;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.PAN,
    RIGHT: THREE.MOUSE.PAN,
  };
  controls.update();

  // ── 光照：暗底下的"蓝图"读数 ──────────────────────────────────
  // 以前是给亮蓝天空配的白天光照：环境光 + 半球光加起来 1.0，几何体被冲成
  // 一片白，只剩轮廓没有体积。暗底之后要的是明暗差，所以把这两盏压下去，
  // 留主光（带阴影）和两盏补光塑形。
  scene.add(new THREE.AmbientLight(0xffffff, 0.18));

  scene.add(new THREE.HemisphereLight(0xcfdff2, 0x2a2f36, 0.30));

  // 主光：暖白阳光
  const sun = new THREE.DirectionalLight(0xfff2dd, 0.85);
  sun.position.set(50, 80, 30);
  sun.castShadow = true;
  sun.shadow.mapSize.width = 4096;
  sun.shadow.mapSize.height = 4096;
  sun.shadow.camera.near = 0.5;
  sun.shadow.camera.far = 400;
  sun.shadow.camera.left = -80; sun.shadow.camera.right = 80;
  sun.shadow.camera.top = 80; sun.shadow.camera.bottom = -80;
  sun.shadow.bias = -0.0001;
  scene.add(sun);

  // 补充光：冷色方向光，让模型轮廓清晰
  const fill = new THREE.DirectionalLight(0xe8f1fb, 0.3);
  fill.position.set(-30, 20, -20);
  scene.add(fill);

  // 底部补光：让地图下侧不暗
  const rim = new THREE.DirectionalLight(0xffffff, 0.2);
  rim.position.set(0, -20, 0);
  scene.add(rim);

  // ── 浅色网格地面（半透明，仅视觉辅助）──────────────────────────
  // 小地图铺雷达贴图时要把它藏掉：雷达图四角是透明的，网格会从底下透出来，
  // 在雷达底图上盖一层没意义的格线。主视图照常显示。
  const grid = new THREE.GridHelper(180, 72, 0x39414c, 0x2b3138);
  grid.material.transparent = true;
  grid.material.opacity = 0.3;
  grid.position.y = -2.2;
  grid.name = 'scene-grid';
  scene.add(grid);


  // Map root
  mapGroup = new THREE.Group();
  mapGroup.name = 'map-root';
  scene.add(mapGroup);

  // Raycaster
  raycaster = new THREE.Raycaster();
  mouse = new THREE.Vector2();

  // ── Input bindings ────────────────────────────────────────────────────
  // 焦点在表单控件里时不记移动键：Chrome 的下拉框本身就是"打字跳选项"，
  // 按 W 会一边换回合一边把镜头推走。keyup 照记不误 —— 清键永远是安全的。
  const isFormField = (el) =>
    !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA'
      || el.tagName === 'SELECT' || el.isContentEditable);
  window.addEventListener('keydown', (e) => {
    if (isFormField(e.target)) return;
    keys[e.code] = true;
  });
  window.addEventListener('keyup',   (e) => { keys[e.code] = false; });

  // Pointer lock for fly mode
  renderer.domElement.addEventListener('click', () => {
    if (cameraMode === 'fly' && !pointerLocked) {
      renderer.domElement.requestPointerLock?.();
    }
  });
  document.addEventListener('pointerlockchange', () => {
    pointerLocked = document.pointerLockElement === renderer.domElement;
  });
  document.addEventListener('mousemove', (e) => {
    if (cameraMode !== 'fly' || !pointerLocked) return;
    flyYaw   -= e.movementX * 0.002;
    flyPitch -= e.movementY * 0.002;
    flyPitch  = Math.max(-Math.PI * 0.49, Math.min(Math.PI * 0.49, flyPitch));
  });

  // ── Minimap ──────────────────────────────────────────────────────────
  const mmCanvas = document.getElementById('minimap-canvas');
  if (mmCanvas) {
    const mmSize = 256; // fixed size for crisp rendering
    mmCanvas.width = mmSize;
    mmCanvas.height = mmSize;
    minimapRenderer = new THREE.WebGLRenderer({ canvas: mmCanvas, antialias: true, alpha: true });
    minimapRenderer.setSize(mmSize, mmSize, false);
    minimapCamera = createMinimapCamera();
    minimapDefaultCamera = minimapCamera;
    minimapRadarScene = new THREE.Scene();

    // 玩家/炸弹标记画在这块 2D 画布上（`index.html` 里一直就有，之前没用）。
    // 不用 3D 网格的理由见 `drawMinimapMarkers`。
    const mmOverlay = document.getElementById('minimap-overlay');
    if (mmOverlay) {
      mmOverlay.width = mmSize;
      mmOverlay.height = mmSize;
      minimapOverlay = mmOverlay.getContext('2d');
    }
  }

  // Resize — 用 ResizeObserver 监听 viewport 尺寸变化
  // （初始时 app 隐藏 → clientWidth=0 会跳过；切到主界面 viewport 可见时自动修正分辨率）
  const vpEl = document.getElementById('viewport');
  if (vpEl) {
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(() => { onResize(); });
      ro.observe(vpEl);
    } else {
      window.addEventListener('resize', onResize);
    }
  }
  onResize();

  return { scene, camera, renderer, controls, clock };
}

function onResize() {
  const vp = document.getElementById('viewport');
  if (!vp) return;
  const w = vp.clientWidth, h = vp.clientHeight;
  if (w === 0 || h === 0) return;
  // updateStyle=false：只改渲染缓冲，不改 CSS（CSS 由 flex 布局控制）
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}

// ── Per-frame update ────────────────────────────────────────────────────────

/**
 * Call each frame. Handles camera mode logic, updates controls, renders.
 * @param {number} dt - real delta-time in seconds
 * @param {Function|null} getPlayerStateFn - (playerIdx) => state or null
 * @param {{skipRender?: boolean}} [opts] - 只跑相机逻辑、不画（测试用固定 dt
 *   驱动相机时，一次绘制要几百毫秒，量出来的东西和渲染无关）
 * @returns {number} current FPS
 */
export function renderFrame(dt, getPlayerStateFn, opts = {}) {
  // ── Camera mode update ─────────────────────────────────────────────────
  switch (cameraMode) {
    case 'orbit': {
      // 相机跟随：把玩家这一帧的位移搬到摄像机上。飞行途中也要跟 —— 见下面。
      const shift = followDelta(getPlayerStateFn);
      // WASD 手动推机位。用户一按，正在跑的飞行动画就让位（手动输入优先）。
      const pan = keyboardPan(dt);
      if (pan && camAnim) camAnim = null;
      // 平滑飞向目标（flyCameraTo 触发）：位置与视角中心同步插值
      if (camAnim) {
        // 飞行途中跟随时，from / to 两端一起平移 = 整条轨迹平移，缓动本身不变
        // （lerp(a+d, b+d, k) === lerp(a, b, k) + d）。这样到站时镜头正好停在
        // 玩家**此刻**的位置，而不是点击那一刻的快照，落点不会差出一截。
        if (shift) {
          camAnim.fromPos.add(shift);
          camAnim.toPos.add(shift);
          camAnim.fromTarget.add(shift);
          camAnim.toTarget.add(shift);
        }
        camAnim.t += dt / camAnim.dur;
        const k = camAnim.t >= 1 ? 1 : camAnim.t * camAnim.t * (3 - 2 * camAnim.t); // easeInOutCubic
        camera.position.lerpVectors(camAnim.fromPos, camAnim.toPos, k);
        controls.target.lerpVectors(camAnim.fromTarget, camAnim.toTarget, k);
        if (camAnim.t >= 1) camAnim = null;
      } else {
        // 平移跟随：相机和视角中心同时搬，相对视角（用户拖出来的那个角度）不变
        if (shift) {
          camera.position.add(shift);
          controls.target.add(shift);
        }
        // WASD：同样只搬机位，视角不动
        if (pan) {
          camera.position.add(pan);
          controls.target.add(pan);
        }
      }
      // 真的被键盘推了 → 通知 main.js 取消选中 / 停止跟随（见 setManualMoveHandler）
      if (pan && manualMoveHandler) manualMoveHandler();
      controls.update();
      break;
    }

    case 'fly': {
      const speed = keys['ShiftLeft'] ? 40 : 15;
      const forward = new THREE.Vector3();
      camera.getWorldDirection(forward);
      const right = new THREE.Vector3();
      right.crossVectors(forward, camera.up).normalize();

      if (keys['KeyW']) camera.position.addScaledVector(forward, speed * dt);
      if (keys['KeyS']) camera.position.addScaledVector(forward, -speed * dt);
      if (keys['KeyA']) camera.position.addScaledVector(right, -speed * dt);
      if (keys['KeyD']) camera.position.addScaledVector(right, speed * dt);
      if (keys['KeyQ']) camera.position.y -= speed * dt;
      if (keys['KeyE']) camera.position.y += speed * dt;

      // Apply fly rotation
      const qx = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), flyPitch);
      const qy = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), flyYaw);
      camera.quaternion.copy(qy).multiply(qx);
      // fly 模式也是拿 WASD 推机位 —— 同一个"手动接管"语义，一样要退出跟随
      if (anyMoveKeyDown() && manualMoveHandler) manualMoveHandler();
      break;
    }

    case 'first':
    case 'third': {
      if (focusedPlayerIdx >= 0 && getPlayerStateFn) {
        const state = getPlayerStateFn(focusedPlayerIdx);
        if (state) {
          const pos = gameToThree(state.x, state.y, state.z);
          // 眼高跟着下蹲走：以前硬编码 64 HU，站立时无所谓，
          // 蹲下时第一人称视角会高出整整 18 HU（半个头）。
          const eyeH = state.eye_height != null ? state.eye_height : eyeHeightFor(state.crouch);
          const eyeY = pos.y + eyeH * SCALE;
          const eyePos = new THREE.Vector3(pos.x, eyeY, pos.z);

          // CS2: yaw=0→+X(game)→+Z(Three), pitch<0→down
          // Ry(yaw)·(0,0,1) = (sin(yaw),0,cos(yaw)) in Three = (cos,yaw, sin,yaw) in game
          const yawRad = (state.yaw || 0) * Math.PI / 180;
          const pitchRad = (state.pitch || 0) * Math.PI / 180;
          const lookDir = new THREE.Vector3(0, 0, 1);
          lookDir.applyAxisAngle(new THREE.Vector3(1, 0, 0), pitchRad);
          lookDir.applyAxisAngle(new THREE.Vector3(0, 1, 0), yawRad);

          if (cameraMode === 'first') {
            camera.position.copy(eyePos);
            camera.lookAt(eyePos.clone().add(lookDir));
          } else {
            // Third person: behind and above player
            const behind = lookDir.clone().multiplyScalar(-thirdPersonOffset.z);
            behind.y += thirdPersonOffset.y;
            const camPos = eyePos.clone().add(behind);
            camera.position.lerp(camPos, 0.15);
            camera.lookAt(eyePos);
          }
        }
      }
      break;
    }
  }

  if (!opts.skipRender) renderer.render(scene, camera);

  // FPS counter
  fpsFrames++;
  fpsTime += clock.getDelta();
  if (fpsTime >= 1.0) {
    currentFPS = Math.round(fpsFrames / fpsTime);
    fpsFrames = 0;
    fpsTime = 0;
  }
  return currentFPS;
}

// ── Helpers ─────────────────────────────────────────────────────────────────

export function resetCamera(preset = 'free') {
  camAnim = null;   // 取消进行中的飞向动画
  setFollowPlayer(-1);  // 「重置视角」= 交出镜头控制权，跟随一起停
  switch (preset) {
    case 'top':
      camera.position.set(0, 60, 0);
      controls.target.set(0, 0, 0);
      break;
    case 'free':
    default:
      camera.position.set(25, 20, 25);
      controls.target.set(0, 0, 0);
      break;
  }
  if (cameraMode === 'orbit') controls.update();
}

/**
 * 平滑飞向某个世界坐标（仅 orbit 模式生效）：
 * 视角中心移到目标点，摄像机按当前视角方向拉近到其身边。
 * 动画在 renderFrame 的 orbit 分支里逐帧推进。
 * @param {THREE.Vector3} worldPos — 目标世界坐标（如玩家位置）
 * @param {number} distance — 摄像机到目标的水平距离（默认 11）
 * @param {number} height   — 摄像机相对目标的高度（默认 7）
 */
export function flyCameraTo(worldPos, distance = 11, height = 7) {
  if (cameraMode !== 'orbit' || !controls) return;
  const target = worldPos.clone();
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  dir.y = 0;
  if (dir.lengthSq() < 1e-6) dir.set(0, 0, 1);
  dir.normalize();
  const camPos = target.clone().add(dir.clone().multiplyScalar(-distance));
  camPos.y = Math.max(target.y + 1, target.y + height);
  camAnim = {
    t: 0,
    dur: 0.7,
    fromPos: camera.position.clone(),
    toPos: camPos,
    fromTarget: controls.target.clone(),
    toTarget: target,
  };
}

// Smooth auto-zoom state for minimap
let mmTargetCenter = new THREE.Vector2(0, 0);
let mmTargetSpan = 60;
let mmCurCenter = new THREE.Vector2(0, 0);
let mmCurSpan = 60;

/**
 * 小地图上的玩家箭头 / 炸弹标记，画在 `#minimap-overlay` 这块 2D 画布上。
 *
 * 这几个标记原来是 three 的网格，跟着场景一起渲染；问题一堆：
 *
 *  * 形状只能是多边形，没有圆角、没有真正的描边，十几个像素的箭头放大看就是一坨锯齿；
 *  * 雷达底图是 `transparent: true`，渲染器会把它排到**所有不透明物体之后**，标记要
 *    想不被盖住就得跟着进透明队列，靠 renderOrder 抢顺序（踩过：箭头只在底图透明的
 *    地方露一点，看起来「若隐若现」，但轨迹线看得见）；
 *  * 大小跟着取景缩放走 —— 全图视角下箭头只有 8px，拉近了又变成 30px 的大三角。
 *
 * 挪到 2D 画布上三件事一起解决：路径 + 圆角连接 + 阴影随便调，层级就是 DOM 层级
 * （`#minimap-overlay` 在 `#minimap-canvas` 后面），大小直接按像素写死。
 * 投影用的还是同一个正交相机（屏幕右 = +z、上 = +x），所以位置和底图仍然严丝合缝。
 */

/**
 * 角落小地图的箭头总长 / 炸弹直径（CSS 像素，按 200px 的面板算）。真正落笔画的
 * 时候还要乘 `ui`（1 CSS px = 多少后备像素）和 `grow`（面板放大后的补偿），见
 * `drawMinimapMarkers`。
 *
 * 炸弹刻意画得**比箭头还小**：它标的是一个点，之前 15px 的红饼会把落点附近的
 * 玩家和掩体整个盖住，反而看不出炸弹贴在哪。
 */
const MM_ARROW_CSS = 14;
const MM_BOMB_CSS = 7;

/**
 * 2D 回放（点开放大）那一档的箭头 / 炸弹：**固定尺寸，不跟着面板放大**。
 *
 * 它的取景是整张地图（见 `setMinimapMode2D`），面板又有 500px 上下 —— 再按
 * √面积 长就是 20px 往上的大三角，16 个人的箭头连成一片，反而看不出谁是谁。
 * 所以这一档比角落小地图还小一号；炸弹跟着缩，仍旧比箭头小得多。
 */
const MM_ARROW_2D_CSS = 10;
const MM_BOMB_2D_CSS = 5;

/** 描边色 / 阴影：底图深浅都有，一层深色描边 + 一层淡阴影保证两种底子上都压得住 */
const MM_OUTLINE = 'rgba(8, 12, 20, 0.9)';
const MM_SHADOW = 'rgba(0, 0, 0, 0.55)';

/**
 * 2D 回放里写在箭头旁边的名字。
 *
 * 字号按 CSS 像素写死（落笔前乘 `ui`）：面板多大，字看起来都一样大。颜色取队伍的
 * 箭头色的浅一档 + 深色描边 —— 雷达底图从浅沙色到深灰都有，纯白字在浅底上会糊掉。
 */
const MM_NAME_CSS = 11;
const MM_NAME_FONT = '"Segoe UI", "PingFang SC", system-ui, sans-serif';
const MM_NAME_OUTLINE = 'rgba(6, 10, 16, 0.92)';
const MM_NAME_CT = '#cfe4f7';
const MM_NAME_T = '#ffd7a8';
/**
 * Nuke 的下层 pane 只有整个小地图约 20% 宽。窄窗口 / 2D 放大态下它可能只剩
 * 七八十 CSS 像素，名字会挤成一团还会被 pane 裁掉；这种宽度下只画箭头，
 * 玩家名字仍可在左侧卡片和放大态的上层 pane 里看。
 */
const MM_MIN_LAYER_NAME_WIDTH = 120;

/** 小地图当前是不是「2D 回放」那一档（固定取景 + 小一号标记），见 `setMinimapMode2D` */
let minimapMode2D = false;
/** 下一帧直接落到目标取景、不做缓动（切档时用，省得地图自己滑一段） */
let mmSnapNext = true;

// ── 小地图手动缩放（滚轮）──────────────────────────────────────────────────
// 标记仍画在独立 2D 画布上、按 CSS 像素定尺寸，所以滚轮只改正交相机的取景，
// 箭头 / 炸弹 / 名字的大小不会跟着放大。单层地图用一套绝对视口；Nuke 两个
// 楼层各存一份「相对基础取景的 zoom + 归一化中心」，这样窗口尺寸变化后仍落在
// 同一块位置，两层也互不影响。
const MM_MIN_ZOOM = 1;
const MM_MAX_ZOOM = 6;
let mmSingleZoom = 1;
let mmSingleSpanX = 60;
const mmSingleCenter = new THREE.Vector2(0, 0); // (z, x)
const mmLayerZoom = new Map();                  // layerId -> { zoom, u, v }
let mmLastOverlayLayout = null;                 // { cssW, cssH, panes:[{id, cssX, cssW}] }
let mmZoomMap = '';

function resetMinimapZoom() {
  mmSingleZoom = MM_MIN_ZOOM;
  mmSingleSpanX = 60;
  mmSingleCenter.set(0, 0);
  mmLayerZoom.clear();
}

function clampManualSpanCenter(centerZ, centerX, spanZ, spanX) {
  const ext = mapExtent();
  if (!ext) return { centerZ, centerX };
  const clampAxis = (value, min, max, span) => (
    max - min > span ? Math.min(max - span / 2, Math.max(min + span / 2, value)) : (min + max) / 2
  );
  return {
    centerZ: clampAxis(centerZ, ext.zMin, ext.zMax, spanZ),
    centerX: clampAxis(centerX, ext.xMin, ext.xMax, spanX),
  };
}

/**
 * 滚轮缩放小地图：单层地图围绕光标固定世界点；Nuke 则只缩放指针所在楼层。
 * 返回 false 表示指针不在小地图上（调用方不要 preventDefault，页面照常滚动）。
 *
 * @param {number} clientX
 * @param {number} clientY
 * @param {number} deltaY
 * @returns {boolean}
 */
export function zoomMinimapAt(clientX, clientY, deltaY) {
  if (!minimapRenderer || !minimapCamera) return false;
  if (!Number.isFinite(deltaY) || Math.abs(deltaY) < 0.01) return false;
  const overlay = minimapOverlay?.canvas;
  const box = document.getElementById('minimap-container');
  if (!overlay || !box) return false;
  const rect = overlay.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return false;
  const cssX = clientX - rect.left;
  const cssY = clientY - rect.top;
  if (cssX < 0 || cssY < 0 || cssX > rect.width || cssY > rect.height) return false;
  if (!mmLastOverlayLayout) return false;

  const radar = currentMinimapRadar();
  const layered = Array.isArray(radar?.layers) && radar.layers.length === 2;
  // 调用方已经把 WheelEvent.deltaMode 归一化到像素。
  const factor = Math.exp(-Math.max(-1200, Math.min(1200, deltaY)) * 0.0015);

  if (layered) {
    const pane = mmLastOverlayLayout.panes.find((item) => (
      cssX >= item.cssX && cssX <= item.cssX + item.cssW
    ));
    if (!pane || !pane.id) return false;
    const old = mmLayerZoom.get(pane.id) ?? { zoom: 1, u: 0.5, v: 0.5 };
    const nextZoom = Math.min(MM_MAX_ZOOM, Math.max(MM_MIN_ZOOM, old.zoom * factor));
    if (Math.abs(nextZoom - old.zoom) < 1e-4) return true;
    const px = Math.min(1, Math.max(0, (cssX - pane.cssX) / Math.max(1, pane.cssW)));
    const py = Math.min(1, Math.max(0, cssY / Math.max(1, mmLastOverlayLayout.cssH)));
    if (nextZoom <= MM_MIN_ZOOM + 1e-3) {
      mmLayerZoom.delete(pane.id);
      return true;
    }
    const baseU = old.u - 0.5 / old.zoom + px / old.zoom;
    const baseV = old.v - 0.5 / old.zoom + py / old.zoom;
    const half = 0.5 / nextZoom;
    mmLayerZoom.set(pane.id, {
      zoom: nextZoom,
      u: Math.min(1 - half, Math.max(half, baseU + (0.5 - px) / nextZoom)),
      v: Math.min(1 - half, Math.max(half, baseV + (0.5 - py) / nextZoom)),
    });
    return true;
  }

  // Single layer (or 2D replay): work in the currently rendered world rectangle.
  // The 2D HTML canvas rect is the same area the minimap camera projects into.
  const cam = minimapCamera;
  const spanZ = cam.right - cam.left;
  const spanX = cam.top - cam.bottom;
  if (!(spanZ > 0) || !(spanX > 0)) return false;
  const px = Math.min(1, Math.max(0, cssX / rect.width));
  const py = Math.min(1, Math.max(0, cssY / rect.height));
  const worldZ = cam.left + px * spanZ;
  const worldX = cam.top - py * spanX;
  const oldZoom = mmSingleZoom > MM_MIN_ZOOM + 1e-3 ? mmSingleZoom : 1;
  const nextZoom = Math.min(MM_MAX_ZOOM, Math.max(MM_MIN_ZOOM, oldZoom * factor));
  if (Math.abs(nextZoom - oldZoom) < 1e-4) return true;
  if (nextZoom <= MM_MIN_ZOOM + 1e-3) {
    mmSingleZoom = 1;
    mmSingleSpanX = 60;
    mmSingleCenter.set(0, 0);
    mmSnapNext = true;
    return true;
  }
  // Keep the world point under the cursor fixed. One CSS-pixel aspect ratio
  // means spanZ / spanX = viewportWidth / viewportHeight; take the vertical
  // span as the canonical value so camera setup below stays simple.
  const nextSpanX = spanX * (oldZoom / nextZoom);
  const nextSpanZ = spanZ * (oldZoom / nextZoom);
  const centerZ = worldZ + (0.5 - px) * nextSpanZ;
  const centerX = worldX + (py - 0.5) * nextSpanX;
  const fixed = clampManualSpanCenter(centerZ, centerX, nextSpanZ, nextSpanX);
  mmSingleZoom = nextZoom;
  mmSingleSpanX = nextSpanX;
  mmSingleCenter.set(fixed.centerZ, fixed.centerX);
  return true;
}

/**
 * 按住左键拖动小地图。只在当前已经放大（>1×）的视野里生效，并把拖动
 * 换算成世界坐标的平移：图跟着鼠标走，而不是镜头反向跑。
 *
 * Nuke 两层各自独立：clientX/clientY 决定拖哪一层，另一层的镜头和缩放
 * 都不动。调用方传入本层拖拽开始时固定的指针位置，移动量则传两次事件的
 * 增量；这样拖到地图边缘外 / 越过楼层分隔线时也不会突然跳去拖另一层。
 * 返回 false 表示指针不在已放大区域（此时不要 preventDefault / 不要接管点击）。
 *
 * @param {number} clientX
 * @param {number} clientY
 * @param {number} dxPx
 * @param {number} dyPx
 * @returns {boolean}
 */
export function panMinimapBy(clientX, clientY, dxPx, dyPx) {
  if (!minimapRenderer || !minimapCamera) return false;
  if (!Number.isFinite(dxPx) || !Number.isFinite(dyPx)) return false;
  if (Math.abs(dxPx) < 0.001 && Math.abs(dyPx) < 0.001) return false;
  const overlay = minimapOverlay?.canvas;
  const box = document.getElementById('minimap-container');
  if (!overlay || !box) return false;
  const rect = overlay.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return false;
  const cssX = clientX - rect.left;
  const cssY = clientY - rect.top;
  if (cssX < 0 || cssY < 0 || cssX > rect.width || cssY > rect.height) return false;
  if (!mmLastOverlayLayout) return false;

  const radar = currentMinimapRadar();
  const layered = Array.isArray(radar?.layers) && radar.layers.length === 2;

  if (layered) {
    const pane = mmLastOverlayLayout.panes.find((item) => (
      cssX >= item.cssX && cssX <= item.cssX + item.cssW
    ));
    if (!pane || !pane.id) return false;
    const state = mmLayerZoom.get(pane.id);
    if (!state || state.zoom <= MM_MIN_ZOOM + 1e-3) return false;
    const half = 0.5 / state.zoom;
    const u = Math.min(1 - half, Math.max(half,
      state.u - dxPx / (Math.max(1, pane.cssW) * state.zoom)));
    const v = Math.min(1 - half, Math.max(half,
      state.v - dyPx / (Math.max(1, mmLastOverlayLayout.cssH) * state.zoom)));
    if (Math.abs(u - state.u) < 1e-9 && Math.abs(v - state.v) < 1e-9) return true;
    mmLayerZoom.set(pane.id, { ...state, u, v });
    return true;
  }

  if (mmSingleZoom <= MM_MIN_ZOOM + 1e-3) return false;
  const spanX = mmSingleSpanX;
  const spanZ = spanX * (rect.width / Math.max(1, rect.height));
  const centerZ = mmSingleCenter.x - (dxPx / Math.max(1, rect.width)) * spanZ;
  const centerX = mmSingleCenter.y + (dyPx / Math.max(1, rect.height)) * spanX;
  const fixed = clampManualSpanCenter(centerZ, centerX, spanZ, spanX);
  if (Math.abs(fixed.centerZ - mmSingleCenter.x) < 1e-9
      && Math.abs(fixed.centerX - mmSingleCenter.y) < 1e-9) return true;
  mmSingleCenter.set(fixed.centerZ, fixed.centerX);
  return true;
}

/** 当前小地图手动缩放状态（测试 / 调试用）。 */
export function minimapZoomDebug() {
  return {
    min: MM_MIN_ZOOM,
    max: MM_MAX_ZOOM,
    single: {
      zoom: mmSingleZoom,
      spanX: mmSingleSpanX,
      center: [mmSingleCenter.x, mmSingleCenter.y],
    },
    layers: Object.fromEntries([...mmLayerZoom].map(([id, state]) => [id, { ...state }])),
    lastLayout: mmLastOverlayLayout,
  };
}

/**
 * 2D 回放里每个箭头 + 名字的点击热区（CSS 像素，相对画布左上角）。
 * 每次重画都重建 —— 玩家一直在动，热区必须跟着走。
 */
const mmHits = [];

/**
 * 把取景切到 / 切回「2D 回放」档。
 *
 * 和角落小地图只差两件事：取景**锁死成整张地图**（不跟着存活玩家缩放、不跟着他们
 * 平移）、标记用小一号的固定尺寸。画布 / 相机 / 雷达底图还是同一份 —— 点开以后
 * 位置关系不变，只是看得更清楚，而且不再随每一帧抖。
 *
 * @param {boolean} on
 */
export function setMinimapMode2D(on) {
  on = !!on;
  if (on === minimapMode2D) return;
  minimapMode2D = on;
  mmSnapNext = true;
  resetMinimapZoom();
}

/** 面板变大时标记的放大系数：按 √面积 长，封顶 2 倍（2D 回放那一档不用它） */
function glyphGrow(css) {
  return Math.max(1, Math.min(2, Math.sqrt(css / 200)));
}

/**
 * 当前该用多大的箭头 / 炸弹（CSS 像素）。
 * @param {number} css 面板的显示边长
 * @returns {{arrow: number, bomb: number, grow: number}}
 */
function glyphSizes(css) {
  if (minimapMode2D) return { arrow: MM_ARROW_2D_CSS, bomb: MM_BOMB_2D_CSS, grow: 1 };
  const grow = glyphGrow(css);
  return { arrow: MM_ARROW_CSS * grow, bomb: MM_BOMB_CSS * grow, grow };
}

/**
 * @param {Array<object>} playerStates
 * @param {Array<string>} teams
 * @param {number[]|null} bombPos
 * @param {number} w - 画布后备宽（像素）
 * @param {number} h - 画布后备高（像素）
 * @param {{cssW:number, cssH:number, lowerBelowZ:number|null, panes:Array<object>}} layout
 *   - 每个 pane 有自己的正交相机和楼层（单层时 `floor` 为 null）
 */
function drawMinimapMarkers(playerStates, teams, bombPos, w, h, layout) {
  const ctx = minimapOverlay;
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  mmHits.length = 0;

  // 尺寸都写成 CSS 像素再换算成后备像素：面板放大时后备分辨率跟着翻，标记不该
  // 跟着翻（那是 `grow` 单独管的事，而且只长一半），否则同一块地图上箭头会比小
  // 地图里大一个数量级。分栏后宽高比不再相同，两个方向各有一个比例，取平均。
  const uiX = w / Math.max(layout.cssW, 1);
  const uiY = h / Math.max(layout.cssH, 1);
  const ui = (uiX + uiY) / 2;
  const sizes = glyphSizes(Math.min(layout.cssW, layout.cssH));
  const arrow = sizes.arrow * ui;
  const bomb = sizes.bomb * ui;

  // 箭头本体：尖端 (L, 0)、两翼 (-B, ±W)、尾部凹口 (-N, 0)。按箭头总长等比缩放，
  // 凹口只有 1px 上下：读起来还是箭头，但不会在十几像素的尺寸上把尾巴劈成一撇「鱼尾」。
  const L = arrow * 0.62;
  const B = arrow * 0.38;
  const W = arrow * 0.32;
  const N = arrow * 0.31;

  for (const pane of layout.panes) {
    const cam = pane.camera;
    const spanZ = cam ? cam.right - cam.left : 0;
    const spanX = cam ? cam.top - cam.bottom : 0;
    if (!(spanZ > 0) || !(spanX > 0)) continue;
    const pw = pane.w;
    const ph = pane.h;
    const minTextY = (pane.topInset || 0) + 1;
    const toScreen = (p) => [
      (p.z - cam.left) / spanZ * pw,
      (cam.top - p.x) / spanX * ph,
    ];
    const visible = ([x, y]) => x > -32 && y > -32 && x < pw + 32 && y < ph + 32;
    // 双层模式下每一层只收本层高度范围的标记；单层地图的 pane.floor 是 null。
    const onFloor = (z) => {
      if (!pane.floor) return true;
      if (!Number.isFinite(z)) return false;
      return (z < layout.lowerBelowZ ? 'lower' : 'upper') === pane.floor;
    };

    ctx.save();
    ctx.beginPath();
    ctx.rect(pane.x, pane.y, pw, ph);
    ctx.clip();
    ctx.translate(pane.x, pane.y);

    ctx.lineJoin = 'round';
    ctx.lineWidth = 1 * ui;
    ctx.strokeStyle = MM_OUTLINE;
    ctx.shadowColor = MM_SHADOW;
    ctx.shadowBlur = 2 * ui;
    ctx.shadowOffsetY = 0.8 * ui;
    const spots = [];                   // 名字那一趟要复用本 pane 的投影结果

    for (let i = 0; i < playerStates.length; i++) {
      const s = playerStates[i];
      if (!s || !s.alive || !onFloor(s.z)) continue;
      const [sx, sy] = toScreen(gameToThree(s.x, s.y, s.z));
      if (!visible([sx, sy])) continue;
      spots.push({ idx: i, sx, sy });

      ctx.save();
      ctx.translate(sx, sy);
      // 世界朝向 (game x, game y) = (cos yaw, sin yaw)；屏幕右 = +game x、屏幕上 =
      // +game y，所以屏幕方向是 (cos yaw, -sin yaw)，也就是 canvas 旋转 -yaw。
      ctx.rotate(-(s.yaw || 0) * Math.PI / 180);
      ctx.beginPath();
      ctx.moveTo(L, 0);
      ctx.lineTo(-B, W);
      ctx.lineTo(-N, 0);
      ctx.lineTo(-B, -W);
      ctx.closePath();
      ctx.fillStyle = teams[i] === 'CT' ? '#5b9bd5' : '#e8a240';
      ctx.fill();
      ctx.shadowColor = 'transparent'; // 填充已经带过阴影，描边不要再叠一层
      ctx.stroke();
      ctx.restore();
    }

    // ── 名字：只有 2D 回放这一档画 ──────────────────────────────────────
    // 角落那块 200px 的地图上 10 个名字会糊成一片，而且那里本来就只是"人在哪"的
    // 参考；点开的 2D 回放才是"看清楚谁是谁"的地方。
    //
    // 位置要**避让**：一坨人挤在同一个房间时，名字全写右边就会叠成一串
    // （"XANTARESJimpthat"）。所以每个名字按「右 → 左 → 右下/右上 …→ 正上/正下」
    // 依次试，取第一个既不出 pane、又不压已放好的名字、也不压任何箭头的位置。
    // Nuke 的两个 pane 各算各的避让，名字不会越过中间的分隔线。
    if (minimapMode2D && (!pane.floor || pw / uiX >= MM_MIN_LAYER_NAME_WIDTH)) {
      ctx.save();
      ctx.textBaseline = 'middle';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3 * ui;
      ctx.strokeStyle = MM_NAME_OUTLINE;
      ctx.shadowColor = 'transparent';
      ctx.font = `600 ${MM_NAME_CSS * ui}px ${MM_NAME_FONT}`;
      const halfText = MM_NAME_CSS * ui * 0.62;
      const lineH = MM_NAME_CSS * ui * 1.35;
      const gap = arrow * 0.55 + 2 * ui;
      const pad = 2 * ui;

      const rectOf = (c, tw) => {
        const x0 = c.align === 'left' ? c.x : c.align === 'right' ? c.x - tw : c.x - tw / 2;
        return { x0, x1: x0 + tw, y0: c.y - halfText, y1: c.y + halfText };
      };
      const clash = (a, b) =>
        a.x0 < b.x1 + pad && a.x1 > b.x0 - pad && a.y0 < b.y1 + pad && a.y1 > b.y0 - pad;
      const hitsCircle = (r, cx, cy, cr) => {
        const dx = Math.max(r.x0 - cx, 0, cx - r.x1);
        const dy = Math.max(r.y0 - cy, 0, cy - r.y1);
        return dx * dx + dy * dy < cr * cr;
      };

      const taken = [];
      for (const { idx, sx, sy } of spots) {
        const text = playerName(idx);
        if (!text) continue;
        const tw = ctx.measureText(text).width;
        const cands = [
          { x: sx + gap, y: sy, align: 'left' },
          { x: sx - gap, y: sy, align: 'right' },
          { x: sx + gap, y: sy - lineH, align: 'left' },
          { x: sx + gap, y: sy + lineH, align: 'left' },
          { x: sx - gap, y: sy - lineH, align: 'right' },
          { x: sx - gap, y: sy + lineH, align: 'right' },
          { x: sx, y: sy - arrow * 0.85 - halfText, align: 'center' },
          { x: sx, y: sy + arrow * 0.85 + halfText, align: 'center' },
        ];
        let pick = null;
        for (const c of cands) {
          const r = rectOf(c, tw);
          if (r.x0 < 1 || r.x1 > pw - 1 || r.y0 < minTextY || r.y1 > ph - 1) continue;
          if (taken.some((t) => clash(r, t))) continue;
          if (spots.some((s) => hitsCircle(r, s.sx, s.sy, arrow * 0.55))) continue;
          pick = { c, r };
          break;
        }
        // 实在挤不下（10 个人贴在一起）：退回右边那一档，宁可压一点也别把名字丢了
        if (!pick) pick = { c: cands[0], r: rectOf(cands[0], tw) };
        taken.push(pick.r);

        ctx.textAlign = pick.c.align;
        ctx.strokeText(text, pick.c.x, pick.c.y);
        ctx.fillStyle = teams[idx] === 'CT' ? MM_NAME_CT : MM_NAME_T;
        ctx.fillText(text, pick.c.x, pick.c.y);

        // 热区记在 CSS 像素上（相对整张 overlay）：点击是 DOM 事件给的坐标。
        mmHits.push({
          idx,
          x: (pane.x + sx) / uiX,
          y: (pane.y + sy) / uiY,
          r: Math.max(sizes.arrow * 0.75, 8),
          nx0: (pane.x + pick.r.x0) / uiX - 1,
          nx1: (pane.x + pick.r.x1) / uiX + 1,
          ny0: (pane.y + pick.r.y0) / uiY,
          ny1: (pane.y + pick.r.y1) / uiY,
          floor: pane.floor ?? null,
        });
      }
      ctx.restore();
    } else if (minimapMode2D) {
      // 窄的下层 pane 不写名字，但箭头仍必须可点：补一份只有圆形热区的命中。
      // 名字矩形退化成箭头中心一个点，`minimapPlayerAt` 的「先圆后矩形」两趟判定
      // 对它等价于「只按箭头找」。
      for (const { idx, sx, sy } of spots) {
        const x = (pane.x + sx) / uiX;
        const y = (pane.y + sy) / uiY;
        mmHits.push({
          idx,
          x, y,
          r: Math.max(sizes.arrow * 0.75, 8),
          nx0: x, nx1: x,
          ny0: y, ny1: y,
          floor: pane.floor ?? null,
        });
      }
    }

    if (bombPos && onFloor(bombPos[2])) {
      const [bx, by] = toScreen(gameToThree(bombPos[0], bombPos[1], bombPos[2]));
      if (visible([bx, by])) {
        const r = bomb / 2 * (1 + 0.08 * Math.sin(performance.now() / 300));
        ctx.beginPath();
        ctx.arc(bx, by, r, 0, Math.PI * 2);
        ctx.fillStyle = '#ff2b2b';
        ctx.fill();
        ctx.shadowColor = 'transparent';
        ctx.stroke();
      }
    }

    ctx.restore();
  }
}

/**
 * 2D 回放里某个位置点中的玩家下标（-1 = 没点中）。
 *
 * 两趟：先按箭头找（圆，取最近的一个），再看名字那一条矩形 —— 名字是贴着箭头写的，
 * 点名字和点箭头应该是一回事。
 *
 * @param {number} cssX 相对 `#minimap-overlay` 左上角的 CSS 像素
 * @param {number} cssY
 * @returns {number} 玩家下标，-1 = 空白处
 */
export function minimapPlayerAt(cssX, cssY) {
  if (!minimapMode2D) return -1;
  let best = -1, bestD = Infinity;
  for (const h of mmHits) {
    const dx = cssX - h.x, dy = cssY - h.y;
    const d = dx * dx + dy * dy;
    if (d <= h.r * h.r && d < bestD) { bestD = d; best = h.idx; }
  }
  if (best >= 0) return best;
  for (const h of mmHits) {
    if (cssX >= h.nx0 && cssX <= h.nx1 && cssY >= h.ny0 && cssY <= h.ny1) return h.idx;
  }
  return -1;
}

/** 2D 回放里的点击热区（测试 / 调试用），坐标都是相对画布的 CSS 像素。 */
export function minimapHitDebug() {
  return mmHits.map((h) => ({ ...h, name: playerName(h.idx) }));
}

/**
 * 标记在小地图上的实际显示尺寸（CSS 像素）。
 *
 * 测试拿它核对「炸弹比箭头小」，截图脚本也能用它把量到的像素换回来 —— 这几个
 * 数不该只活在绘制函数里。
 *
 * @returns {{mode: string, css: number, canvas: number, cssSize: number[],
 *            canvasSize: number[], grow: number,
 *            arrow: number, bomb: number}|null}
 */
export function minimapGlyphMetrics() {
  if (!minimapRenderer) return null;
  const el = minimapRenderer.domElement;
  const css = Math.min(el.clientWidth, el.clientHeight);
  if (!css) return null;
  const m = glyphSizes(css);
  return {
    mode: minimapMode2D ? '2d' : 'small',
    css,
    canvas: el.width,
    cssSize: [el.clientWidth, el.clientHeight],
    canvasSize: [el.width, el.height],
    grow: m.grow,
    arrow: m.arrow,
    bomb: m.bomb,
  };
}

/**
 * 分层地图各 pane 的正交相机取景框（调试 / 测试用）：
 * `{lower: {left, right, bottom, top}, upper: {...}}`。单层时返回 `null`
 * —— 单层仍然直接读导出的 `minimapCamera`，和旧测试保持同一口径。
 */
export function minimapCameraDebug() {
  const radar = currentMinimapRadar();
  if (!radar?.layers?.length) return null;
  const out = {};
  for (const layer of radar.layers) {
    const cam = minimapLayerCameras.get(layer.id);
    if (!cam) continue;
    out[layer.id] = {
      left: cam.left,
      right: cam.right,
      bottom: cam.bottom,
      top: cam.top,
    };
  }
  return out;
}

// ── 雷达贴图平面 ────────────────────────────────────────────────────────────
/** 当前地图的雷达平面；换图时重建 */
let radarMesh = null;
let radarMeshMap = null;

/** 雷达平面离地高度：抬一点，避免和地图地面 / 烟雾贴片 z-fighting */
const RADAR_PLANE_Y = 0.02;

/**
 * 把雷达图铺成一块平面，盖住它对应的世界矩形（`radarRect`）。
 *
 * 关键在朝向：图像列 u 沿世界 +x，图像行 v 向下沿世界 -y；three 里
 * x=game y、z=game x，所以「图像右」是 +z、「图像上」是 +x。UV 照这个挂上去，
 * 玩家标记才和图上的房间对得上 —— 注意 v 是反的，原因见下面那段注释。
 *
 * @param {object} radar - `minimap-radar.js` 载入的数据
 * @returns {THREE.Mesh}
 */
function ensureRadarMesh(radar) {
  if (radarMesh && radarMeshMap === radar.map) return radarMesh;
  if (radarMesh) {
    minimapRadarScene.remove(radarMesh);
    radarMesh.geometry.dispose();
    radarMesh.material.dispose();
    radarMesh = null;
    radarMeshMap = null;
  }

  const rect = radarRect(radar);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute([
    rect.xTop,    RADAR_PLANE_Y, rect.zLeft,     // 0 = 图像左上
    rect.xTop,    RADAR_PLANE_Y, rect.zRight,    // 1 = 右上
    rect.xBottom, RADAR_PLANE_Y, rect.zRight,    // 2 = 右下
    rect.xBottom, RADAR_PLANE_Y, rect.zLeft,     // 3 = 左下
  ], 3));
  // UV 的 v 要反过来：`TextureLoader` 载入的贴图默认 `flipY = true`（上传 GPU 时
  // 上下翻一次），所以 **v=1 才是图像的顶行**。角 0/1 在 +x 侧（屏幕上方），正是
  // 图像顶行，因此给 v=1；角 2/3 给 v=0。写反了图就是上下颠倒的 —— 房间、楼梯
  // 全对不上，但 A/B 点和玩家标记还在正确的位置，很容易误判成「转了个角度」。
  geo.setAttribute('uv', new THREE.Float32BufferAttribute([
    0, 1, 1, 1, 1, 0, 0, 0,
  ], 2));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  geo.computeBoundingSphere();

  const mat = new THREE.MeshBasicMaterial({
    map: radar.texture,
    transparent: true,       // 雷达图四角是透明的
    depthWrite: false,       // 半透明底图不该往深度缓冲里写
    toneMapped: false,       // 主视图开着 tone mapping，雷达图要保持原色
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'minimap-radar';
  mesh.renderOrder = -1;
  mesh.frustumCulled = false;
  // 底图单独一个 scene：Nuke 双层绘制时主场景要按楼层用 clipping plane 裁切，
  // 而底图平面必须两层都完整可见。放主 scene 里会被另一层的裁切面切掉。
  minimapRadarScene.add(mesh);

  radarMesh = mesh;
  radarMeshMap = radar.map;
  return mesh;
}

/**
 * train / vertigo（以及没配置分栏的旧 Nuke 资产）有上下两层雷达图：
 * 和原来一样按高度切换，优先看第一人称跟随的玩家，否则看存活玩家里的多数。
 * Nuke 则在 `layers.json` 里配置了双层并排显示，走 `buildMinimapPanes`。
 */
function pickRadarTexture(radar, playerStates, focusIdx) {
  if (!radar.lowerTexture || radar.lowerBelowZ === null) return radar.texture;
  const below = (z) => z < radar.lowerBelowZ;
  if (focusIdx >= 0) {
    const s = playerStates[focusIdx];
    if (s && s.alive && Number.isFinite(s.z)) {
      return below(s.z) ? radar.lowerTexture : radar.texture;
    }
  }
  let lower = 0, total = 0;
  for (const s of playerStates) {
    if (!s || !s.alive || !Number.isFinite(s.z)) continue;
    total++;
    if (below(s.z)) lower++;
  }
  return total > 0 && lower * 2 > total ? radar.lowerTexture : radar.texture;
}

/**
 * 给分层地图准备两台相机。单层地图用 `minimapDefaultCamera`，这样在 Nuke 切回
 * 其它地图时，不会沿用 Nuke 旧相机上的取景。
 */
function ensureMinimapCameras(radar) {
  if (!radar || !radar.layers || radar.layers.length !== 2) {
    minimapCamera = minimapDefaultCamera;
    return;
  }
  for (const layer of radar.layers) {
    if (!minimapLayerCameras.has(layer.id)) {
      minimapLayerCameras.set(layer.id, createMinimapCamera());
    }
  }
  const upper = minimapLayerCameras.get('upper');
  const lower = minimapLayerCameras.get('lower');
  if (!upper || !lower) {
    // 配置异常时按单层处理，避免把视角交给一台不存在的相机
    minimapCamera = minimapDefaultCamera;
    return;
  }
  minimapCamera = upper;
}

/**
 * 把一层的地图裁切完整放进它自己的 pane（contain，不拉伸），并在顶部留出
 * CSS 层名标签带。
 *
 * 相机水平轴 = 世界 z、垂直轴 = 世界 x，所以直接以裁切中心做正交取景。标签带
 * 是屏幕空间的概念：相机垂直视口按 `heightPx / (heightPx - topInsetPx)` 放大，
 * 多出来的世界范围全部放在地图上方（相机底边贴着地图底边）。这样箭头和 2D
 * 名字不会压在「下层 B / 上层」标签下面，地图只是略微缩小。
 */
function frameLayerCamera(camera, rect, widthPx, heightPx, topInsetPx) {
  const halfX = (rect.xTop - rect.xBottom) / 2;
  const halfZ = (rect.zRight - rect.zLeft) / 2;
  const inset = Math.min(Math.max(topInsetPx, 0), heightPx * 0.4);
  const usableHeight = Math.max(1, heightPx - inset);
  const availableAspect = widthPx / usableHeight;
  const fitHalfVertical = Math.max(halfX, halfZ / Math.max(availableAspect, 1e-6));
  const halfVertical = fitHalfVertical * (heightPx / usableHeight);
  const halfHorizontal = halfVertical * (widthPx / heightPx);
  const centerZ = (rect.zLeft + rect.zRight) / 2;
  camera.left = centerZ - halfHorizontal;
  camera.right = centerZ + halfHorizontal;
  camera.bottom = rect.xBottom;
  camera.top = rect.xBottom + halfVertical * 2;
  camera.updateProjectionMatrix();
}

/**
 * 分栏布局和 DOM 的联动：给容器加 `mm-layered`（CSS 据此改宽高比、显示层名），
 * 并在模式切换时通知 main.js 重新算放大态的尺寸。
 *
 * 全屏放大态的长宽由 main.js 写内联样式，所以只改 class 不够，需要广播一个事件。
 * 单层地图会移掉 Nuke 留下的 CSS 变量，回到原来的 200² / 140²。
 */
function syncMinimapLayout(radar) {
  const box = document.getElementById('minimap-container');
  if (!box) return;
  const layers = radar?.layers;
  const layered = Array.isArray(layers) && layers.length === 2;
  const prevLayered = box.classList.contains('mm-layered');
  const prevAspect = Number(box.style.getPropertyValue('--mm-aspect')) || null;

  let aspect = 1;
  let lowerShare = 0.5;
  if (layered) {
    aspect = layers.reduce((sum, layer) => sum + layer.aspect, 0);
    const lower = layers.find((layer) => layer.id === 'lower');
    lowerShare = lower ? lower.aspect / aspect : 0.5;
  }

  box.classList.toggle('mm-layered', layered);
  if (layered) {
    box.style.setProperty('--mm-aspect', aspect.toFixed(6));
    box.style.setProperty('--mm-lower-share', `${(lowerShare * 100).toFixed(4)}%`);
  } else {
    box.style.removeProperty('--mm-aspect');
    box.style.removeProperty('--mm-lower-share');
  }
  if (prevLayered !== layered || Math.abs((prevAspect ?? 1) - aspect) > 1e-6) {
    window.dispatchEvent(new CustomEvent('minimap-layout-change'));
  }
}

/**
 * 后备分辨率跟着**显示尺寸**走。
 *
 * 角落那块小地图是 200px，256 的后备画布够锐；点开成 2D 回放后同一块画布会有
 * 600px 以上，还用 256 的话底图直接糊成一片。反过来收起时要把分辨率放下来 ——
 * 一张 1024² 的 WebGL 画布每 3 帧重绘一次并不便宜。
 *
 * 每帧量一次 `clientWidth` 就够了：放大 / 缩小窗口、点开 2D 回放都会在这一步
 * 自动跟上，调用方不需要再通知谁。
 *
 * 单层地图的显示区域是正方形，后备画布也保持方形（256²）；Nuke 的双层分栏是
 * 宽矩形，所以后备高度仍按短边取 256 起步，宽度按实际显示长宽比放大。这样每层
 * 地图的像素密度和原来的小地图一致，不会因为分栏变宽而变糊。
 *
 * @returns {{cssW:number, cssH:number}|null} 画布的显示尺寸（CSS 像素）
 */
function syncMinimapCanvasSize() {
  const el = minimapRenderer.domElement;
  const cssW = el.clientWidth;
  const cssH = el.clientHeight;
  if (!cssW || !cssH) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const shortSide = Math.min(cssW, cssH);
  // 方形的单层地图：targetH = targetW = clamp(短边 * dpr, 256, 1024)，和以前一致。
  // 分栏的宽矩形：高度照旧，宽度跟显示长宽比走。
  const targetH = Math.max(256, Math.min(1024, Math.round(shortSide * dpr)));
  const targetW = Math.max(1, Math.round(targetH * (cssW / Math.max(cssH, 1))));
  if (el.width !== targetW || el.height !== targetH) {
    minimapRenderer.setSize(targetW, targetH, false);   // false = 别动 CSS
    if (minimapOverlay) {
      minimapOverlay.canvas.width = targetW;
      minimapOverlay.canvas.height = targetH;
    }
  }
  return { cssW, cssH };
}

/**
 * 整张地图在世界里的范围（three 坐标）：`{xMin, xMax, zMin, zMax}`。
 *
 * 2D 回放要把整张图铺进面板，取景就不能再按存活玩家算。优先用官方雷达图那块
 * 矩形 —— 它就是游戏里雷达能覆盖的范围；没有雷达图（老地图 / 没抽资产）时退回
 * 地图几何的包围盒，**算一次就缓存**（130 MB 的 OBJ 上遍历一遍并不便宜）。
 *
 * @returns {{xMin:number, xMax:number, zMin:number, zMax:number}|null}
 */
let mmExtentCache = null;
let mmExtentKey = '';
function mapExtent() {
  const radar = currentMinimapRadar();
  if (radar) {
    const r = radarRect(radar);
    return { xMin: r.xBottom, xMax: r.xTop, zMin: r.zLeft, zMax: r.zRight };
  }
  if (!mapGroup) return null;
  // 换图后 children 会换一批，用它当缓存键
  const key = mapGroup.children.length
    ? `${mapGroup.children.length}:${mapGroup.children[0].uuid}` : '';
  if (mmExtentCache && key === mmExtentKey) return mmExtentCache;

  mapGroup.updateMatrixWorld(true);
  const box = new THREE.Box3();
  mapGroup.traverse((child) => {
    if (!child.isMesh || !child.geometry) return;
    child.geometry.computeBoundingBox();
    if (!child.geometry.boundingBox) return;
    box.union(child.geometry.boundingBox.clone().applyMatrix4(child.matrixWorld));
  });
  if (box.isEmpty()) return null;
  mmExtentCache = { xMin: box.min.x, xMax: box.max.x, zMin: box.min.z, zMax: box.max.z };
  mmExtentKey = key;
  return mmExtentCache;
}

/** 小地图那一次绘制的前后钩子，见 `registerMinimapPass` */
let minimapPassHook = null;

/**
 * 注册「小地图绘制前后」的钩子：`fn(true)` 在画之前、`fn(false)` 在画完（finally）。
 *
 * 小地图和 3D 场景共用同一份 scene / 材质。想让某个东西**只在小地图里**换个样子，
 * 只能在这一帧的小地图绘制期间临时改材质、画完立刻改回去 —— 现在只有 `visuals.js`
 * 用它把烟压暗，这里不必知道烟是什么。
 *
 * @param {((on: boolean) => void)|null} fn
 */
export function registerMinimapPass(fn) {
  minimapPassHook = fn || null;
}

/**
 * 把整块小地图分成 pane：单层地图就是一块，Nuke 是「下层 B | 上层」。
 *
 * 分栏宽度按两层裁切的宽高比分配（下层很窄、上层很宽），每台相机只框自己那层
 * 的裁切范围。两层都用固定取景：角落态和放大态都铺满各自楼层，不会因为下层
 * 只剩一个人就自动把另一层挤掉，也不随存活玩家平移。
 *
 * `clipPlane` 是给主 3D 场景用的世界空间裁切面（three 的 y = 游戏 z），只筛
 * 3D 人物 / 烟 / 火 / 炸弹 / 弹道等可见物；2D 箭头和炸弹另在 `onFloor` 里筛。
 */
function buildMinimapPanes(radar, w, h, cssW, cssH) {
  const layers = radar?.layers;
  if (!Array.isArray(layers) || layers.length !== 2) {
    return [{
      id: null,
      floor: null,
      x: 0, y: 0, w, h,
      cssW, cssH,
      topInset: 0,
      camera: minimapCamera,
      layer: null,
      clipPlane: null,
    }];
  }

  const totalAspect = layers.reduce((sum, layer) => sum + layer.aspect, 0);
  const thresholdY = radar.lowerBelowZ * SCALE;
  // 与 CSS 的标签 / 收起按钮对应：角落态约 22px，2D 放大态约 34px。
  const bandCss = minimapMode2D ? 34 : 22;
  let x = 0;
  return layers.map((layer, index) => {
    const pw = index === layers.length - 1
      ? w - x
      : Math.max(1, Math.min(w - x - 1, Math.round(w * layer.aspect / totalAspect)));
    const camera = minimapLayerCameras.get(layer.id);
    const topInset = bandCss * (h / Math.max(cssH, 1));
    if (camera) frameLayerCamera(camera, radarLayerRect(radar, layer), pw, h, topInset);
    const isLower = layer.id === 'lower';
    const clipPlane = new THREE.Plane(
      new THREE.Vector3(0, isLower ? -1 : 1, 0),
      isLower ? thresholdY : -thresholdY,
    );
    const pane = {
      id: layer.id,
      floor: layer.id,
      x, y: 0, w: pw, h,
      cssW, cssH,
      topInset,
      camera,
      layer,
      clipPlane,
    };
    x += pw;
    return pane;
  });
}

/**
 * 渲染小地图：底图（雷达图 / OBJ 俯视）+ 2D 叠加层上的玩家箭头和炸弹标记。
 */
export function renderMinimap(playerStates, teams, bombPos) {
  if (!minimapRenderer || !minimapCamera) return;

  const radar = currentMinimapRadar();
  syncMinimapLayout(radar);
  ensureMinimapCameras(radar);
  const css = syncMinimapCanvasSize();
  if (!css) return;                       // #app 还藏着，没有可量的尺寸

  const zoomMap = radar?.map ?? '';
  if (zoomMap !== mmZoomMap) {
    mmZoomMap = zoomMap;
    resetMinimapZoom();
    mmSnapNext = true;
  }

  const w = minimapRenderer.domElement.width;
  const h = minimapRenderer.domElement.height;
  const layered = !!(radar?.layers?.length === 2);
  const singleManual = !layered && mmSingleZoom > MM_MIN_ZOOM + 1e-3;

  // ── 取景 ──────────────────────────────────────────────────────────────
  // Nuke 双层分栏的取景在 buildMinimapPanes 里按各层裁切固定好；单层地图沿用
  // 原来的「角落跟存活玩家缩放 / 2D 回放锁整张图」逻辑。
  if (layered) {
    mmSnapNext = false;
  } else if (singleManual) {
    // 滚轮缩放后把取景锁定在光标周围，直到滚回 1×。不再跟着存活玩家移动，
    // 否则用户刚放大看清的位置会被下一帧的自动跟随挪走。
  } else if (minimapMode2D) {
    // 2D 回放：整张地图、固定不动。这一档是「看回放」，位置关系要的是稳定参照 ——
    // 跟着存活玩家缩放 / 平移的话，每换一个采样点地图就自己动一下。
    const ext = mapExtent();
    if (ext) {
      // 方块面板：取长边，短边自然留白，整张图一定装得下
      mmTargetSpan = Math.max(ext.zMax - ext.zMin, ext.xMax - ext.xMin) * 1.02;
      mmTargetCenter.set((ext.zMin + ext.zMax) / 2, (ext.xMin + ext.xMax) / 2);
    }
  } else {
    const alivePositions = [];
    for (let i = 0; i < playerStates.length; i++) {
      const s = playerStates[i];
      if (!s || !s.alive) continue;
      const pos = gameToThree(s.x, s.y, s.z);
      alivePositions.push({ x: pos.x, z: pos.z });
    }
    if (bombPos) {
      const bp = gameToThree(bombPos[0], bombPos[1], bombPos[2]);
      alivePositions.push({ x: bp.x, z: bp.z });
    }

    if (alivePositions.length > 0) {
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (const p of alivePositions) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.z < minZ) minZ = p.z;
        if (p.z > maxZ) maxZ = p.z;
      }
      const span = Math.max(maxX - minX, maxZ - minZ, 15) * 1.4;
      // 取景中心记成 (z, x)：屏幕右 = +z、上 = +x（见相机基的注释）
      if (cameraMode === 'first' && focusedPlayerIdx >= 0) {
        const fp = playerStates[focusedPlayerIdx];
        if (fp && fp.alive) {
          const fpos = gameToThree(fp.x, fp.y, fp.z);
          mmTargetCenter.set(fpos.z, fpos.x);
        } else {
          mmTargetCenter.set((minZ + maxZ) / 2, (minX + maxX) / 2);
        }
      } else {
        mmTargetCenter.set((minZ + maxZ) / 2, (minX + maxX) / 2);
      }
      mmTargetSpan = span;
    } else {
      mmTargetSpan = 60; mmTargetCenter.set(0, 0);
    }
  }

  if (!layered) {
    if (singleManual) {
      // 手动缩放：mmSingleSpanX 是垂直（世界 x）视野，水平按画布宽高比展开。
      const halfSpan = mmSingleSpanX / 2;
      const hsx = halfSpan * (w / h);
      minimapCamera.left = mmSingleCenter.x - hsx;
      minimapCamera.right = mmSingleCenter.x + hsx;
      minimapCamera.bottom = mmSingleCenter.y - halfSpan;
      minimapCamera.top = mmSingleCenter.y + halfSpan;
      minimapCamera.updateProjectionMatrix();
    } else {
      if (mmSnapNext) {
        // 刚切档：直接落位，别让地图自己滑一段（切过去的第一帧就是最终取景）
        mmCurSpan = mmTargetSpan;
        mmCurCenter.copy(mmTargetCenter);
        mmSnapNext = false;
      } else {
        mmCurCenter.x += (mmTargetCenter.x - mmCurCenter.x) * 0.08;   // z
        mmCurCenter.y += (mmTargetCenter.y - mmCurCenter.y) * 0.08;   // x
        mmCurSpan += (mmTargetSpan - mmCurSpan) * 0.08;
      }

      const halfSpan = mmCurSpan / 2;
      const hsx = halfSpan * (w / h);
      minimapCamera.left   = mmCurCenter.x - hsx;          // 水平轴 = z
      minimapCamera.right  = mmCurCenter.x + hsx;
      minimapCamera.bottom = mmCurCenter.y - halfSpan;     // 垂直轴 = x
      minimapCamera.top    = mmCurCenter.y + halfSpan;
      minimapCamera.updateProjectionMatrix();
    }
  }

  const panes = buildMinimapPanes(radar, w, h, css.cssW, css.cssH);
  // Nuke 各层的手动缩放是在基础取景上的比例 / 归一化中心。必须在
  // frameLayerCamera 之后应用；图层底图裁切矩形仍来自 layer，不随缩放变化。
  if (layered) {
    for (const pane of panes) {
      const state = mmLayerZoom.get(pane.id);
      const cam = pane.camera;
      if (!state || !cam || state.zoom <= 1.0001) continue;
      const baseLeft = cam.left;
      const baseRight = cam.right;
      const baseTop = cam.top;
      const baseBottom = cam.bottom;
      const baseSpanZ = baseRight - baseLeft;
      const baseSpanX = baseTop - baseBottom;
      const spanZ = baseSpanZ / state.zoom;
      const spanX = baseSpanX / state.zoom;
      const centerZ = baseLeft + state.u * baseSpanZ;
      const centerX = baseTop - state.v * baseSpanX;
      cam.left = Math.min(baseRight - spanZ, Math.max(baseLeft, centerZ - spanZ / 2));
      cam.right = cam.left + spanZ;
      cam.top = Math.min(baseTop, Math.max(baseBottom + spanX, centerX + spanX / 2));
      cam.bottom = cam.top - spanX;
      cam.updateProjectionMatrix();
    }
  }
  mmLastOverlayLayout = {
    cssW: css.cssW,
    cssH: css.cssH,
    panes: panes.map((pane) => ({
      id: pane.id,
      cssX: (pane.x / Math.max(1, w)) * css.cssW,
      cssW: (pane.w / Math.max(1, w)) * css.cssW,
    })),
  };
  const layout = {
    ...css,
    lowerBelowZ: layered ? radar.lowerBelowZ : null,
    panes,
  };

  // 标记的屏幕上大小是固定的（画在 2D 叠加层上，按像素写死），所以这里不需要
  // 再按取景缩放去补偿。

  // 有官方雷达图时：把 OBJ 藏掉，先在独立的雷达 scene 里铺各层底图，再渲染
  // 人物 / 道具；双层模式的主场景用世界空间 clipping plane 筛楼层。没有雷达图时
  // 退回原来的「OBJ 俯视 + 高程灰阶」，老地图 / 没抽资产的环境照样能用。
  const origBg = scene.background;
  const origFog = scene.fog;
  const useRadar = !!(radar && radar.texture);
  const sceneGrid = useRadar ? scene.getObjectByName('scene-grid') : null;
  // 图权是主视图的透明叠层，不是小地图的底层数据；小地图期间先藏掉，画完再恢复。
  const mapControlLayer = scene.getObjectByName('map-control-layer');
  const mapControlWasVisible = mapControlLayer ? mapControlLayer.visible : false;
  const mapGroupWasVisible = mapGroup.visible;
  const sceneGridWasVisible = sceneGrid ? sceneGrid.visible : false;
  if (mapControlLayer) mapControlLayer.visible = false;

  if (useRadar) {
    const mesh = ensureRadarMesh(radar);
    mesh.visible = true;
    if (!layered) {
      const tex = pickRadarTexture(radar, playerStates, cameraMode === 'first' ? focusedPlayerIdx : -1);
      if (mesh.material.map !== tex) {
        mesh.material.map = tex;
        mesh.material.needsUpdate = true;
      }
    }
    mapGroup.visible = false;
    if (sceneGrid) sceneGrid.visible = false;

    const r = minimapRenderer;
    const prevAutoClear = r.autoClear;
    const prevScissorTest = r.getScissorTest();
    const prevViewport = r.getViewport(new THREE.Vector4());
    const prevScissor = r.getScissor(new THREE.Vector4());
    const prevClearColor = r.getClearColor(new THREE.Color());
    const prevClearAlpha = r.getClearAlpha();
    const prevClippingPlanes = r.clippingPlanes;
    scene.background = null;
    scene.fog = null;
    try {
      r.autoClear = false;
      r.setScissorTest(false);
      r.setViewport(0, 0, w, h);
      r.setClearColor(0x1a2a3a, 1);
      r.clear(true, true, true);

      for (const pane of panes) {
        r.setViewport(pane.x, pane.y, pane.w, pane.h);
        r.setScissor(pane.x, pane.y, pane.w, pane.h);
        r.setScissorTest(true);

        // 底图不裁切：每层先铺自己的整张裁切；下层 B 的底图平面也在世界 y≈0，
        // 若跟着主场景一起裁会被「只留下层」的平面切掉。
        r.clippingPlanes = [];
        if (layered && pane.layer) {
          if (mesh.material.map !== pane.layer.texture) {
            mesh.material.map = pane.layer.texture;
            mesh.material.needsUpdate = true;
          }
        }
        r.render(minimapRadarScene, pane.camera);

        // 人物 / 烟 / 火 / 炸弹等 3D 物件按楼层裁切，只让小地图那一趟生效。
        r.clippingPlanes = pane.clipPlane ? [pane.clipPlane] : [];
        if (minimapPassHook) minimapPassHook(true);
        try {
          r.render(scene, pane.camera);
        } finally {
          if (minimapPassHook) minimapPassHook(false);
        }
      }
    } finally {
      r.clippingPlanes = prevClippingPlanes;
      r.setScissorTest(prevScissorTest);
      r.setViewport(prevViewport.x, prevViewport.y, prevViewport.z, prevViewport.w);
      r.setScissor(prevScissor.x, prevScissor.y, prevScissor.z, prevScissor.w);
      r.setClearColor(prevClearColor, prevClearAlpha);
      r.autoClear = prevAutoClear;
      mapGroup.visible = mapGroupWasVisible;
      if (sceneGrid) sceneGrid.visible = sceneGridWasVisible;
      if (mapControlLayer) mapControlLayer.visible = mapControlWasVisible;
      scene.background = origBg;
      scene.fog = origFog;
    }
  } else {
    // 没有官方雷达资产时的旧画法：OBJ 俯视 + 高程灰阶。
    scene.background = new THREE.Color(0x1a2a3a);
    scene.fog = null;
    applyMinimapMapStyle();
    try {
      if (minimapPassHook) minimapPassHook(true);
      minimapRenderer.render(scene, minimapCamera);
    } finally {
      if (minimapPassHook) minimapPassHook(false);
      restoreMapStyle();
      if (mapControlLayer) mapControlLayer.visible = mapControlWasVisible;
      scene.background = origBg;
      scene.fog = origFog;
    }
  }

  // ── 标记画到 2D 叠加层 ───────────────────────────────────────────────
  // 底图渲染完之后再画，读代码时顺序就是「先底图、再标记」；两块画布本来就是分开的
  // （`#minimap-overlay` 在 DOM 里排在 `#minimap-canvas` 后面），所以这里只是叙事顺序。
  drawMinimapMarkers(playerStates, teams, bombPos, w, h, layout);
}

export function focusOn(pos) {
  controls.target.copy(pos);
  if (cameraMode === 'orbit') controls.update();
}

/** Get current camera mode label */
export function getCameraModeLabel() {
  switch (cameraMode) {
    case 'orbit': return 'Orbit (Free)';
    case 'fly':   return 'WASD Fly';
    case 'first': return '1st Person';
    case 'third': return '3rd Person';
  }
}
