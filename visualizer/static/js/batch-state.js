/**
 * Demo 库批次的状态推导：纯函数，不碰 DOM、不发请求。
 *
 * 回放页对批次只做三个决定：下拉里每场显示什么、要不要自动开播、还要不要继续
 * 轮询。以前这三个判断散在 `main.js` 的 `initBatch` / `refreshBatch` 里，各写
 * 一份"有没有就绪"，于是有三种错法（issue #19）：
 *
 *   1. 批次失效时没人终止，外层代码回落到上一场回放会话；
 *   2. 所有场次都提取失败时，前端仍当成"还在提取"，永远转圈；
 *   3. 首场"之后就绪"时，每轮刷新都重新载入同一场（没人记住已经开过播）。
 *
 * 把判断收进来之后，`main.js` 只执行它给的 `{ autoLoad, pending, problem }`，
 * 三个场景都能用一个纯函数测出来（见 visualizer/tests/test_batch_state.mjs）。
 */

/** 一场比赛在批次里的位置：能播 / 还在排队 / 不会再变。 */
export const READY = 'ready';
export const PENDING = 'pending';
export const FAILED = 'failed';

/**
 * 单场状态。
 *
 * 服务端（`app/api.py` 的 `_batch_view`）给了没有歧义的 `state`；这里保留
 * `status` / `ready` 的兜底，是为了旧响应和测试里的假数据也能用。
 */
export function itemState(item) {
  if (!item) return PENDING;
  if (item.ready) return READY;
  if (item.state === READY || item.state === FAILED) return item.state;
  return item.status === 'error' ? FAILED : PENDING;
}

/**
 * 一批条目 → 这一屏该做什么。
 *
 * @param {Array<object>} items `/api/library/batch/<id>` 的 `items`
 * @param {{loaded?: boolean, autoplayDone?: boolean}} [opts]
 *   `loaded`       已经有一场在播（别让批次再盖掉用户正在看的回放）
 *   `autoplayDone` 这一屏已经自动开过一次播
 * @returns {{pending: boolean, problem: ''|'empty'|'failed',
 *            autoLoad: object|null, ready: Array<object>, failed: Array<object>}}
 *   `pending` 还要不要继续轮询；`problem` 非空 = 这个批次到此为止，该停在空态；
 *   `autoLoad` 现在该自动开播的那一场（每屏最多给一次）。
 */
export function batchAction(items, opts = {}) {
  const list = Array.isArray(items) ? items : [];
  const states = list.map(itemState);
  const ready = list.filter((_, i) => states[i] === READY);
  const failed = list.filter((_, i) => states[i] === FAILED);
  const pending = states.includes(PENDING);
  // 一场都播不了、也不会再有变化 → 这个批次已经没救了；有别的东西还在排队就等着。
  const problem = !list.length
    ? 'empty'
    : (ready.length || pending ? '' : 'failed');
  const autoLoad = (opts.loaded || opts.autoplayDone) ? null : (ready[0] || null);
  return { pending, problem, autoLoad, ready, failed };
}
