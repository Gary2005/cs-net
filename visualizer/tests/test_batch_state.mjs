#!/usr/bin/env node
/**
 * test_batch_state.mjs — 回放页「批次」状态机（issue #19）。
 *
 * 为什么需要这个测试：`main.js` 里批次相关的那几条路径都是"每 2.5 s 刷新一次"
 * 的循环，错了不会报错，只会表现为**页面永远转圈**或者**反复载入同一场**。三种
 * 已知错法（见 `batch-state.js` 文件头）都发生在两个布尔值没被记住上：
 * 那场是不是已经开播过、这个批次是不是已经不会再变化。
 *
 * `visualizer/tests/test_player_stats.mjs` 那种要服务端 + Chrome 的端到端测试
 * 只能覆盖其中一半，所以判断逻辑单独放成纯函数，这里直接喂假条目。
 *
 * 纯 node，不需要浏览器 / 服务器 / demo：
 *
 *     node visualizer/tests/test_batch_state.mjs
 */
import { batchAction, itemState, READY, PENDING, FAILED } from '../static/js/batch-state.js';

let passed = 0, failed = 0;
function check(name, ok, detail = '') {
  if (ok) { passed++; console.log(`  ok   ${name}`); }
  else { failed++; console.log(`  FAIL ${name}${detail ? '   ' + detail : ''}`); }
}

const ready = (path) => ({ ready: true, state: READY, csz_path: path, name: path });
const pending = (name, status = 'extracting') => ({ ready: false, state: PENDING, status, name });
const dead = (name, why = null) => ({ ready: false, state: FAILED, status: 'error', name, error_msg: why });

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nA. 单场状态：ready 优先，failed 是终态');

{
  check('ready=true 就是能播（哪怕状态字段还没跟上）', itemState(ready('a')) === READY);
  check('state=failed → 失败', itemState(dead('a')) === FAILED);
  check('只有 status=error 也算失败（老响应兜底）',
    itemState({ ready: false, status: 'error' }) === FAILED);
  check('还在提取 → pending', itemState(pending('a')) === PENDING);
  check('discovered（还没排上队）→ pending',
    itemState({ ready: false, status: 'discovered' }) === PENDING);
  check('null 条目当 pending 处理，不抛异常', itemState(null) === PENDING);
}

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nB. 批次失效 / 空：停在空态，不再轮询');

{
  for (const [label, items] of [['null', null], ['空数组', []]]) {
    const act = batchAction(items, { loaded: false, autoplayDone: false });
    check(`${label} → problem=empty`, act.problem === 'empty', act.problem);
    check(`${label} → 不再轮询`, act.pending === false);
    check(`${label} → 没有可自动开播的`, act.autoLoad === null);
  }
}

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nC. 全部提取失败：结束等待（#19 第二条）');

{
  const items = [dead('a', '源文件不存在'), dead('b')];
  const act = batchAction(items, { loaded: false, autoplayDone: false });
  check('problem=failed', act.problem === 'failed', act.problem);
  check('不再轮询（不会再无限转圈）', act.pending === false);
  check('没有可自动开播的', act.autoLoad === null);
  check('两条都记进 failed（空态里要报场数 / 原因）', act.failed.length === 2);
}

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nD. 还在提取：继续轮询，但不自动开播');

{
  const act = batchAction([pending('a'), pending('b')], { loaded: false, autoplayDone: false });
  check('pending=true', act.pending === true);
  check('problem 为空（不是失败）', act.problem === '', act.problem);
  check('还没就绪就不自动开播', act.autoLoad === null);
}

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nE. 首场就绪：自动开播一次，之后不再抢（#19 第三条）');

{
  // 进页面时一场都没好 → 第一次刷新时首场好了
  let act = batchAction([pending('a'), pending('b')], { loaded: false, autoplayDone: false });
  check('第一轮：没有可开播的', act.autoLoad === null);

  const items = [ready('a'), pending('b')];
  act = batchAction(items, { loaded: false, autoplayDone: false });
  check('首场好了 → 自动开播它', act.autoLoad && act.autoLoad.csz_path === 'a');
  check('其余场次还在提取 → 继续轮询', act.pending === true);

  // 开播过之后，同样的条目再刷新一次：不能再开一遍
  act = batchAction(items, { loaded: false, autoplayDone: true });
  check('已开播过 → 同一场不再重复载入', act.autoLoad === null);

  // 第二场也好了：不打断当前回放
  act = batchAction([ready('a'), ready('b')], { loaded: true, autoplayDone: true });
  check('别的场次就绪 → 不换台', act.autoLoad === null);
  check('全部就绪 → 停止轮询', act.pending === false);
  check('problem 为空', act.problem === '', act.problem);
}

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nF. 已经在播：批次状态变化不能盖掉当前回放');

{
  const act = batchAction([ready('a')], { loaded: true, autoplayDone: false });
  check('loaded=true 时即使没 autoPlayDone 也不开播', act.autoLoad === null);
}

// ═══════════════════════════════════════════════════════════════════════════
console.log('\nG. 混合：有就绪也有失败 → 正常播，不该报错');

{
  const items = [dead('a', 'boom'), ready('b'), pending('c')];
  const act = batchAction(items, { loaded: false, autoplayDone: false });
  check('跳过失败场，自动开播就绪的那场', act.autoLoad && act.autoLoad.csz_path === 'b');
  check('还有在提取的 → 继续轮询', act.pending === true);
  check('不是失败空态', act.problem === '', act.problem);
}

console.log(`\n${failed ? failed + ' FAILED' : `ALL OK (${passed} checks)`}`);
process.exit(failed ? 1 : 0);
