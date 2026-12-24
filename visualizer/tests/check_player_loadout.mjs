#!/usr/bin/env node
/**
 * check_player_loadout.mjs — 玩家面板的装备分组（纯逻辑，不需要服务器 / 浏览器）。
 *
 * 钉住两件容易悄悄错的事：
 *   * map.json 里的每个武器 / 道具名都能归类（漏一个就只是图标无声消失）；
 *   * 主武器 / 副武器 / 刀 / 道具+C4 的分组、顺序、去重，以及旧数据没
 *     inventory 时把当前武器补进来。
 */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildPlayerLoadout, equipmentKind, hasLoadout,
} from '../static/js/player-loadout.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
let failed = 0;
function check(name, cond, detail = '') {
  console.log(`  ${cond ? 'ok  ' : 'FAIL'} ${name}${!cond && detail ? `   ${detail}` : ''}`);
  if (!cond) failed++;
}
function eq(a, b) { return JSON.stringify(a) === JSON.stringify(b); }

console.log('\n=== weapon icon table ===');
const iconMap = JSON.parse(readFileSync(join(ROOT, 'static/assets/weapon_icons/map.json'), 'utf8'));
const names = Object.keys(iconMap);
const unclassified = names.filter((n) => !equipmentKind(n));
check(`all ${names.length} icon names classify`, unclassified.length === 0, unclassified.join(', '));
check('C4 is utility (not a gun)', equipmentKind('C4 Explosive') === 'utility');
check('Zeus is utility (not a pistol)', equipmentKind('Zeus x27') === 'utility');
check('knife names cover every icon-table knife', names.filter((n) => /knife|bayonet|karambit|daggers/i.test(n))
  .every((n) => equipmentKind(n) === 'knife'));
check('internal knife / mp5 names still classify',
  equipmentKind('knife_t') === 'knife'
  && equipmentKind('knife_stiletto') === 'knife'
  && equipmentKind('mp5sd') === 'primary');
check('World / dash / empty are ignored',
  equipmentKind('World') === null && equipmentKind('—') === null && equipmentKind('') === null);

console.log('\n=== grouping and ordering ===');
const g = buildPlayerLoadout(
  ['C4 Explosive', 'Flashbang', 'Smoke Grenade', 'AK-47', 'Glock-18', 'Karambit', 'AK-47'],
  'Glock-18',
);
check('primary', eq(g.primary, ['AK-47']), JSON.stringify(g));
check('secondary', eq(g.secondary, ['Glock-18']), JSON.stringify(g));
check('knife', eq(g.knife, ['Karambit']), JSON.stringify(g));
check('utility order: flash, smoke, C4', eq(g.utility, ['Flashbang', 'Smoke Grenade', 'C4 Explosive']),
  JSON.stringify(g.utility));
check('duplicates removed', g.primary.length === 1 && g.secondary.length === 1);

const currentOnly = buildPlayerLoadout([], 'AK-47');
check('missing inventory still shows the current weapon',
  eq(currentOnly.primary, ['AK-47']) && hasLoadout(currentOnly), JSON.stringify(currentOnly));
const bad = buildPlayerLoadout(['World', '—'], '');
check('junk-only loadout is empty', !hasLoadout(bad), JSON.stringify(bad));

console.log(`\n${failed ? 'FAILED' : 'ok'} — ${failed} failed`);
process.exit(failed ? 1 : 0);
