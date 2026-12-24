/**
 * player-loadout.js — 玩家面板的装备分组（纯函数，不 import three / DOM）。
 *
 * `inventory` 来自 .csz，是去重后的显示名列表（和 `weaponName(idx)` 一致）。
 * 面板上按参考 UI 的读法把它分成四组：
 *
 *   primary    主武器（步枪 / 狙击枪 / 冲锋枪 / 霰弹枪 / 机枪）
 *   secondary  副武器（手枪）
 *   knife      近战（所有刀；demo 的显示名没有统一的 "Knife" 前缀）
 *   utility    投掷物 + C4 / Zeus / Medi-Shot，放同一组
 *
 * 注意 `knife_t` / `knife_stiletto` / `mp5sd` 这类内部名也会出现在旧 .csz 的
 * weapons 表里：分类必须按名字判断，不能假设一定拿得到皮肤化的显示名。
 */

export const PRIMARY_NAMES = new Set([
  'AK-47', 'AUG', 'AWP', 'FAMAS', 'G3SG1', 'Galil AR',
  'M249', 'M4A1-S', 'M4A4', 'MAC-10', 'MAG-7', 'MP5-SD', 'MP7', 'MP9',
  'Negev', 'Nova', 'P90', 'PP-Bizon', 'SCAR-20', 'SG 553', 'SSG 08',
  'Sawed-Off', 'UMP-45', 'XM1014',
]);

export const SECONDARY_NAMES = new Set([
  'CZ75 Auto', 'Desert Eagle', 'Dual Berettas', 'Five-SeveN', 'Glock-18',
  'P2000', 'P250', 'R8 Revolver', 'Tec-9', 'USP-S',
]);

export const UTILITY_NAMES = new Set([
  'Decoy Grenade', 'Flashbang', 'High Explosive Grenade', 'Incendiary Grenade',
  'Molotov', 'Smoke Grenade', 'Zeus x27', 'C4 Explosive', 'Medi-Shot',
]);

/** 道具组内的固定顺序：闪光/烟/火/雷，再 C4。和游戏里读装备的直觉一致。 */
const UTILITY_ORDER = [
  'Flashbang', 'Smoke Grenade', 'High Explosive Grenade', 'Incendiary Grenade',
  'Molotov', 'Decoy Grenade', 'Zeus x27', 'C4 Explosive', 'Medi-Shot',
];

const KNIFE_RE = /(?:knife|bayonet|karambit|daggers)(?:_|$)/i;

/** 去掉空白和最常见的 `weapon_` 前缀；旧数据里还有 knife_stiletto / mp5sd 这种内部名。 */
function normalized(name) {
  return String(name ?? '').trim().replace(/^weapon_/i, '');
}

/**
 * 一个显示名属于哪一组；认不出（包括 "World" / "—"）返回 null。
 *
 * 未知名字不强行塞进 primary：宁可少画一个，也不要凭猜测把道具当成枪。
 */
export function equipmentKind(name) {
  const n = normalized(name);
  if (!n || n === '—' || /^world$/i.test(n)) return null;
  if (n === 'knife' || n === 'knife_t' || KNIFE_RE.test(n)) return 'knife';
  if (SECONDARY_NAMES.has(n)) return 'secondary';
  if (UTILITY_NAMES.has(n)) return 'utility';
  if (PRIMARY_NAMES.has(n)) return 'primary';
  // 数据里存在过的内部短名（demoparser2 偶尔给这种写法）
  if (n === 'mp5sd') return 'primary';
  return null;
}

function utilityRank(name) {
  const i = UTILITY_ORDER.indexOf(name);
  return i < 0 ? UTILITY_ORDER.length : i;
}

/**
 * 分组并去重。当前武器即使没出现在 inventory 里也会补进来（旧文件可能没存
 * inventory；这时至少还能看到手里这把，标成当前使用）。
 *
 * @param {Iterable<string>} inventory 显示名列表
 * @param {string} [currentName] 当前手持武器显示名
 * @returns {{primary: string[], secondary: string[], knife: string[], utility: string[]}}
 */
export function buildPlayerLoadout(inventory, currentName = '') {
  const out = { primary: [], secondary: [], knife: [], utility: [] };
  const seen = new Set();

  const add = (raw) => {
    const n = normalized(raw);
    if (!n || seen.has(n)) return;
    const kind = equipmentKind(n);
    if (!kind) return;
    seen.add(n);
    out[kind].push(n);
  };

  for (const name of inventory || []) add(name);
  add(currentName);
  out.utility.sort((a, b) => utilityRank(a) - utilityRank(b) || a.localeCompare(b));
  return out;
}

/** 分组后有没有东西可画。 */
export function hasLoadout(loadout) {
  return !!(loadout && (
    loadout.primary.length || loadout.secondary.length
    || loadout.knife.length || loadout.utility.length
  ));
}
