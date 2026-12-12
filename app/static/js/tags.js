/**
 * 标签编辑：chip 列表 + 一个行内输入框。
 *
 * 交互（常见的 tag input，加上用户点名要的几条）：
 *
 * * 输入文字 → **回车**（或逗号）变成 chip，输入框清空，可以接着输下一个；
 * * **退格** 先删输入框里的字；输入框空了再按，删掉最后一个 chip；
 * * 点 chip 的 **×** 删掉它；点 chip **其它位置** 进入这颗 chip 的文字编辑，
 *   光标可以用左右键移动，回车落盘、Esc 放弃；
 * * **Esc**（在末尾输入框里）取消整次编辑，**失焦**保存。
 *
 * 一个容易踩的坑：删除 / 切换都是在事件冒泡途中改 DOM，点中的那个 chip 已经被
 * 换掉了。所以 chip 上的点击一律 `stopPropagation()`，不让外层"点标签 = 筛选"
 * 的委托接住；删除 / 编辑也都按 **标签文本** 重新定位，不依赖旧下标。
 *
 * 颜色：同一个标签在任何卡片上都是同一个颜色（集合不变时刷新也一致）。色相**按库里标签集合
 * 的字母序预分配**（`seedTagColors`），相邻两个差 137.5°（黄金角），所以
 * "1"~"8" 这种短标签也不会挤成一片同色；新标签顺着同一序列拿下一个色相。
 */

//: 和服务端 `db.normalize_tags` 的 TAG_LIMIT / TAG_MAX_CHARS 对齐。
const MAX_TAGS = 16;
const MAX_CHARS = 24;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/** FNV-1a 32 位。用来给饱和度 / 亮度取一点变化，不参与色相。 */
function hash32(text) {
  let h = 2166136261;
  const s = String(text || '');
  for (let i = 0; i < s.length; i += 1) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

//: 标签 → 色相。**按出现顺序分配，不是按文本哈希**：黄金角让相邻分配的两个
//: 标签差 137.5°，8 个标签也不会撞成一片同色（纯哈希在 "1"~"8" 上实测会撞）。
//: 同一个标签（大小写不敏感）在同一个页面里始终同一个颜色，跨卡片一致。
const tagHues = new Map();
let nextHue = 12;

/** 标签 → 色相（0~359）。首次出现时分配，之后固定。 */
export function tagHue(tag) {
  const key = String(tag || '').toLowerCase();
  let hue = tagHues.get(key);
  if (hue == null) {
    hue = Math.round((nextHue * 137.508) % 360);
    nextHue += 1;
    tagHues.set(key, hue);
  }
  return hue;
}

/**
 * 用库里的**全部标签**重排一次颜色：按字母序分配，和卡片渲染顺序无关。
 *
 * 为什么需要：只按"第一次渲染到哪张卡"分配的话，筛选一次 / 刷新一次，同一个
 * 标签可能换颜色。库里所有标签的集合是稳定输入（`/api/library/stats` 的
 * `tags`），拿它当种子，颜色就只跟标签本身有关。
 */
export function seedTagColors(tags = []) {
  const keys = [...new Set(tags.map((tag) => String(tag || '').toLowerCase()))]
    .filter(Boolean)
    .sort();
  tagHues.clear();
  nextHue = 12;
  for (const key of keys) {
    tagHues.set(key, Math.round((nextHue * 137.508) % 360));
    nextHue += 1;
  }
}

/** 标签 → 三个 CSS 变量（色相 / 饱和度 / 亮度）。 */
export function tagStyle(tag) {
  const hue = tagHue(tag);
  const h = hash32(tag);
  const sat = 78 + (h % 10);          // 78~87%，深色底上更"跳"一点
  const light = 70 + ((h >>> 8) % 8); // 70~77%
  return `--tag-hue:${hue};--tag-sat:${sat}%;--tag-light:${light}%`;
}

/**
 * 一个 chip 的 HTML。
 *
 * `editing` 为真时带删除标记（×）和 `data-index`（这时点 chip 主体是"编辑这颗"，
 * 点 × 才是删）。查看态不带 ×（那时点 chip 是筛选），也不带 index。
 */
export function chipHTML(tag, editing = false, title = '', index = -1) {
  return `<button type="button" class="tag-chip${editing ? ' editing' : ''}"`
    + ` data-tag="${esc(tag)}" style="${tagStyle(tag)}"`
    + `${editing && index >= 0 ? ` data-index="${index}"` : ''}`
    + `${title ? ` title="${esc(title)}"` : ''}>${esc(tag)}`
    + `${editing ? '<span class="tag-x" data-remove="1" aria-hidden="true">×</span>' : ''}`
    + '</button>';
}

/** 正在改名的那颗 chip：和 chip 一样高的一颗输入框。 */
function chipEditHTML(tag) {
  return `<input class="tag-input chip-edit" type="text" value="${esc(tag)}"`
    + ' spellcheck="false" autocomplete="off">';
}

/**
 * 把 `host` 换成一个标签编辑器。
 *
 * @param {HTMLElement} host 原来的标签行（会被替换掉）
 * @param {object} opts
 *   `tags` 初始标签、`placeholder` / `emptyText` 输入框提示、`maxTags` /
 *   `maxLength` 上限、`onDone({tags, cancelled})` 结束回调（只调一次）。
 * @returns {{focus: function, tags: function}}
 */
export function mountTagEditor(host, opts = {}) {
  const {
    tags = [],
    placeholder = '',
    emptyText = '',
    maxTags = MAX_TAGS,
    maxLength = MAX_CHARS,
    onDone = () => {},
  } = opts;

  let list = tags.slice();
  let editing = -1;      // 正在改名的那颗 chip 的下标；-1 = 没有
  let done = false;

  const editor = document.createElement('div');
  editor.className = 'tag-editor';
  const chips = document.createElement('span');
  chips.className = 'tag-chips';
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'tag-input';
  input.autocomplete = 'off';
  input.spellcheck = false;
  // 量一颗 chip 输入框该多宽：同一个字体的隐藏 span，比按字符数估算准。
  const ruler = document.createElement('span');
  ruler.className = 'tag-measure';
  editor.append(chips, input, ruler);
  host.replaceWith(editor);

  const sizeChipInput = (el) => {
    ruler.textContent = el.value || '';
    el.style.width = `${Math.min(280, Math.max(64, ruler.offsetWidth + 28))}px`;
  };

  const finish = (cancelled) => {
    if (done) return;
    if (editing >= 0) commitChip(false);
    done = true;
    onDone({ tags: list.slice(), cancelled });
  };

  // ── 渲染 ────────────────────────────────────────────────────────────
  //
  // 每颗 chip 的监听器都闭包住"自己"这个元素，回调里先确认它还是当前那颗
  // （`chips.querySelector('.chip-edit') === el`）：提交 / 取消会整块重画，
  // 被移除的 input 还会再触发一次 blur，不挡住就会把编辑器一起关掉。
  const render = () => {
    chips.innerHTML = list.map((tag, i) =>
      (i === editing ? chipEditHTML(tag) : chipHTML(tag, true, '', i))).join('');
    input.placeholder = list.length ? placeholder : (emptyText || placeholder);

    if (editing < 0) return;
    const el = chips.querySelector('.chip-edit');
    if (!el) return;
    el.addEventListener('input', () => sizeChipInput(el));
    el.addEventListener('keydown', (ev) => onChipKey(ev, el));
    el.addEventListener('blur', (ev) => {
      if (editing < 0 || chips.querySelector('.chip-edit') !== el) return;
      const inside = ev.relatedTarget && editor.contains(ev.relatedTarget);
      commitChip(false);
      if (!inside) finish(false);
    });
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
    sizeChipInput(el);
  };

  // ── 增 / 删 / 改 ───────────────────────────────────────────────────

  /** 把 `raw` 拆成标签加进来（逗号当分隔符，和旧粘贴习惯兼容）。 */
  const add = (raw) => {
    const parts = String(raw || '').replace(/，/g, ',').split(',');
    let changed = false;
    for (const part of parts) {
      const tag = part.trim().slice(0, maxLength);
      if (!tag || list.length >= maxTags) continue;
      if (list.some((x) => x.toLowerCase() === tag.toLowerCase())) continue;
      list.push(tag);
      changed = true;
    }
    if (changed) render();
    return changed;
  };

  /** 落盘正在改的那颗。`focusTrailing` 为真时把焦点送回末尾输入框。 */
  const commitChip = (focusTrailing = false) => {
    if (editing < 0) return;
    const index = editing;
    const el = chips.querySelector('.chip-edit');
    editing = -1;
    if (el) {
      const text = el.value.trim().slice(0, maxLength);
      if (!text) {
        list.splice(index, 1);
      } else if (list.some((x, i) => i !== index && x.toLowerCase() === text.toLowerCase())) {
        list.splice(index, 1);          // 改成和别的标签重名 = 合并成那一个
      } else {
        list[index] = text;
      }
    }
    render();
    if (focusTrailing) input.focus();
  };

  /** 按文本定位再删：事件冒泡途中 DOM 已经换过，旧下标不可信。 */
  const removeTag = (tag) => {
    const idx = list.findIndex((x) => x.toLowerCase() === String(tag).toLowerCase());
    if (idx < 0) return;
    list.splice(idx, 1);
    render();
  };

  const startChipEdit = (tag) => {
    const idx = list.indexOf(tag);
    if (idx < 0 || idx === editing) return;
    if (editing >= 0) commitChip(false);
    const again = list.indexOf(tag);
    if (again < 0) return;
    editing = again;
    render();
  };

  // ── 事件 ────────────────────────────────────────────────────────────

  const onChipKey = (ev, el) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      commitChip(true);
    } else if (ev.key === 'Escape') {
      ev.preventDefault();
      editing = -1;
      render();
      input.focus();
    } else if (ev.key === 'Backspace' && el.value === '') {
      ev.preventDefault();
      const idx = editing;
      editing = -1;
      if (idx >= 0) list.splice(idx, 1);
      render();
      input.focus();
    }
  };

  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      if (input.value.trim()) {
        add(input.value);
        input.value = '';
      } else {
        input.blur();               // 空回车 = 收工
      }
    } else if (ev.key === ',' || ev.key === '，') {
      ev.preventDefault();          // 逗号 = 回车：粘贴 "a,b" 也不会变成一颗带逗号的标签
      add(input.value);
      input.value = '';
    } else if (ev.key === 'Backspace' && !input.value && list.length) {
      ev.preventDefault();          // 输入框空了，退格删最后一个标签
      list.pop();
      render();
    } else if (ev.key === 'Escape') {
      ev.preventDefault();
      finish(true);
    }
  });

  input.addEventListener('blur', (ev) => {
    // 点到编辑器内部（chip / ×）不算离开：那时焦点还在这一块里。
    if (ev.relatedTarget && editor.contains(ev.relatedTarget)) return;
    finish(false);
  });

  // × 用 mousedown 挡住默认行为，焦点留在原处，不会先触发一次 blur 提交。
  chips.addEventListener('mousedown', (ev) => {
    if (ev.target.closest('[data-remove]')) ev.preventDefault();
  });

  chips.addEventListener('click', (ev) => {
    const remove = ev.target.closest('[data-remove]');
    const chip = ev.target.closest('.tag-chip');
    if (!remove && !chip) return;
    // 关键：别让外层"点 chip = 按它筛选"的委托接住这一次点击。
    ev.preventDefault();
    ev.stopPropagation();
    if (remove) {
      const tag = remove.closest('.tag-chip')?.dataset.tag;
      if (editing >= 0) commitChip(false);
      if (tag) removeTag(tag);
      return;
    }
    startChipEdit(chip.dataset.tag);
  });

  // 点 chip 之间的空白回到末尾输入框；正在改名的那颗先落盘。
  editor.addEventListener('mousedown', (ev) => {
    if (ev.target === editor || ev.target === chips) {
      ev.preventDefault();
      if (editing >= 0) commitChip(false);
      input.focus();
    }
  });

  render();
  input.focus();
  return { focus: () => input.focus(), tags: () => list.slice() };
}
