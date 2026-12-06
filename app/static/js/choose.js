/**
 * 选择库页面：最近打开的库、新建库、浏览文件夹。
 *
 * 浏览器拿不到本地路径，所以文件夹是服务端列的（GET /api/libraries/browse），
 * 这里只负责导航和提交。选好之后服务端会把路径常量绑到那个库上，页面跳到
 * /library。
 */
import { t } from '/static/js/i18n/index.js';

const $ = (id) => document.getElementById(id);

const S = { mode: 'open', path: '' };

async function api(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

function say(text) {
  $('msg').textContent = text || '';
}

function renderRecent(items) {
  const box = $('recent');
  box.textContent = '';
  if (!items.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = t('lib.choose.empty');
    box.appendChild(li);
    return;
  }
  for (const item of items) {
    const li = document.createElement('li');
    if (!item.exists) li.classList.add('gone');
    const nm = document.createElement('span');
    nm.className = 'nm';
    nm.textContent = item.name;
    const pt = document.createElement('span');
    pt.className = 'pt';
    pt.textContent = item.path;
    const ct = document.createElement('span');
    ct.className = 'ct';
    ct.textContent = item.exists
      ? (typeof item.demos === 'number' ? t('lib.choose.demos', { n: item.demos }) : '')
      : t('lib.choose.gone');
    li.append(nm, pt, ct);
    li.onclick = () => openLibrary(item.path);
    box.appendChild(li);
  }
}

async function load() {
  try {
    const data = await api('/api/libraries');
    if (data.ready && data.current) {
      // 已经在用一个库：显示出来，顺便允许换到别的库，而不是把人赶回 /library。
      $('current').classList.remove('hidden');
      $('cur-name').textContent = data.current.name;
      $('cur-path').textContent = data.current.root;
    }
    renderRecent(data.recent || []);
  } catch (err) {
    say(err.message);
  }
}

async function openLibrary(path) {
  say(t('lib.choose.opening'));
  try {
    await api('/api/libraries/open', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });
    location.href = '/library';
  } catch (err) {
    say(err.message);
  }
}

async function createLibrary(path) {
  say(t('lib.choose.creating'));
  try {
    await api('/api/libraries/create', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });
    location.href = '/library';
  } catch (err) {
    say(err.message);
  }
}

async function browse(path) {
  try {
    const data = await api(`/api/libraries/browse?path=${encodeURIComponent(path || '')}`);
    S.path = data.path;
    $('browser-path').textContent = data.path || t('lib.choose.drives');
    const list = $('browser-list');
    list.textContent = '';
    if (data.parent) {
      const up = document.createElement('li');
      up.className = 'up';
      up.textContent = '..';
      up.onclick = () => browse(data.parent);
      list.appendChild(up);
    }
    if (!data.entries.length) {
      const li = document.createElement('li');
      li.className = 'empty';
      li.textContent = t('lib.choose.none');
      list.appendChild(li);
    }
    for (const entry of data.entries) {
      const li = document.createElement('li');
      li.textContent = entry.name;
      li.onclick = () => browse(entry.path);
      list.appendChild(li);
    }
  } catch (err) {
    say(err.message);
  }
}

function startBrowser(mode) {
  S.mode = mode;
  $('browser-title').textContent = t(mode === 'create'
    ? 'lib.choose.newTitle' : 'lib.choose.pickTitle');
  $('browser-hint').textContent = t(mode === 'create'
    ? 'lib.choose.newHint' : 'lib.choose.openHint');
  $('browser').classList.remove('hidden');
  browse('');
}

function closeBrowser() {
  $('browser').classList.add('hidden');
}

async function startPick(mode) {
  S.mode = mode;
  say(t('lib.choose.picking'));
  try {
    const r = await api('/api/libraries/pick', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    });
    say('');
    if (!r.path) return;                 // 用户取消了系统对话框
    if (mode === 'create') await createLibrary(r.path);
    else await openLibrary(r.path);
  } catch (err) {
    // 这台机器弹不出系统对话框（没有桌面环境）：退回页面里的浏览方式。
    say('');
    startBrowser(mode);
  }
}

$('btn-create').onclick = () => startPick('create');
$('btn-open').onclick = () => startPick('open');
$('btn-cancel').onclick = closeBrowser;
$('btn-x').onclick = closeBrowser;
$('btn-up').onclick = () => {
  if (!S.path) return;
  const parts = S.path.replace(/[\\/]+$/, '').split(/[\\/]/);
  parts.pop();
  browse(parts.length > 1 ? parts.join('\\') : '');
};
$('btn-here').onclick = () => {
  if (!S.path) { say(t('lib.choose.needPath')); return; }
  closeBrowser();
  if (S.mode === 'create') createLibrary(S.path);
  else openLibrary(S.path);
};
$('browser').onclick = (event) => {
  if (event.target === $('browser')) closeBrowser();
};

load();
