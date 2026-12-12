#!/usr/bin/env python3
"""版本号只在 `app/__init__.py` 里写一次，文档里只准写 `cs-net-<x.y.z>` 占位。

运行时的版本号早就统一了：顶栏徽标读模板里的 `v{{ app_version }}`，横幅 /
托盘 / 窗口标题 / `--version` / zip 名读 `app.__version__`。文档里那几处
"给人复制粘贴的字符串"没法 import，所以干脆不写具体版本：
`cs-net-<x.y.z>-win64-lite.zip`、`cs-net v<x.y.z> · Demo 库 + 3D 回放`。
发版只改 `__version__` 一行，文档零改动 —— 也因此不再需要同步脚本。

这里钉住三件事：

* `__version__` 只有一处、且长得像 x.y.z；
* 文档里**不许**出现具体的 `cs-net-5.2.2` 这类版本字面量（出现就说明又写死了）；
* 真正消费版本号的地方（`package.ps1` 打 zip 名、`release-win.yml` 核对 tag）读的
  都是 `app/__init__.py`，所以"改一行就够"不是口头约定。

Run:  python app/tests/test_version_consistency.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

#: 唯一出处（相对仓库根）。
INIT_REL = "app/__init__.py"

#: `__version__ = "x.y.z"`，引号两种都认。
_ASSIGN_RE = re.compile(r"__version__\s*=\s*[\"'](?P<v>[^\"']+)[\"']")

#: 会提到版本号、但只能写占位的文档。加/删文件时改这里。
DOCS: tuple[str, ...] = (
    "README.md",
    "README_CN.md",
    "packaging/README.md",
    "packaging/USAGE.txt",
    "visualizer/static/css/topbar.css",
)

#: 文档里"写死了具体版本"的形状。``cs-net v5``（代际名）不算。
_PINNED: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zip / 解压目录名", re.compile(r"cs-net-\d+\.\d+\.\d+-win64")),
    ("启动横幅 / 顶栏徽标", re.compile(r"cs-net v\d+\.\d+\.\d+")),
    ("顶栏样式注释", re.compile(r"现在是 v\d+\.\d+\.\d+")),
)

#: 每个文档至少得有一处占位，否则"没写版本"和"忘了提"分不出来。
_PLACEHOLDER = re.compile(r"cs-net-<x\.y\.z>-win64|cs-net v<x\.y\.z>|v<x\.y\.z>")

#: 从 `app/__init__.py` 读版本号的地方：zip 名、Release tag 核对、build-info.json。
_CONSUMERS: tuple[str, ...] = (
    "packaging/package.ps1",
    ".github/workflows/release-win.yml",
)

_passed = 0
_failed: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  \u2713 {name}")
    else:
        _failed.append(name)
        print(f"  \u2717 {name}" + (f"\n      {detail}" if detail else ""))


def read_version(root: Path = _ROOT) -> str:
    """读出 `app/__init__.py` 里的 `__version__`。"""
    path = root / INIT_REL
    found = _ASSIGN_RE.findall(path.read_text(encoding="utf-8"))
    if not found:
        raise SystemExit(f'{path} 里找不到 __version__ = "x.y.z"')
    if len(found) > 1:
        raise SystemExit(
            f"{path} 里有 {len(found)} 个 __version__ 赋值：{found}；"
            "版本号必须只有一处"
        )
    return found[0]


def test_single_source() -> None:
    """`app/__init__.py` 是唯一的版本号赋值处。"""
    print("\n__version__ is declared exactly once")
    init = _ROOT / INIT_REL
    found = _ASSIGN_RE.findall(init.read_text(encoding="utf-8"))
    check("app/__init__.py assigns __version__ once", len(found) == 1, repr(found))
    version = read_version()
    check("it looks like x.y.z",
          re.fullmatch(r"\d+\.\d+\.\d+", version) is not None, version)
    check("and that is what app exposes", _app_version() == version,
          f"{_app_version()} != {version}")


def _app_version() -> str:
    from app import __version__

    return str(__version__)


def test_consumers_read_the_single_source() -> None:
    """zip 名和 tag 核对都从 `app/__init__.py` 取版本，不是各写一份。"""
    print("\nevery consumer reads app/__init__.py")
    for rel in _CONSUMERS:
        text = (_ROOT / rel).read_text(encoding="utf-8")
        check(f"{rel}: points at {INIT_REL}", INIT_REL in text)
        check(f"{rel}: reads __version__", "__version__" in text)


def pinned_versions(root: Path = _ROOT) -> list[str]:
    """文档里所有写死的具体版本号，以及连占位都没有的文件。"""
    out: list[str] = []
    for rel in DOCS:
        path = root / rel
        if not path.is_file():
            out.append(f"{rel}: 文件不存在（DOCS 列表该更新了）")
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pattern in _PINNED:
                for match in pattern.finditer(line):
                    out.append(
                        f"{rel}:{lineno}: {label}写死了 {match.group(0)}，"
                        "改成 `<x.y.z>` 占位"
                    )
        if not _PLACEHOLDER.search(text):
            out.append(f"{rel}: 一处 `<x.y.z>` 占位都没有（句式改过了？）")
    return out


def test_docs_use_placeholders() -> None:
    """文档里只写占位，不写具体版本 —— 换版本时才不用同步。"""
    print("\nthe docs use <x.y.z>, never a real version")
    found = pinned_versions()
    for line in found:
        check(f"no pinned version: {line}", False)
    check(f"all {len(DOCS)} doc files use placeholders", not found)


def main() -> int:
    test_single_source()
    test_consumers_read_the_single_source()
    test_docs_use_placeholders()
    print(f"\n{_passed} passed, {len(_failed)} failed")
    if _failed:
        for name in _failed:
            print(f"  FAILED: {name}")
        print("\n把文档里的具体版本改成 `cs-net-<x.y.z>` / `cs-net v<x.y.z>` 占位。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
