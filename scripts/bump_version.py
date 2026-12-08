#!/usr/bin/env python3
"""换版本号：手改一处，剩下的交给这一条命令。

版本号只有一个**出处**：`app/__init__.py` 的 `__version__`。运行时一切都从它派生
—— 顶栏徽标（模板里的 `v{{ app_version }}`）、控制台横幅、托盘 / 窗口标题、
`--version`、`packaging/package.ps1` 打出来的 zip 名、`build-info.json`。

剩下的只是**文档里给人复制粘贴的那几处**（`cs-net-<x.y.z>-win64-lite.zip`、
`cs-net v<x.y.z> · Demo 库 + 3D 回放` 这类）。它们不能 import，所以由这个脚本按
"上下文模式"改写：脚本认的是 `cs-net-<x.y.z>-win64` 这种**句式**，不是某一个旧
版本号，所以以前漏改的版本号也会被一起纠正 —— 正是当年徽标停在 `v5` 的同类事故。

用法
----
    python scripts/bump_version.py            # 补丁号 +1（5.2.2 -> 5.2.3）
    python scripts/bump_version.py 5.3.0      # 指定新版本
    python scripts/bump_version.py --check    # 只检查不写；有不一致就退出码 1

`--check` 就是 `app/tests/test_version_consistency.py` 里的那条检查（同一份
`problems()`），而那个测试登记在 `app/tests/run_all.ps1` 里 —— 发版流水线每次
都会跑，所以漏改不会活到出包。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent

#: 唯一出处（相对仓库根）。
INIT_REL = "app/__init__.py"

#: `__version__ = "x.y.z"`，引号两种都认。
_ASSIGN_RE = re.compile(r"__version__\s*=\s*[\"'](?P<v>[^\"']+)[\"']")

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")

#: 文档里"这里写的是当前版本"的句式。
#:
#: 每项是 (给人看的说明, 认出来的模式, 改写模板)。模板只保留句式、把版本位换成
#: 新值 —— 于是旧值是什么都不影响结果。模式里必须有且只有一个 ``v`` 命名组。
CONTEXTS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("zip / 解压目录名", re.compile(r"cs-net-(?P<v>\d+\.\d+\.\d+)-win64"),
     "cs-net-{v}-win64"),
    ("启动横幅 / 顶栏徽标", re.compile(r"cs-net v(?P<v>\d+\.\d+\.\d+)"),
     "cs-net v{v}"),
    ("顶栏样式注释", re.compile(r"现在是 v(?P<v>\d+\.\d+\.\d+)"),
     "现在是 v{v}"),
)

#: 会跟着版本走的文档。加/删文件时改这里；`--check` 会抱怨列表里不存在的文件，
#: 但不会因为"新文件里写了版本"而报错 —— 那种情况需要先把文件加进来。
DOCS: tuple[str, ...] = (
    "README.md",
    "README_CN.md",
    "packaging/README.md",
    "packaging/USAGE.txt",
    "visualizer/static/css/topbar.css",
)


def read_version(root: Path = REPO_ROOT) -> str:
    """读出 `app/__init__.py` 里的 `__version__`。"""
    path = root / INIT_REL
    text = path.read_text(encoding="utf-8")
    found = _ASSIGN_RE.findall(text)
    if not found:
        raise SystemExit(f"{path} 里找不到 __version__ = \"x.y.z\"")
    if len(found) > 1:
        raise SystemExit(
            f"{path} 里有 {len(found)} 个 __version__ 赋值：{found}；"
            "版本号必须只有一处"
        )
    return found[0]


def _iter_lines(path: Path):
    yield from enumerate(path.read_text(encoding="utf-8").splitlines(), 1)


def problems(root: Path = REPO_ROOT) -> list[str]:
    """文档里所有"不是当前版本"的版本字面量，以及丢了的引用。"""
    current = read_version(root)
    out: list[str] = []
    for rel in DOCS:
        path = root / rel
        if not path.is_file():
            out.append(f"{rel}: 文件不存在（DOCS 列表该更新了）")
            continue
        hits = 0
        for lineno, line in _iter_lines(path):
            for label, pattern, _template in CONTEXTS:
                for match in pattern.finditer(line):
                    hits += 1
                    if match.group("v") != current:
                        out.append(
                            f"{rel}:{lineno}: {label}还是 {match.group('v')}，"
                            f"__version__ 是 {current}"
                        )
        if not hits:
            out.append(
                f"{rel}: 一处版本引用都没找到（句式改过了？请同步 CONTEXTS）"
            )
    return out


def bump(new: str, root: Path = REPO_ROOT) -> list[str]:
    """把 `__version__` 和文档里的版本字面量一起改成 `new`，返回改动摘要。"""
    if not _VERSION_RE.match(new):
        raise SystemExit(f"版本号要写成 x.y.z：{new!r}")

    old = read_version(root)

    changes: list[str] = []

    init = root / INIT_REL
    text = init.read_text(encoding="utf-8")
    updated = _ASSIGN_RE.sub(
        lambda m: m.group(0).replace(m.group("v"), new), text, count=1
    )
    if updated != text:
        init.write_text(updated, encoding="utf-8")
        changes.append(f"{INIT_REL}: {old} -> {new}")

    for rel in DOCS:
        path = root / rel
        if not path.is_file():
            print(f"  跳过 {rel}（文件不存在）")
            continue
        text = path.read_text(encoding="utf-8")
        updated, n = text, 0
        for _label, pattern, template in CONTEXTS:
            updated, count = pattern.subn(template.format(v=new), updated)
            n += count
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changes.append(f"{rel}: {n} 处")
    return changes


def next_patch(version: str) -> str:
    """5.2.2 -> 5.2.3；x.y.z 之外的形式直接拒绝（不猜 minor / major 的取舍）。"""
    if not _VERSION_RE.match(version):
        raise SystemExit(f"当前版本不是 x.y.z，无法自动 +1：{version!r}")
    major, minor, patch = (int(part) for part in version.split("."))
    return f"{major}.{minor}.{patch + 1}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="bump_version.py",
        description="换版本号（app/__init__.py 是唯一出处，文档里的包名/示例跟着改）",
    )
    ap.add_argument(
        "version",
        nargs="?",
        help="新版本 x.y.z；省略则补丁号 +1",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="只检查不写文件；有不一致时退出码 1（CI 用这个）",
    )
    args = ap.parse_args(argv)

    current = read_version()

    if args.check:
        found = problems()
        if not found:
            print(f"版本号一致：{current}（{len(DOCS)} 个文档文件）")
            return 0
        print(f"__version__ 是 {current}，下面这些地方没跟上：")
        for line in found:
            print(f"  - {line}")
        print("\n跑一次 python scripts/bump_version.py 就能一起改掉。")
        return 1

    new = args.version or next_patch(current)
    changes = bump(new)
    if not changes:
        print(f"已经是 {current}，文档也没有要补的：没有改动")
        return 0
    print(f"\n版本号：{current} -> {new}")
    for line in changes:
        print(f"  {line}")
    print(f"\n记得提交（标题通常就是「修改版本到 {new}」），并核对 Release notes。")
    remaining = problems()
    if remaining:
        print("\n注意：还有地方没同步（DOCS / CONTEXTS 该更新了）：")
        for line in remaining:
            print(f"  - {line}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
