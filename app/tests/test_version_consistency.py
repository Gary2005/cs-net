#!/usr/bin/env python3
"""版本号只在 `app/__init__.py` 里写一次，别处只准从它派生。

运行时的版本号早就统一了：顶栏徽标读模板里的 `v{{ app_version }}`，横幅 /
托盘 / 窗口标题 / `--version` / zip 名读 `app.__version__`。真正会漏的是**文档**
—— `cs-net-<x.y.z>-win64-lite.zip`、`cs-net v<x.y.z> · Demo 库 + 3D 回放` 这种
给人复制粘贴的字符串没法 import，只能靠 `scripts/bump_version.py` 同步。

这里钉住三件事：

* `__version__` 只有一处、且长得像 x.y.z；
* 文档里所有版本字面量都等于 `__version__`（``--check`` 是同一份 ``problems()``）；
* ``bump`` 真的能把掉队的旧版本（5.1.1 那种）纠正过来。

Run:  python app/tests/test_version_consistency.py
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import sys
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

from scripts.bump_version import (  # noqa: E402
    DOCS,
    INIT_REL,
    _ASSIGN_RE,
    bump,
    problems,
    read_version,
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


def test_docs_match() -> None:
    """文档里的包名 / 横幅示例跟着 `__version__` 走。"""
    print("\nthe docs quote the current version")
    found = problems()
    for line in found:
        check(f"no mismatch: {line}", False)
    check(f"all {len(DOCS)} doc files match", not found)


def test_bump_fixes_stale_docs() -> None:
    """`bump` 认的是**句式**，所以能把掉队的旧版本一起纠正。

    这正是当年那次事故的形状：源码已经是新版，文档还停在旧版。脚本按
    ``cs-net-<x.y.z>-win64`` / ``cs-net v<x.y.z>`` 改写，不依赖旧值。
    """
    print("\nthe bump script repairs docs that fell behind")
    base = _ROOT / ".build" / "test-tmp"
    base.mkdir(parents=True, exist_ok=True)
    root = base / uuid.uuid4().hex[:12]
    root.mkdir()
    try:
        (root / "app").mkdir()
        (root / "app" / "__init__.py").write_text(
            'from .config import Config\n\n__version__ = "5.2.2"\n', encoding="utf-8")
        (root / "README.md").write_text(
            "下载 `cs-net-5.1.1-win64-lite.zip`；横幅写着 cs-net v5.1.1。\n",
            encoding="utf-8")
        (root / "packaging").mkdir()
        (root / "packaging" / "USAGE.txt").write_text(
            "       cs-net v5.1.1 · Demo 库 + 3D 回放\n", encoding="utf-8")

        with contextlib.redirect_stdout(io.StringIO()):
            changes = bump("5.2.3", root)

        readme = (root / "README.md").read_text(encoding="utf-8")
        usage = (root / "packaging" / "USAGE.txt").read_text(encoding="utf-8")
        init = (root / "app" / "__init__.py").read_text(encoding="utf-8")
        check("the source version moved", '__version__ = "5.2.3"' in init, init)
        check("a stale zip name is rewritten",
              "cs-net-5.2.3-win64-lite.zip" in readme, readme)
        check("a stale banner is rewritten",
              "cs-net v5.2.3 · Demo 库" in usage, usage)
        check("nothing still says 5.1.1",
              "5.1.1" not in readme + usage and "5.1.1" not in init)
        check("the summary lists every touched file", len(changes) >= 3, repr(changes))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    test_single_source()
    test_docs_match()
    test_bump_fixes_stale_docs()
    print(f"\n{_passed} passed, {len(_failed)} failed")
    if _failed:
        for name in _failed:
            print(f"  FAILED: {name}")
        print("\n同步一下：python scripts/bump_version.py --check 会列出具体位置。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
