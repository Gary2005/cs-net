"""从本地 HLTV 镜像里抽取选手角色：狙击手 / IGL / 步枪手。

HLTV 的选手统计页（`stats/players/<id>/<slug>.html`）在 "Advanced filters"
上方会写一行角色说明，例如：

    Main AWPer for Vitality as of 2026-12-07
    In-game leader for Vitality as of 2026-12-07
    Not the main AWPer for Vitality as of 2026-12-07

本脚本把这行解析成：

    sniper    主狙（Main AWPer）
    igl       指挥（In-game leader）
    rifleman  其余（不是主狙、也不是 IGL）

同一名选手有多个页面（不同 event / 不同统计 tab）时按昵称去重；如果同一个
昵称在不同页面给出互相矛盾的队伍 / 角色，脚本会报错而不是猜。

用法::

    python -m experiment.aim_curve.roles ^
        --site "F:\\...\\sgp-major-stage3\\sgp-major-stage3" ^
        --players experiment/aim_curve/out/players/players.npz ^
        --out experiment/aim_curve/out/players/players_roles.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

#: 角色优先级：IGL 优先于狙击手（本次数据里没有重叠，见 `main` 的检查）。
ROLE_ORDER = {"sniper": 0, "igl": 1, "rifleman": 2}
ROLE_CN = {"sniper": "狙击手", "igl": "指挥（IGL）", "rifleman": "步枪手"}

class _VisibleText(HTMLParser):
    """收集可见文本 + `<title>`；跳过 script / style。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if not self._skip:
            self.parts.append(data)


@dataclass(frozen=True)
class Role:
    nickname: str          # 目标数据里的昵称（如 dev1ce）
    site_nickname: str     # HLTV 页面上的昵称（如 device）
    full_name: str
    team: str
    is_awper: bool
    is_igl: bool
    pages: int
    source: str

    @property
    def role(self) -> str:
        if self.is_igl:
            return "igl"
        if self.is_awper:
            return "sniper"
        return "rifleman"


def _normalize_name(name: str) -> str:
    """昵称归一化：忽略大小写、空格和标点（KaiR0N- / kair0n 视为同一个）。"""
    return re.sub(r"[^a-z0-9]", "", name.casefold())


#: demo 里的昵称偶尔和 HLTV 页面的写法不同（同一人）。
#: dev1ce 是 device 的 stylized 写法，demo 解析结果是 dev1ce。
NAME_ALIASES = {
    _normalize_name("dev1ce"): _normalize_name("device"),
    # stage1/2 的 demo 昵称和 HLTV 统计页写法偶尔只差一个后缀 / 大小写。
    _normalize_name("NAF-FLY"): _normalize_name("NAF"),
    _normalize_name("Techno4K"): _normalize_name("Techno"),
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _find_players_dir(root: Path) -> Path:
    """支持传镜像根目录、`www.hltv.org`、`stats` 或 `players` 本身。"""
    candidates = [
        root / "www.hltv.org" / "stats" / "players",
        root / "stats" / "players",
        root / "www.hltv.org" / "stats",
        root,
    ]
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*/*.html")):
            return cand
    # 最后再退一步：在两层以内找 `stats/players`。
    for cand in root.glob("**/stats/players"):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"在 {root} 下找不到 HLTV 的 stats/players 目录；"
        "请传镜像根目录或 www.hltv.org/stats/players"
    )


def parse_player_page(path: Path) -> Optional[Role]:
    """解析一个选手页；没有角色说明的页面返回 None。"""
    parser = _VisibleText()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    visible = _clean(" ".join(parser.parts))

    awp = re.search(r"\bMain AWPer for (.+?) as of", visible)
    not_awp = re.search(r"\bNot the main AWPer for (.+?) as of", visible)
    igl = re.search(r"\bIn-game leader for (.+?) as of", visible)
    if not (awp or not_awp or igl):
        return None

    title = _clean(parser.title)
    nick_match = re.search(r"'([^']+)'", title)
    if not nick_match:
        # 少数页面 title 可能没有引号，退化为文件名前缀。
        nick_match = re.match(r"([a-z0-9]+)", path.stem, re.IGNORECASE)
    if not nick_match:
        raise ValueError(f"无法从 {path} 解析昵称")

    nickname = nick_match.group(1)
    full_name = title.split(" Counter-Strike Statistics")[0].strip()
    if not full_name:
        full_name = nickname

    team = _clean((igl or awp or not_awp).group(1))
    return Role(
        nickname=nickname,
        site_nickname=nickname,
        full_name=full_name,
        team=team,
        is_awper=bool(awp),
        is_igl=bool(igl),
        pages=1,
        source=str(path),
    )


def extract_roles(players_dir: Path) -> dict[str, Role]:
    """`nickname.casefold() -> Role`，同一昵称多页面合并并检查一致性。"""
    by_key: dict[str, Role] = {}
    for path in sorted(players_dir.rglob("*.html")):
        role = parse_player_page(path)
        if role is None:
            continue
        key = role.nickname.casefold()
        old = by_key.get(key)
        if old is None:
            by_key[key] = role
            continue

        # 允许多个页面，但队伍 / 角色必须一致。
        if (old.team.casefold(), old.is_awper, old.is_igl) != (
            role.team.casefold(), role.is_awper, role.is_igl
        ):
            raise ValueError(
                f"{role.nickname!r} 的页面矛盾："
                f"{old.team}/{old.is_awper}/{old.is_igl} vs "
                f"{role.team}/{role.is_awper}/{role.is_igl}\n"
                f"  {old.source}\n  {role.source}"
            )
        by_key[key] = Role(
            nickname=old.nickname,
            site_nickname=old.site_nickname,
            full_name=old.full_name,
            team=old.team,
            is_awper=old.is_awper,
            is_igl=old.is_igl,
            pages=old.pages + 1,
            source=old.source,
        )
    return by_key


def merge_roles(*maps: dict[str, Role]) -> dict[str, Role]:
    """合并多个 HLTV 镜像（stage1+2 / stage3）的抽取结果。

    同名选手在不同 stage 的页面里可以是同一个角色；如果队伍 / 主狙 / IGL
    三个字段有任何一个不一致，直接报错而不是随便选一份。
    """
    out: dict[str, Role] = {}
    for roles in maps:
        for role in roles.values():
            key = _normalize_name(role.nickname)
            old = out.get(key)
            if old is None:
                out[key] = role
                continue
            if (old.team.casefold(), old.is_awper, old.is_igl) != (
                role.team.casefold(), role.is_awper, role.is_igl
            ):
                raise ValueError(
                    f"{role.nickname!r} 在不同镜像里角色矛盾："
                    f"{old.team}/{old.is_awper}/{old.is_igl} vs "
                    f"{role.team}/{role.is_awper}/{role.is_igl}\n"
                    f"  {old.source}\n  {role.source}"
                )
            out[key] = replace(
                old,
                pages=old.pages + role.pages,
                source=old.source,
            )
    return out


def load_player_names(path: Path) -> list[str]:
    """从 players.npz / summary CSV / 纯文本读选手昵称。"""
    suffix = path.suffix.casefold()
    if suffix == ".npz":
        with np.load(path) as z:
            return [str(x) for x in z["names"]]
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if "player" not in (reader.fieldnames or []):
                raise ValueError(f"{path} 没有 player 列")
            return [row["player"] for row in reader]
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def match_roles(
    roles: dict[str, Role],
    names: Optional[Iterable[str]],
) -> list[Role]:
    """按昵称匹配到目标名单；不传名单就返回全部。"""
    if names is None:
        return sorted(roles.values(), key=lambda r: (r.team, ROLE_ORDER[r.role], r.nickname))

    wanted = list(names)
    by_norm = {_normalize_name(r.nickname): r for r in roles.values()}
    missing: list[str] = []
    out: list[Role] = []
    for name in wanted:
        norm = _normalize_name(name)
        norm = NAME_ALIASES.get(norm, norm)
        role = by_norm.get(norm)
        if role is None:
            missing.append(name)
        else:
            out.append(replace(role, nickname=name))
    if missing:
        known = ", ".join(sorted(r.nickname for r in roles.values())[:20])
        raise ValueError(
            f"{len(missing)} 名选手在本地镜像里没找到角色：{missing}\n"
            f"镜像里的昵称示例：{known} …"
        )

    # 镜像里可能有目标名单之外的人（比如同一 event 的替补），这里只保留目标名单。
    seen = {_normalize_name(r.site_nickname) for r in out}
    extra = [
        r.site_nickname
        for r in roles.values()
        if _normalize_name(r.site_nickname) not in seen
    ]
    if extra:
        print(f"提示：镜像里另有 {len(extra)} 名不在目标名单里的选手，已忽略：{extra}")
    return sorted(out, key=lambda r: (r.team, ROLE_ORDER[r.role], r.nickname))


def write_csv(rows: list[Role], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "player", "hltv_name", "role", "role_cn", "team",
            "is_awper", "is_igl", "full_name", "pages",
        ])
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "player": r.nickname,
                "hltv_name": r.site_nickname,
                "role": r.role,
                "role_cn": ROLE_CN[r.role],
                "team": r.team,
                "is_awper": int(r.is_awper),
                "is_igl": int(r.is_igl),
                "full_name": r.full_name,
                "pages": r.pages,
            })


def print_summary(rows: list[Role]) -> None:
    counts = {role: sum(1 for r in rows if r.role == role) for role in ROLE_ORDER}
    print(
        "角色："
        f"狙击手 {counts['sniper']} / "
        f"IGL {counts['igl']} / "
        f"步枪手 {counts['rifleman']} / 合计 {len(rows)}"
    )
    overlap = [r.nickname for r in rows if r.is_awper and r.is_igl]
    if overlap:
        print(f"注意：同时是主狙和 IGL 的选手（按 IGL 归类）：{overlap}")

    teams: dict[str, list[Role]] = {}
    for r in rows:
        teams.setdefault(r.team, []).append(r)
    print(f"队伍：{len(teams)}")
    for team in sorted(teams, key=str.casefold):
        members = sorted(teams[team], key=lambda r: (ROLE_ORDER[r.role], r.nickname))
        print(f"  {team}: " + ", ".join(f"{r.nickname}({r.role})" for r in members))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiment.aim_curve.roles",
        description="从 HLTV 本地镜像的选手页抽取 sniper / IGL / rifleman。",
    )
    parser.add_argument("--site", action="append", required=True,
                        help="镜像根目录，或 .../stats/players；可重复给多个 stage")
    parser.add_argument("--players", help="players.npz / players_summary.csv / 昵称文本，用来限定并校验名单")
    parser.add_argument("--out", default="experiment/aim_curve/out/players/players_roles.csv")
    args = parser.parse_args(argv)

    roles: dict[str, Role] = {}
    for site in args.site:
        players_dir = _find_players_dir(Path(site))
        print(f"选手页目录：{players_dir}")
        roles = merge_roles(roles, extract_roles(players_dir))
    print(f"解析到 {len(roles)} 名有角色说明的选手")

    names = load_player_names(Path(args.players)) if args.players else None
    rows = match_roles(roles, names)
    if names is not None:
        if len({_normalize_name(n) for n in names}) != len(rows):
            raise ValueError("目标名单有重复昵称")
        print(f"目标名单：{len(rows)} 人，全部匹配")

    print_summary(rows)
    write_csv(rows, Path(args.out))
    print(f"写入：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
