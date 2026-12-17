"""`aim_curve` 的 SQLite 输出层（建表 / 写行 / 汇总 / 读回曲线）。

表结构只有四张：

    meta      schema 版本、模型指纹、窗口定义（这一份数据是用什么算出来的）
    demos     每份 .csz 一行：是否算完、几回合、几杀、几杀被过滤
    kills     每一条 CT↔T 击杀一行 + 129 个 float32 的胜率曲线
    skips     每一条被过滤的击杀一行 + 原因（自杀 / C4 / 队友 / 死得太早 …）

为什么用 SQLite 而不是一堆 npz
--------------------------------
一条曲线 129 个 float32 = 516 B，一次全量 6k 条左右也就几 MB；SQLite 把
「哪张图、第几回合、谁杀谁、多少秒」这些**索引字段**和 BLOB 放在同一个文件里，
一条 SQL 就能按选手 / 地图 / 时间筛，不用先 glob 几千个文件再逐个 `np.load`。
需要 numpy 的时候用 :func:`load_curves` 一次性读成 `(N, 129)` 的矩阵。

曲线方向（**唯一约定**）
------------------------
`p_victim` 是模型输出的 **P(被击杀者赢下这场对枪)**，和回放页弧线的 `duel.p`
是同一个量（服务端把受害者放在模型的 A 端）。所以：

    p_killer = 1 - p_victim

模型开了 `antisym`，两个方向精确互补，不需要各存一份。

曲线的 x 轴
-----------
`p_victim` 的第 0 个值 = 死亡前 2 秒，最后一个值 = 受害者**最后一个活帧**
（死亡事件前一 tick，和回放页的 `duel.t1` 一致）。第 i 个点的时刻：

    t = -2.0 + i / 64        # 相对最后活帧，单位秒

`kills.window_end_seconds` 是最后活帧的回合内秒数，`kills.kill_seconds` 是
`player_death` 事件本身的秒数（通常比它晚 1/64 s）。
"""

from __future__ import annotations

import csv
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

#: 曲线帧数：窗口 `[死前 3 s, 死前 2 s]` 那一点（第 64 列）到最后一列（第 192 列）。
#: `193 - 64 = 129`，和 `app.ai.features.ARC_FROM_END = 128` 对齐。
CURVE_FRAMES = 129
#: 窗口里第一个被记录的列（3 s 窗口的第 64 列 = 死亡前 2 秒）。
CURVE_START_COL = 64
#: 采样率。
TICK_HZ = 64.0

#: 相对最后活帧的 x 轴：`-2.0 … 0.0`，步长 1/64。
CURVE_T = (-2.0 + np.arange(CURVE_FRAMES, dtype=np.float64) / TICK_HZ)

SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS demos (
    demo           TEXT PRIMARY KEY,
    stage          TEXT NOT NULL DEFAULT '',
    csz_path       TEXT NOT NULL,
    map            TEXT NOT NULL,
    n_rounds       INTEGER NOT NULL DEFAULT 0,
    n_rounds_used  INTEGER NOT NULL DEFAULT 0,
    n_candidates   INTEGER NOT NULL DEFAULT 0,
    n_kills        INTEGER NOT NULL DEFAULT 0,
    n_early        INTEGER NOT NULL DEFAULT 0,
    n_skips        INTEGER NOT NULL DEFAULT 0,
    csz_bytes      INTEGER NOT NULL DEFAULT 0,
    csz_mtime_ns   INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL,
    error          TEXT,
    elapsed_s      REAL,
    created        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kills (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    demo               TEXT NOT NULL,
    stage              TEXT NOT NULL DEFAULT '',
    map                TEXT NOT NULL,
    round_idx          INTEGER NOT NULL,
    round_id           INTEGER NOT NULL,
    killer_slot        INTEGER NOT NULL,
    victim_slot        INTEGER NOT NULL,
    killer_name        TEXT,
    killer_steamid     TEXT,
    killer_team        TEXT,
    victim_name        TEXT,
    victim_steamid     TEXT,
    victim_team        TEXT,
    kill_tick          INTEGER NOT NULL,
    kill_seconds       REAL NOT NULL,
    window_end_tick    INTEGER NOT NULL,
    window_end_seconds REAL NOT NULL,
    weapon             TEXT,
    hs                 INTEGER,
    dmg                INTEGER,
    late               INTEGER NOT NULL DEFAULT 0,
    p_victim           BLOB NOT NULL,
    p_start            REAL NOT NULL,
    p_end              REAL NOT NULL,
    UNIQUE(demo, round_idx, kill_tick, killer_slot, victim_slot)
);

CREATE INDEX IF NOT EXISTS kills_demo   ON kills(demo);
CREATE INDEX IF NOT EXISTS kills_killer ON kills(killer_name);
CREATE INDEX IF NOT EXISTS kills_victim ON kills(victim_name);
CREATE INDEX IF NOT EXISTS kills_map    ON kills(map);

CREATE TABLE IF NOT EXISTS skips (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    demo          TEXT NOT NULL,
    stage         TEXT NOT NULL DEFAULT '',
    map           TEXT NOT NULL,
    round_idx     INTEGER NOT NULL,
    round_id      INTEGER NOT NULL,
    killer_slot   INTEGER NOT NULL,
    victim_slot   INTEGER NOT NULL,
    killer_name   TEXT,
    victim_name   TEXT,
    kill_tick     INTEGER,
    kill_seconds  REAL,
    reason        TEXT NOT NULL,
    detail        TEXT
);

CREATE INDEX IF NOT EXISTS skips_demo   ON skips(demo);
CREATE INDEX IF NOT EXISTS skips_reason ON skips(reason);
"""

_KILL_COLUMNS = (
    "demo", "stage", "map", "round_idx", "round_id",
    "killer_slot", "victim_slot",
    "killer_name", "killer_steamid", "killer_team",
    "victim_name", "victim_steamid", "victim_team",
    "kill_tick", "kill_seconds",
    "window_end_tick", "window_end_seconds",
    "weapon", "hs", "dmg", "late",
    "p_victim", "p_start", "p_end",
)

_SKIP_COLUMNS = (
    "demo", "stage", "map", "round_idx", "round_id",
    "killer_slot", "victim_slot", "killer_name", "victim_name",
    "kill_tick", "kill_seconds", "reason", "detail",
)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class CurveStore:
    """一个 SQLite 文件；写入口都是幂等的（同一份 demo 重跑会先清掉旧行）。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        # WAL：跑的时候还能用另一个连接读（只读不阻塞），关库时 checkpoint 成单文件。
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.executescript(_SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """老 DB 原地升到 schema 2：补齐 `stage` 列（已有数据先留空）。"""
        for table in ("demos", "kills", "skips"):
            cols = {
                str(r[1]) for r in self.conn.execute(f"PRAGMA table_info({table})")
            }
            if "stage" not in cols:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN stage TEXT NOT NULL DEFAULT ''"
                )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS demos_stage ON demos(stage)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS kills_stage ON kills(stage)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS skips_stage ON skips(stage)"
        )

    # ── meta ──────────────────────────────────────────────────────────────

    def set_meta(self, values: dict[str, Any]) -> None:
        rows = [(str(k), json.dumps(v, ensure_ascii=False, default=str))
                for k, v in values.items()]
        with self.conn:
            self.conn.executemany(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                rows,
            )

    def get_meta(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for row in self.conn.execute("SELECT key, value FROM meta"):
            try:
                out[row["key"]] = json.loads(row["value"])
            except (TypeError, ValueError):
                out[row["key"]] = row["value"]
        return out

    # ── 断点续跑 ──────────────────────────────────────────────────────────

    def done_demos(self) -> dict[str, tuple[int, int]]:
        """`demo -> (csz_bytes, csz_mtime_ns)`，含 `done` **和** `skipped`。

        `skipped` 是"阵容不是 10 人、AI 不做"那种：它也是一份有结论的记录，
        断点续跑不该每次重扫。`error` 不在里面 —— 下次运行应该再试一次。
        """
        return {
            r["demo"]: (int(r["csz_bytes"]), int(r["csz_mtime_ns"]))
            for r in self.conn.execute(
                "SELECT demo, csz_bytes, csz_mtime_ns FROM demos "
                "WHERE status IN ('done', 'skipped')"
            )
        }

    def done_demos_by_stage(self) -> dict[tuple[str, str], tuple[int, int]]:
        """`(stage, demo) -> (csz_bytes, csz_mtime_ns)`（多库合并时不会跨 stage 撞名）。"""
        return {
            (r["stage"], r["demo"]): (int(r["csz_bytes"]), int(r["csz_mtime_ns"]))
            for r in self.conn.execute(
                "SELECT stage, demo, csz_bytes, csz_mtime_ns FROM demos "
                "WHERE status IN ('done', 'skipped')"
            )
        }

    def settled_demos(self) -> dict[str, str]:
        """`demo -> status`：本次运行里"已经有结论"的所有 demo（含 error）。

        父进程用它决定"这一批里还有谁没跑"：一份 demo 一旦落过任何状态就不要再
        送进子进程 —— 否则一个必错的 demo 会在每一批里重新把 GPU 弄坏一次。
        """
        return {
            r["demo"]: r["status"]
            for r in self.conn.execute(
                "SELECT demo, status FROM demos "
                "WHERE status IN ('done', 'skipped', 'error')"
            )
        }

    def clear_demo(self, demo: str) -> None:
        """重算一份 demo 前清掉它的旧行（kills / skips / demos）。"""
        with self.conn:
            self.conn.execute("DELETE FROM kills WHERE demo=?", (demo,))
            self.conn.execute("DELETE FROM skips WHERE demo=?", (demo,))
            self.conn.execute("DELETE FROM demos WHERE demo=?", (demo,))

    def reset(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM kills")
            self.conn.execute("DELETE FROM skips")
            self.conn.execute("DELETE FROM demos")
            self.conn.execute("DELETE FROM meta")

    # ── 写 ────────────────────────────────────────────────────────────────

    def add_kills(self, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        payload = []
        for r in rows:
            row = {k: r.get(k) for k in _KILL_COLUMNS}
            if not row.get("stage"):
                row["stage"] = ""
            p = np.asarray(r["p_victim"], dtype=np.float32).reshape(-1)
            if p.size != CURVE_FRAMES:
                raise ValueError(f"曲线长度是 {p.size}，应该是 {CURVE_FRAMES}")
            row["p_victim"] = np.ascontiguousarray(p).tobytes()
            payload.append(row)
        sql = (
            f"INSERT OR REPLACE INTO kills ({', '.join(_KILL_COLUMNS)}) VALUES "
            f"({', '.join(':' + c for c in _KILL_COLUMNS)})"
        )
        with self.conn:
            self.conn.executemany(sql, payload)
        return len(payload)

    def add_skips(self, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        payload = []
        for r in rows:
            row = {k: r.get(k) for k in _SKIP_COLUMNS}
            if not row.get("stage"):
                row["stage"] = ""
            payload.append(row)
        sql = (
            f"INSERT INTO skips ({', '.join(_SKIP_COLUMNS)}) VALUES "
            f"({', '.join(':' + c for c in _SKIP_COLUMNS)})"
        )
        with self.conn:
            self.conn.executemany(sql, payload)
        return len(payload)

    def finish_demo(
        self,
        *,
        demo: str,
        stage: str = "",
        csz_path: str,
        map_name: str,
        n_rounds: int,
        n_rounds_used: int,
        n_candidates: int,
        n_kills: int,
        n_early: int,
        n_skips: int,
        csz_bytes: int,
        csz_mtime_ns: int,
        status: str = "done",
        error: Optional[str] = None,
        elapsed_s: Optional[float] = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO demos (
                    demo, stage, csz_path, map, n_rounds, n_rounds_used, n_candidates,
                    n_kills, n_early, n_skips, csz_bytes, csz_mtime_ns,
                    status, error, elapsed_s, created
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(demo) DO UPDATE SET
                    stage=excluded.stage,
                    csz_path=excluded.csz_path,
                    map=excluded.map,
                    n_rounds=excluded.n_rounds,
                    n_rounds_used=excluded.n_rounds_used,
                    n_candidates=excluded.n_candidates,
                    n_kills=excluded.n_kills,
                    n_early=excluded.n_early,
                    n_skips=excluded.n_skips,
                    csz_bytes=excluded.csz_bytes,
                    csz_mtime_ns=excluded.csz_mtime_ns,
                    status=excluded.status,
                    error=excluded.error,
                    elapsed_s=excluded.elapsed_s,
                    created=excluded.created
                """,
                (demo, stage, csz_path, map_name, n_rounds, n_rounds_used, n_candidates,
                 n_kills, n_early, n_skips, csz_bytes, csz_mtime_ns,
                 status, error, elapsed_s, _now()),
            )

    # ── 读 / 汇总 ─────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        q = self.conn.execute
        demos = q(
            "SELECT COUNT(*) AS n, "
            "COALESCE(SUM(n_rounds), 0) AS rounds, "
            "COALESCE(SUM(n_kills), 0) AS kills, "
            "COALESCE(SUM(n_early), 0) AS early, "
            "COALESCE(SUM(n_skips), 0) AS skips "
            "FROM demos"
        ).fetchone()
        status = {
            r["status"]: int(r["n"])
            for r in q("SELECT status, COUNT(*) AS n FROM demos GROUP BY status")
        }
        reasons = {
            r["reason"]: int(r["n"])
            for r in q("SELECT reason, COUNT(*) AS n FROM skips "
                       "GROUP BY reason ORDER BY n DESC")
        }
        curve_bytes = q(
            "SELECT COALESCE(SUM(LENGTH(p_victim)), 0) AS b FROM kills"
        ).fetchone()["b"]
        by_stage: dict[str, dict[str, Any]] = {}
        for row in q(
            "SELECT stage, COUNT(*) AS n, "
            "COALESCE(SUM(n_rounds), 0) AS rounds, "
            "COALESCE(SUM(n_kills), 0) AS kills, "
            "COALESCE(SUM(n_early), 0) AS early, "
            "COALESCE(SUM(n_skips), 0) AS skips "
            "FROM demos GROUP BY stage ORDER BY stage"
        ):
            stage = str(row["stage"])
            by_stage[stage] = {
                "demos": int(row["n"]),
                "rounds": int(row["rounds"]),
                "kills": int(row["kills"]),
                "early_kills": int(row["early"]),
                "skips": int(row["skips"]),
                "skip_reasons": {
                    r["reason"]: int(r["n"])
                    for r in q(
                        "SELECT reason, COUNT(*) AS n FROM skips "
                        "WHERE stage=? GROUP BY reason ORDER BY n DESC",
                        (row["stage"],),
                    )
                },
            }
        try:
            db_bytes = self.path.stat().st_size
        except OSError:
            db_bytes = 0
        return {
            "db": str(self.path),
            "schema_version": SCHEMA_VERSION,
            "demos": int(demos["n"]),
            "demo_status": status,
            "rounds": int(demos["rounds"]),
            "kills": int(demos["kills"]),
            "early_kills": int(demos["early"]),
            "skips": int(demos["skips"]),
            "skip_reasons": reasons,
            "by_stage": by_stage,
            "curve_frames": CURVE_FRAMES,
            "curve_bytes": int(curve_bytes),
            "db_bytes": int(db_bytes),
            "bytes_per_kill": round(db_bytes / demos["kills"], 1) if demos["kills"] else None,
        }

    def skip_rows(self, reason: Optional[str] = None) -> list[sqlite3.Row]:
        if reason is None:
            return list(self.conn.execute(
                "SELECT * FROM skips ORDER BY demo, round_idx, kill_seconds, id"
            ))
        return list(self.conn.execute(
            "SELECT * FROM skips WHERE reason=? "
            "ORDER BY demo, round_idx, kill_seconds, id",
            (reason,),
        ))

    def early_kills(self) -> list[dict[str, Any]]:
        return [
            {
                "demo": r["demo"],
                "stage": r["stage"],
                "map": r["map"],
                "round_id": r["round_id"],
                "killer": r["killer_name"],
                "victim": r["victim_name"],
                "kill_tick": r["kill_tick"],
                "kill_seconds": r["kill_seconds"],
                "detail": r["detail"],
            }
            for r in self.skip_rows("early_kill")
        ]

    def close(self) -> None:
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        self.conn.commit()
        self.conn.close()

    def checkpoint(self) -> None:
        """把 WAL 并回主文件（`summary()` 量文件大小时要先调一次）。"""
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        self.conn.commit()


# ═══════════════════════════════════════════════════════════════════════════
# 读回 numpy
# ═══════════════════════════════════════════════════════════════════════════


def load_curves(
    db_path: str | Path,
    *,
    stage: Optional[str] = None,
    demo: Optional[str] = None,
    killer: Optional[str] = None,
    victim: Optional[str] = None,
    map_name: Optional[str] = None,
) -> dict[str, Any]:
    """把 `kills` 读成列式 numpy，供分析直接用。

    返回：
        stage, demo, map, round_id, killer, victim, killer_team, victim_team,
        kill_tick, kill_seconds, window_end_seconds, weapon, hs, dmg, late
        都是长度 N 的 list / np.ndarray；
        `p_victim` 是 `(N, 129) float32`，`p_killer = 1 - p_victim`；
        `t` 是 `(129,)`，`-2.0 … 0.0`（相对最后活帧）。
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    has_stage = any(
        str(r[1]) == "stage" for r in conn.execute("PRAGMA table_info(kills)")
    )
    where: list[str] = []
    params: list[Any] = []
    if stage is not None:
        if has_stage:
            where.append("stage=?")
            params.append(stage)
        else:
            where.append("0")           # 旧库没有 stage 列
    for col, val in (("demo", demo), ("killer_name", killer),
                     ("victim_name", victim), ("map", map_name)):
        if val is not None:
            where.append(f"{col}=?")
            params.append(val)
    sql = (
        "SELECT demo, " + ("stage" if has_stage else "'' AS stage") +
        ", map, round_id, killer_name, victim_name, killer_team, "
        "victim_team, kill_tick, kill_seconds, window_end_seconds, weapon, hs, "
        "dmg, late, p_victim FROM kills"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY demo, round_idx, kill_tick, id"

    try:
        rows = list(conn.execute(sql, params))
    finally:
        conn.close()

    p = np.stack(
        [np.frombuffer(r["p_victim"], dtype=np.float32) for r in rows]
    ).astype(np.float32) if rows else np.zeros((0, CURVE_FRAMES), np.float32)

    def col(name: str) -> list[Any]:
        return [r[name] for r in rows]

    return {
        "stage": col("stage"),
        "demo": col("demo"),
        "map": col("map"),
        "round_id": col("round_id"),
        "killer": col("killer_name"),
        "victim": col("victim_name"),
        "killer_team": col("killer_team"),
        "victim_team": col("victim_team"),
        "kill_tick": np.asarray(col("kill_tick"), dtype=np.int64),
        "kill_seconds": np.asarray(col("kill_seconds"), dtype=np.float64),
        "window_end_seconds": np.asarray(col("window_end_seconds"), dtype=np.float64),
        "weapon": col("weapon"),
        "hs": np.asarray(col("hs"), dtype=bool),
        "dmg": np.asarray(col("dmg"), dtype=np.int64),
        "late": np.asarray(col("late"), dtype=bool),
        "p_victim": p,
        "p_killer": 1.0 - p,
        "t": CURVE_T.copy(),
    }


def write_early_kills_csv(store: CurveStore, path: str | Path) -> int:
    """把 `reason == 'early_kill'` 的过滤记录写成 CSV（没记录也写表头）。"""
    rows = store.early_kills()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "demo", "stage", "map", "round_id", "killer", "victim",
            "kill_tick", "kill_seconds", "detail",
        ])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
