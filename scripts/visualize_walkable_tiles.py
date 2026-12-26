"""把 ``maps/walkable_tiles`` 里每张图的 128³ 可行走体素画成预览图。

用法::

    python scripts/visualize_walkable_tiles.py
    python scripts/visualize_walkable_tiles.py --tiles-dir maps/walkable_tiles

输出到 ``<tiles-dir>/preview/``：

    topdown.png      4×2 的俯视投影：每个 (ix,iy) 列把 z 上所有体素合成一格，
                     亮度 = 该列累计的 alive 脚底采样数（log 色标）
    voxels_3d.png   4×2 的三维散点：每个点是一个 128×128×128 HU 体素，颜色 = z 层
    summary_bars.png  每张图的可行走体素 / 被覆盖的 xy 列数量对比

只读 npz + matplotlib / numpy，不改 npz。体素是 128 HU 的立方体，z 层号
0..31 对应的世界 z 范围 = origin_hu[2] + iz*128 .. +128（见每个 npz 的 origin_hu）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TILES_DIR = REPO_ROOT / "maps" / "walkable_tiles"

BG = "#0b1220"
FG = "#e6edf3"
DIM = "#8b949e"
PANEL_BORDER = "#30363d"
CMAP_TOP = "inferno"
CMAP_Z = "turbo"


def _load(tiles_dir: Path) -> list[dict]:
    """按文件名顺序读 npz，返回画图需要的最小字段。"""
    files = sorted(tiles_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{tiles_dir} 下没有地图 npz（先跑 build_walkable_tiles.py）")
    out: list[dict] = []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            tiles = np.asarray(z["tiles"])
            counts = np.asarray(z["visit_count"], dtype=np.int64)
            shape = tuple(int(v) for v in z["shape"])
            xy_cols = np.unique(tiles[:, :2], axis=0) if len(tiles) else tiles[:, :2]
            d = {
                "path": path,
                "name": str(z["map_name"]),
                "tiles": tiles,
                "counts": counts,
                "shape": shape,
                "origin": np.asarray(z["origin_hu"], dtype=np.float64),
                "n_voxels": int(len(tiles)),
                "n_cols": int(len(xy_cols)),
            }
        hits = np.zeros(shape[:2], dtype=np.int64)
        np.add.at(hits, (tiles[:, 0], tiles[:, 1]), counts)
        d["hits_xy"] = hits
        out.append(d)
    return out


def _style_axis(ax) -> None:
    ax.set_facecolor(BG)
    ax.tick_params(colors=DIM, labelsize=6)
    for s in ax.spines.values():
        s.set_color(PANEL_BORDER)


def plot_topdown(maps: list[dict], out_path: Path, dpi: int) -> None:
    """每个地图：xy 投影，该列的 visit_count 之和，log 色标。"""
    ncols = 4
    nrows = (len(maps) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 4.15 * nrows),
        facecolor=BG, constrained_layout=True,
    )
    axes = np.atleast_1d(axes).ravel()

    all_hits = np.concatenate([m["hits_xy"].ravel() for m in maps])
    vmax = float(all_hits.max())
    norm = LogNorm(vmin=1.0, vmax=vmax)
    cmap = plt.get_cmap(CMAP_TOP).copy()
    cmap.set_bad(BG)

    for ax, m in zip(axes, maps):
        _style_axis(ax)
        hits = m["hits_xy"].astype(np.float64).T
        shown = np.ma.masked_where(hits <= 0, hits)
        im = ax.imshow(
            shown, origin="lower", interpolation="nearest", aspect="equal",
            cmap=cmap, norm=norm,
        )
        ax.set_title(
            f"{m['name']}   {m['n_voxels']:,} voxels\n"
            f"{m['n_cols']:,} xy columns   z: {m['tiles'][:, 2].min()}–{m['tiles'][:, 2].max()}",
            color=FG, fontsize=10.5, pad=6,
        )
        ax.set_xlabel("ix (x →)", color=DIM, fontsize=7)
        ax.set_ylabel("iy (y →)", color=DIM, fontsize=7)
        ax.tick_params(labelbottom=False, labelleft=False)
    for ax in axes[len(maps):]:
        ax.axis("off")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=list(axes), orientation="horizontal", fraction=0.03, pad=0.015)
    cbar.ax.tick_params(colors=DIM, labelsize=8)
    cbar.set_label("alive foot samples per (ix,iy) column, summed over z (log scale)",
                   color=FG, fontsize=9)
    fig.suptitle(
        "Walkable 128×128×128 HU voxels — XY projection, alive players only",
        color=FG, fontsize=16, fontweight="bold",
    )
    fig.savefig(out_path, dpi=dpi, facecolor=BG)
    plt.close(fig)


def plot_3d(maps: list[dict], out_path: Path, dpi: int) -> None:
    """每个地图：3D 散点，颜色 = z 层；z 的 box 高度放大以便看清层。"""
    ncols = 4
    nrows = (len(maps) + ncols - 1) // ncols
    fig = plt.figure(figsize=(4.6 * ncols, 4.4 * nrows), facecolor=BG)
    zlo = min(int(m["tiles"][:, 2].min()) for m in maps)
    zhi = max(int(m["tiles"][:, 2].max()) for m in maps)
    cmap_z = plt.get_cmap(CMAP_Z)
    norm_z = plt.Normalize(vmin=zlo, vmax=zhi)

    for i, m in enumerate(maps):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        ax.set_facecolor(BG)
        x, y, z = m["tiles"].T
        ax.scatter(
            x, y, z, c=z, cmap=cmap_z, norm=norm_z, s=2.0, alpha=0.78,
            linewidths=0, depthshade=False,
        )
        for axis, lo, hi, pad in (
            (ax.set_xlim, x.min(), x.max(), 3),
            (ax.set_ylim, y.min(), y.max(), 3),
            (ax.set_zlim, zlo, zhi, 0.5),
        ):
            axis(lo - pad, hi + pad)
        ax.set_box_aspect((
            max(10, x.max() - x.min()), max(10, y.max() - y.min()),
            max(10, (z.max() - z.min()) * 3),
        ))
        ax.view_init(elev=27, azim=-58)
        ax.set_title(
            f"{m['name']}   {m['n_voxels']:,} voxels",
            color=FG, fontsize=10.5, pad=2,
        )
        ax.tick_params(colors=DIM, labelsize=5, pad=-2)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor(PANEL_BORDER)
            axis._axinfo["grid"]["color"] = (0.25, 0.28, 0.32, 0.35)
            axis._axinfo["grid"]["linewidth"] = 0.4
        ax.set_xlabel("ix", color=DIM, fontsize=6, labelpad=-5)
        ax.set_ylabel("iy", color=DIM, fontsize=6, labelpad=-5)
        ax.set_zlabel("iz", color=DIM, fontsize=6, labelpad=-5)

    sm = ScalarMappable(norm=norm_z, cmap=cmap_z)
    sm.set_array([])
    cax = fig.add_axes([0.92, 0.30, 0.008, 0.40])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("z layer (128 HU each)", color=FG, fontsize=9)
    cbar.ax.tick_params(colors=DIM, labelsize=8)
    fig.suptitle(
        "Walkable 128×128×128 HU voxels — 3D view (z exaggerated ×3; colour = z layer)",
        color=FG, fontsize=16, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.01, right=0.91, bottom=0.02, top=0.93, wspace=0.02, hspace=0.05)
    fig.savefig(out_path, dpi=dpi, facecolor=BG)
    plt.close(fig)


def plot_counts(maps: list[dict], out_path: Path, dpi: int) -> None:
    """条形图：每张图 voxel 数和被覆盖的 xy 列数。"""
    names = [m["name"] for m in maps]
    vox = np.array([m["n_voxels"] for m in maps])
    cols = np.array([m["n_cols"] for m in maps])
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(names) + 1.2), facecolor=BG)
    ax.set_facecolor(BG)
    ax.barh(y - 0.2, vox, height=0.38, color="#58a6ff", label="voxels (128³)")
    ax.barh(y + 0.2, cols, height=0.38, color="#f0883e", label="occupied xy columns")
    for yi, v, c in zip(y, vox, cols):
        ax.text(v + max(vox) * 0.01, yi - 0.2, f"{v:,}", va="center", color=FG, fontsize=8)
        ax.text(c + max(vox) * 0.01, yi + 0.2, f"{c:,}", va="center", color=FG, fontsize=8)
    ax.set_yticks(y, names, color=FG, fontsize=9)
    ax.invert_yaxis()
    ax.tick_params(colors=DIM, labelsize=8)
    ax.set_xlim(0, max(vox.max(), cols.max()) * 1.16)
    ax.set_xlabel("count", color=DIM)
    ax.legend(facecolor="#161b22", edgecolor=PANEL_BORDER, labelcolor=FG, loc="lower right")
    for s in ax.spines.values():
        s.set_color(PANEL_BORDER)
    ax.grid(axis="x", color="#21262d", linewidth=0.6)
    ax.set_title("Walkable voxel counts by map", color=FG, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, facecolor=BG)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="可视化 walkable 128³ 体素")
    parser.add_argument("--tiles-dir", type=Path, default=DEFAULT_TILES_DIR,
                        help=f"walkable npz 所在目录（默认 {DEFAULT_TILES_DIR}）")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出目录（默认 <tiles-dir>/preview）")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args(argv)

    maps = _load(args.tiles_dir)
    out_dir = args.out_dir or (args.tiles_dir / "preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_topdown(maps, out_dir / "topdown.png", args.dpi)
    plot_3d(maps, out_dir / "voxels_3d.png", args.dpi)
    plot_counts(maps, out_dir / "summary_bars.png", args.dpi)
    print(f"[viz] {len(maps)} maps → {out_dir}/topdown.png, voxels_3d.png, summary_bars.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
