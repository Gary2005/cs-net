"""进度条和 wandb。

`tqdm` 是硬依赖（装不上就不该跑）；`wandb` 只在 `wandb.enabled: true` 时导入 —— 它的
初始化要 1~2 秒，没开日志就不该付这个代价。

两者都不做容错：wandb 传不上去、图存不下，就该让它报错，而不是吞掉继续跑出一份没有
日志的实验。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

__all__ = ["WandbRun", "progress"]


def progress(total: int, desc: str, *, unit: str = "file"):
    """tqdm 进度条。

    `disable=None`：输出被重定向（写日志文件、管道给别的程序）时自动关掉，否则一步一个
    回车能把日志冲成几万行；`dynamic_ncols` 让它跟着终端宽度走。
    """
    return tqdm(total=int(total), desc=desc, unit=unit, dynamic_ncols=True,
                leave=False, disable=None)


class WandbRun:
    """wandb 薄封装。对应 `config.yaml` 的 `wandb:` 段：

        enabled     false = 不建 run（`run.py` 里直接 `tracker=None`）
        mode        offline（默认，写到本地 `dir`，`wandb sync` 才上传）/ online
        project     项目名
        run_name    留空 = 用 out 目录名 + 时间戳
        tags        标签
        dir         本地 run 目录（wandb 会在它下面再建一个 `wandb/`）
    """

    def __init__(self, cfg: dict, *, out_dir: str | Path) -> None:
        import wandb                                    # 延迟导入，见模块 docstring

        w = cfg["wandb"]
        run_dir = Path(w["dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        # `WANDB_MODE` 除了 init 也是 `wandb sync` 等子命令读的，先设上
        os.environ.setdefault("WANDB_MODE", str(w["mode"]))
        self._wandb = wandb
        self.run = wandb.init(
            project=str(w["project"]),
            name=str(w["run_name"] or f"{Path(out_dir).name}-{time.strftime('%m%d-%H%M')}"),
            tags=[str(t) for t in w["tags"]] or None,
            mode=str(w["mode"]),
            dir=str(run_dir),
            config={"label": cfg["data"]["label"]},
        )
        where = self.run.url or f"本地目录 {run_dir}（wandb sync 之后才上传）"
        print(f"  wandb: mode={w['mode']} project={self.run.project} "
              f"name={self.run.name} → {where}", flush=True)

    def log(self, data: dict[str, Any]) -> None:
        """`None` 的值会让 wandb 报错，所以在这里滤掉（比如某张图没有 team_effect）。"""
        self.run.log({k: v for k, v in data.items() if v is not None})

    def log_config(self, cfg: dict) -> None:
        self.run.config.update(cfg, allow_val_change=True)

    def log_images(self, mapping: dict[str, Path]) -> None:
        self.run.log({k: self._wandb.Image(str(p), caption=p.name)
                      for k, p in mapping.items() if p.is_file()})

    def finish(self) -> None:
        self.run.finish()
