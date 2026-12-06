"""``python -m app``：先选库，再起服务。见 :mod:`app.boot`。"""

from __future__ import annotations

from .boot import main

if __name__ == "__main__":
    raise SystemExit(main())
