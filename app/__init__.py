"""
cs-net — demo library and replay workbench.

The library layer: a SQLite-backed catalogue of local ``.dem`` files with
watch-directory auto-import, ``.csz`` extraction through ``tools/demo_extract``,
and a handoff into the existing 3D replay visualizer.

Module map::

    library.py   the user-picked library folder: marker, lock, recent list
    library_ui.py the startup picker (new library / open folder)
    boot.py      parse --library, pick, then start the server
    config.py    settings + platform path candidates + source inference
    db.py        SQLite schema and queries
    probe.py     cheap demo reads (header, real team names)
    metadata.py  scoreboard / roster / watched players from an extracted demo
    radar.py     map OBJ -> radar thumbnail
    ingest.py    discovery, dedup, extraction pipeline
    extract_child.py  one extraction in a child process (parser holds the GIL)
    uploads.py   browser uploads: stage in imports, content dedup
    watcher.py   polling directory watcher
    jobs.py      background job queue
    api.py       /api/library/* HTTP surface
    server.py    create_app() / entry point
"""

from .config import Config

__all__ = ["Config"]
__version__ = "5.2.6"
