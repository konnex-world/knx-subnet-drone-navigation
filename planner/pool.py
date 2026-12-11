"""District pool: converted OpenStreetMap districts on disk (built by tools/build_pool.py).

    data/districts/<name>.json   {"district", "title", "city", "center", "half", "scene", "layers", "stats", ...}

The validator needs only `scene`; `layers` (roads, water, green areas, building parts) are for viewers.
"""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_DIR = os.environ.get("PLANNER_DISTRICTS_DIR", "/app/data/districts")


def load_pool(path: str | None = None, with_layers: bool = False) -> dict[str, dict[str, Any]]:
    path = path or DEFAULT_DIR
    out: dict[str, dict[str, Any]] = {}
    if not os.path.isdir(path):
        return out
    for fn in sorted(os.listdir(path)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(path, fn), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "scene" not in d:
            continue
        if not with_layers:
            d.pop("layers", None)
        out[d.get("district") or fn[:-5]] = d
    return out
