"""Convert cached Overpass JSON (tools/osm_fetch.py) into the validator's district pool.

    python tools/build_pool.py --cache-dir D:/konnex-osm --out data/districts

Writes data/districts/<name>.json: the navsim scene (buildings with footprints, heights, types; open
lots) + render layers for viewers + stats. Districts with too few buildings are skipped.
Data (c) OpenStreetMap contributors, ODbL 1.0: the files are a derived database under the ODbL.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _path  # noqa: E402

from planner import ATTRIBUTION  # noqa: E402
from planner import osm  # noqa: E402

LICENSE_NOTE = ("Derived from OpenStreetMap data, (c) OpenStreetMap contributors, available under the Open "
                "Database License 1.0 (https://opendatacommons.org/licenses/odbl/1-0/). "
                "See https://www.openstreetmap.org/copyright")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.environ.get("KONNEX_OSM_CACHE", "osm-cache"))
    ap.add_argument("--out", default="data/districts")
    ap.add_argument("--min-buildings", type=int, default=40)
    a = ap.parse_args()
    _path.low_priority()
    os.makedirs(a.out, exist_ok=True)
    index = []
    for name, meta in osm.DISTRICTS.items():
        src = os.path.join(a.cache_dir, f"{name}.overpass.json")
        if not os.path.exists(src):
            print(f"{name}: no cache, skipped")
            continue
        t0 = time.time()
        conv = osm.convert(osm.load_overpass(src), name)
        st = conv["stats"]
        if st["buildings"] < a.min_buildings:
            print(f"{name}: only {st['buildings']} buildings, skipped")
            continue
        conv.update(city=meta.get("city"), attribution=ATTRIBUTION, license=LICENSE_NOTE, built=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with open(os.path.join(a.out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(conv, f, separators=(",", ":"), ensure_ascii=False)
        index.append({"district": name, "title": conv["title"], "city": meta.get("city"), "center": conv["center"],
                      "half": conv["half"], "fetched": conv.get("fetched"), "stats": st})
        print(f"{name}: {st['buildings']} buildings ({st['typed']} typed), {st['open_lots']} open lots, "
              f"max {st['max_height']:.0f} m, {time.time() - t0:.1f} s")
    with open(os.path.join(a.out, "index.json.meta"), "w", encoding="utf-8") as f:
        json.dump({"attribution": ATTRIBUTION, "license": LICENSE_NOTE, "districts": index}, f, ensure_ascii=False, indent=1)
    print(f"{len(index)} districts -> {a.out}")


if __name__ == "__main__":
    main()
