"""Fetch one OpenStreetMap district through the Overpass API and cache the raw JSON.

    python tools/osm_fetch.py manhattan-midtown            # one district from planner.osm.DISTRICTS
    python tools/osm_fetch.py --all --cache-dir D:/konnex-osm

Polite by design: one Overpass request per district, never re-downloaded while the cache file
exists (pass --force to refresh), a pause between districts. Data (c) OpenStreetMap contributors,
ODbL 1.0 (https://www.openstreetmap.org/copyright): keep the attribution wherever scenes are shown.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _path  # noqa: E402,F401
from planner.osm import DISTRICTS, bbox_latlon  # noqa: E402

OVERPASS_URLS = [u for u in os.environ.get(
    "OVERPASS_URL", "https://overpass-api.de/api/interpreter").split(",") if u]
DEFAULT_CACHE = os.environ.get("KONNEX_OSM_CACHE", "osm-cache")
USER_AGENT = "knx-drone-planner/0.3 (testnet research; one request per district, cached)"


def overpass_query(south: float, west: float, north: float, east: float) -> str:
    b = f"({south:.6f},{west:.6f},{north:.6f},{east:.6f})"
    return f"""[out:json][timeout:90];
(
  way["building"]{b};
  relation["building"]{b};
  way["building:part"]{b};
  way["man_made"~"^(tower|mast)$"]{b};
  way["leisure"]{b};
  relation["leisure"]{b};
  way["landuse"]{b};
  relation["landuse"]{b};
  way["natural"]{b};
  relation["natural"]{b};
  way["water"]{b};
  relation["water"]{b};
  way["waterway"]{b};
  way["amenity"]{b};
  relation["amenity"]{b};
  way["place"="square"]{b};
  relation["place"="square"]{b};
  way["highway"]{b};
  relation["highway"="pedestrian"]{b};
  way["area:highway"]{b};
  way["railway"]{b};
  node["amenity"]{b};
  node["tourism"]{b};
  node["shop"~"^(mall|department_store)$"]{b};
  node["office"]{b};
  node["healthcare"="hospital"]{b};
);
out geom;"""


def fetch(name: str, cache_dir: str, force: bool = False) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{name}.overpass.json")
    if os.path.exists(path) and not force:
        print(f"{name}: cached {path}")
        return path
    d = DISTRICTS[name]
    s, w, n, e = bbox_latlon(d["lat"], d["lon"], d["half"] + 40.0)
    q = overpass_query(s, w, n, e)
    t0 = time.time()
    raw, data = b"", {}
    for attempt in range(4):  # busy servers answer 429/502/504: wait, then try the next mirror
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
            data = json.loads(raw)
            break
        except (urllib.error.HTTPError, ValueError) as ex:
            code = getattr(ex, "code", "not JSON")
            if code not in (429, 502, 503, 504, "not JSON") or attempt == 3:
                raise
            print(f"{name}: {url} -> {code}, retry in {30 * 2 ** attempt} s")
            time.sleep(30 * 2 ** attempt)
    data["_konnex"] = {"district": name, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "bbox": [s, w, n, e], "query": q, "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"{name}: {len(data.get('elements', []))} elements, {len(raw) / 1e6:.1f} MB, {time.time() - t0:.1f} s -> {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    names = list(DISTRICTS) if a.all else a.names
    if not names:
        ap.error("give district names or --all; known: " + ", ".join(DISTRICTS))
    names = [n for n in names if a.force or not os.path.exists(os.path.join(a.cache_dir, f"{n}.overpass.json"))] or names
    for i, nm in enumerate(names):
        if i:
            time.sleep(25)  # be polite to the public Overpass instance
        fetch(nm, a.cache_dir, a.force)


if __name__ == "__main__":
    main()
