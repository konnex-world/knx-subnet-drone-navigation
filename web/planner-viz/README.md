# planner-viz (prototype)

One-file three.js (r147, from cdnjs/jsdelivr) viewer for navsim rounds on real OpenStreetMap districts.
`index.html` is a template: `tools/osm_build.py` replaces `/*DATA*/` with the rounds JSON.

```
python tools/osm_fetch.py --all --cache-dir D:/konnex-osm          # one Overpass request per district, cached
python tools/osm_build.py --cache-dir D:/konnex-osm --tasks 8 --emit-remote ground_payload.py
ssh <host> 'docker exec -i drone-cpu-miner nice -n 19 python3 -' < ground_payload.py > ground.json
python tools/osm_build.py --cache-dir D:/konnex-osm --tasks 8 --ground ground.json \
    --html web/planner-viz/index.html --out-html viz-osm.html
```

`--ground oracle` skips the encoder (validator truth as the miner answer) for geometry-only checks.
No external images: window/facade textures are drawn on canvas. Map data © OpenStreetMap contributors (ODbL 1.0);
the built HTML embeds derived data, so keep the attribution visible when sharing it.
