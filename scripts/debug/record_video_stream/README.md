# Record OpenFly `/video` → MP4

`openfly_stream_to_mp4.py` reads the same MJPEG stream as the Konnex dashboard and encodes **H.264** with **ffmpeg**.
To guarantee fixed-length output, it writes at `--output-fps` cadence (default 25) by reusing the latest received MJPEG frame when source FPS is low.

## Config (gitignored)

1. Copy **`.env.example` → `.env`** in this directory (`.env` is listed in `xsubnet-template/.gitignore`).
2. Set at least one of:
   - **`OPENFLY_WS_TOKEN`** — query token for `/video` (browser devtools / WS URL), or  
   - **`OPENFLY_BASIC_AUTH`** (`user:password`) — to call `/api/ws-auth-bootstrap` when token is empty.

Optional: **`OPENFLY_BASE_URL`** (default matches Konnex testnet OpenFly ingress).

Root **`xsubnet-template/.env`** is loaded first (non-overriding); this folder’s **`.env`** overrides.

## Host (needs `ffmpeg`)

From `xsubnet-template/`:

```bash
python3 scripts/debug/record_video_stream/openfly_stream_to_mp4.py --duration-sec 10
```

Outputs default to **`scripts/debug/record_video_stream/out/`**.

## Docker

From `xsubnet-template/`:

```bash
docker build -t xsubnet-openfly-stream-record:local \
  -f scripts/debug/record_video_stream/Dockerfile scripts/debug/record_video_stream

mkdir -p scripts/debug/record_video_stream/out
docker run --rm --env-file scripts/debug/record_video_stream/.env \
  -v "$(pwd)/scripts/debug/record_video_stream/out:/work/scripts/debug/record_video_stream/out" \
  xsubnet-openfly-stream-record:local \
  --duration-sec 10 --output-fps 25 --no-dotenv \
  --output /work/scripts/debug/record_video_stream/out/openfly_capture.mp4
```

`--no-dotenv` avoids reading `.env` paths inside the image; use **`--env-file`** for variables.

## Reference URLs (Konnex testnet)

- Dashboard: `https://subnets.testnet.konnex.world/dashboard`
- OpenFly API (example): `https://testnet-rpc2.konnex.world:30443/openfly/`
