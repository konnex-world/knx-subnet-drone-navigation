#!/usr/bin/env python3
"""
Record OpenFly MJPEG (/video) to MP4 via ffmpeg (libx264).

Loads env files (unless --no-dotenv):
  1) `xsubnet-template/.env` (shared stack defaults)
  2) `scripts/debug/record_video_stream/.env` (overrides; gitignored — copy from `.env.example`)

Examples (from `xsubnet-template/`):

  python3 scripts/debug/record_video_stream/openfly_stream_to_mp4.py --duration-sec 10

  docker build -t xsubnet-openfly-stream-record:local \\
    -f scripts/debug/record_video_stream/Dockerfile scripts/debug/record_video_stream
  docker run --rm --env-file scripts/debug/record_video_stream/.env \\
    -v \"$(pwd)/scripts/debug/record_video_stream/out:/work/scripts/debug/record_video_stream/out\" \\
    xsubnet-openfly-stream-record:local --duration-sec 10 --no-dotenv

Requires: ffmpeg in PATH. Stops after --duration-sec or Ctrl+C (MP4 finalized).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def _repo_root() -> Path:
    """`xsubnet-template/` root (host), or `/work` in the debug Docker image (same subtree)."""
    p = Path(__file__).resolve()
    if (
        p.parent.name == "record_video_stream"
        and p.parent.parent.name == "debug"
        and p.parent.parent.parent.name == "scripts"
    ):
        return p.parents[3]
    if p.parent.name == "debug" and p.parent.parent.name == "scripts":
        return p.parents[2]
    return Path(os.environ.get("XSUBNET_TEMPLATE_ROOT", os.getcwd())).resolve()


def _default_out_dir() -> Path:
    return Path(__file__).resolve().parent / "out"


def load_dotenv(path: Path, *, override: bool = False) -> None:
    """Merge KEY=VAL from path into os.environ. If override=False, skip keys already set."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if override or key not in os.environ:
            os.environ[key] = val


def _basic_header(user: str, password: str) -> str:
    raw = f"{user}:{password}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


def fetch_ws_token(base_url: str, auth_header: Optional[str]) -> str:
    url = base_url.rstrip("/") + "/api/ws-auth-bootstrap"
    req = urllib.request.Request(url, method="GET")
    if auth_header:
        req.add_header("Authorization", auth_header)
    req.add_header("Accept", "application/json")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tok = (data.get("token") or "").strip()
    if not tok:
        raise RuntimeError("bootstrap JSON missing token")
    return tok


def _parse_boundary(content_type: str) -> bytes:
    m = re.search(r"boundary\s*=\s*([^;\s]+)", content_type, re.I)
    if not m:
        return b"OpenFlyMjpegBoundary9f3c2d1"
    b = m.group(1).strip().strip('"').encode("ascii", errors="replace")
    return b if b else b"OpenFlyMjpegBoundary9f3c2d1"


def _open_video_stream(
    base_url: str,
    drone_id: str,
    token: str,
    auth_header: Optional[str],
):
    q = urllib.parse.urlencode({"drone_id": drone_id, "token": token, "t": "0"})
    url = base_url.rstrip("/") + "/video?" + q
    req = urllib.request.Request(url, method="GET")
    if auth_header:
        req.add_header("Authorization", auth_header)
    req.add_header("Accept", "*/*")
    return urllib.request.urlopen(req, timeout=None)


def _iter_jpeg_frames(stream, boundary: bytes):
    """Yield JPEG blobs from multipart/x-mixed-replace (OpenFly /video)."""
    sep = b"--" + boundary
    buf = bytearray()
    chunk_size = 64 * 1024
    max_buf = 16 * 1024 * 1024
    while True:
        chunk = stream.read(chunk_size)
        if chunk:
            buf.extend(chunk)
        elif not buf:
            return
        if len(buf) > max_buf:
            del buf[: len(buf) - max_buf // 2]
        while True:
            i = buf.find(sep)
            if i < 0:
                break
            del buf[: i + len(sep)]
            if buf.startswith(b"\r\n"):
                del buf[:2]
            he = buf.find(b"\r\n\r\n")
            if he < 0:
                break
            start = he + 4
            j = buf.find(sep, start)
            if j < 0:
                if not chunk:
                    body = bytes(buf[start:]).rstrip(b"\r\n")
                    buf.clear()
                    if body.startswith(b"\xff\xd8") and len(body) > 80:
                        yield body
                    return
                break
            body = bytes(buf[start:j]).rstrip(b"\r\n")
            del buf[:j]
            if body.startswith(b"\xff\xd8") and len(body) > 80:
                yield body
        if not chunk:
            return


def main() -> int:
    repo = _repo_root()
    default_out = _default_out_dir() / (
        "openfly_capture_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".mp4"
    )

    ap = argparse.ArgumentParser(description="Record OpenFly /video MJPEG to MP4 (ffmpeg).")
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=f"Output MP4 path (default: under record_video_stream/out/)",
    )
    ap.add_argument(
        "--duration-sec",
        type=float,
        default=10.0,
        help="Stop recording after this many seconds (default: 10).",
    )
    ap.add_argument(
        "--output-fps",
        type=float,
        default=25.0,
        help="Output MP4 FPS. Frames are emitted on this cadence using latest MJPEG frame (default: 25).",
    )
    ap.add_argument(
        "--base-url",
        default=os.environ.get("OPENFLY_BASE_URL", "https://testnet-rpc2.konnex.world:30443/openfly"),
        help="OpenFly HTTP root (default: env OPENFLY_BASE_URL or Konnex testnet URL)",
    )
    ap.add_argument("--drone-id", default=os.environ.get("OPENFLY_STREAM_DRONE_ID", "ue-1"))
    ap.add_argument(
        "--token",
        default=os.environ.get("OPENFLY_WS_TOKEN", "").strip(),
        help="MJPEG token (?token=). Default: env OPENFLY_WS_TOKEN; if empty, use bootstrap",
    )
    ap.add_argument("--user", default=os.environ.get("OPENFLY_DASHBOARD_BASIC_AUTH_USER", "user"))
    ap.add_argument(
        "--password",
        default=os.environ.get("OPENFLY_DASHBOARD_BASIC_AUTH_PASSWORD", ""),
        help="Bootstrap password (or OPENFLY_BASIC_AUTH=user:pass)",
    )
    ap.add_argument(
        "--dotenv",
        type=Path,
        default=None,
        help="Load only this .env file (override mode). Default: repo .env then record_video_stream/.env",
    )
    ap.add_argument(
        "--no-dotenv",
        action="store_true",
        help="Do not load .env from disk (use only process environment)",
    )
    args = ap.parse_args()

    if not args.no_dotenv:
        if args.dotenv is not None:
            load_dotenv(args.dotenv.expanduser().resolve(), override=True)
        else:
            load_dotenv(repo / ".env", override=False)
            load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

    # Re-read env-dependent defaults after dotenv (CLI still wins if set non-empty).
    base_url = (os.environ.get("OPENFLY_BASE_URL") or args.base_url or "").strip().rstrip("/")
    drone_id = (os.environ.get("OPENFLY_STREAM_DRONE_ID") or args.drone_id or "ue-1").strip()

    basic_env = os.environ.get("OPENFLY_BASIC_AUTH", "").strip()
    if basic_env and ":" in basic_env:
        u, p = basic_env.split(":", 1)
        auth_header = _basic_header(u, p)
    elif os.environ.get("OPENFLY_DASHBOARD_BASIC_AUTH_PASSWORD") or args.password:
        pw = os.environ.get("OPENFLY_DASHBOARD_BASIC_AUTH_PASSWORD", args.password)
        user = os.environ.get("OPENFLY_DASHBOARD_BASIC_AUTH_USER", args.user)
        auth_header = _basic_header(user, pw)
    elif args.password:
        auth_header = _basic_header(args.user, args.password)
    else:
        auth_header = None

    token = (os.environ.get("OPENFLY_WS_TOKEN") or args.token or "").strip()
    if not token:
        if not auth_header:
            print(
                "Need token (--token / OPENFLY_WS_TOKEN) or password for bootstrap "
                "(OPENFLY_BASIC_AUTH or OPENFLY_DASHBOARD_BASIC_AUTH_*).",
                file=sys.stderr,
            )
            return 2
        print("Fetching token from /api/ws-auth-bootstrap …", file=sys.stderr)
        token = fetch_ws_token(base_url, auth_header)

    out_path = args.output if args.output is not None else default_out
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ffmpeg not found in PATH; install ffmpeg.", file=sys.stderr)
        return 2

    proc = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-f",
            "mjpeg",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )

    stop = False

    def on_sigint(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_sigint)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_sigint)

    n_frames = 0
    source_frames = 0
    started_wall = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stream = None
    latest_jpeg: bytes | None = None
    reader_done = False
    reader_error: Exception | None = None

    try:
        stream = _open_video_stream(base_url, drone_id, token, auth_header)
        ctype = stream.headers.get("Content-Type", "") or ""
        boundary = _parse_boundary(ctype)
        if "multipart" not in ctype.lower():
            print(f"Warning: unexpected Content-Type {ctype!r}", file=sys.stderr)

        def reader_loop() -> None:
            nonlocal latest_jpeg, source_frames, reader_done, reader_error
            try:
                for jpeg in _iter_jpeg_frames(stream, boundary):
                    if stop:
                        break
                    latest_jpeg = jpeg
                    source_frames += 1
            except Exception as e:  # pragma: no cover
                reader_error = e
            finally:
                reader_done = True

        reader = threading.Thread(target=reader_loop, name="mjpeg-reader", daemon=True)
        reader.start()

        print(
            f"Recording started: wall={started_wall} url={base_url!r} drone_id={drone_id!r} "
            f"duration_sec={args.duration_sec} output_fps={args.output_fps} output={out_path}",
            file=sys.stderr,
            flush=True,
        )

        target_fps = max(0.5, float(args.output_fps))
        tick = 1.0 / target_fps
        duration_sec = max(0.1, float(args.duration_sec))
        t_end = time.monotonic() + max(0.1, float(args.duration_sec))
        t0 = time.monotonic()
        while not stop and time.monotonic() < t_end:
            now = time.monotonic()
            jpeg = latest_jpeg
            if jpeg and proc.stdin:
                target_frames_now = int((now - t0) * target_fps)
                while n_frames < target_frames_now:
                    proc.stdin.write(jpeg)
                    n_frames += 1
                    if n_frames % 50 == 0:
                        print(
                            f"written_frames: {n_frames} source_frames: {source_frames}",
                            file=sys.stderr,
                            flush=True,
                        )
            elif reader_done and source_frames == 0:
                break

            time.sleep(min(tick, 0.05))

        # Pad tail up to duration*fps using the latest available frame so MP4 duration matches request.
        target_total_frames = int(round(duration_sec * target_fps))
        if proc.stdin and latest_jpeg:
            while n_frames < target_total_frames:
                proc.stdin.write(latest_jpeg)
                n_frames += 1

        if reader_error is not None:
            raise reader_error
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read(800)!r}", file=sys.stderr)
        stop = True
    except Exception as e:
        print(f"stream error: {e!r}", file=sys.stderr)
        stop = True
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        if proc.stdin:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        proc.wait(timeout=120)

    print(
        f"done: written_frames={n_frames} source_frames={source_frames} → {out_path}",
        file=sys.stderr,
        flush=True,
    )
    rc = proc.returncode if proc.returncode is not None else 1
    if n_frames == 0:
        return 1 if rc == 0 else (rc if rc not in (0, 255) else 1)
    return 0 if rc in (0, 255) else rc


if __name__ == "__main__":
    raise SystemExit(main())
