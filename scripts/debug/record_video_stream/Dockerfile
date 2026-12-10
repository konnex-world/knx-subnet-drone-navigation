# Minimal image: Python stdlib + ffmpeg (no pip deps).
# Tree under /work matches the repo so _repo_root() resolves like on the host.
#
# Build from xsubnet-template:
#   docker build -t xsubnet-openfly-stream-record:local \\
#     -f scripts/debug/record_video_stream/Dockerfile scripts/debug/record_video_stream
FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
RUN mkdir -p scripts/debug/record_video_stream/out
COPY openfly_stream_to_mp4.py /work/scripts/debug/record_video_stream/openfly_stream_to_mp4.py

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python3", "-u", "/work/scripts/debug/record_video_stream/openfly_stream_to_mp4.py"]
