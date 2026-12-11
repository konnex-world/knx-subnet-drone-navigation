# Python runtime for the planner neurons (code is mounted, see docker-compose.cpu.yml).
#   docker build -f docker/Dockerfile -t knx-drone-planner:local .
#   PLANNER_IMAGE=knx-drone-planner:local docker compose -f docker-compose.cpu.yml --profile dry up -d
FROM python:3.11-slim
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir bittensor==9.7.0 "transformers>=4.40" numpy
WORKDIR /app
