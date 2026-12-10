#!/usr/bin/env bash
set -euo pipefail

# Host-side watchdog for UE container health and validator UE timeouts.
# Intended to run from a systemd timer every 1-2 minutes.

STACK_DIR="${STACK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.validator.yml}"
STATE_FILE="${STATE_FILE:-/tmp/xsubnet_ue_watchdog.state}"

UE_TIMEOUT_WINDOW_SEC="${UE_TIMEOUT_WINDOW_SEC:-900}"     # Look back 15m in validator logs.
UE_TIMEOUT_THRESHOLD="${UE_TIMEOUT_THRESHOLD:-3}"         # Restart if >= N timeout events in window.
RESTART_COOLDOWN_SEC="${RESTART_COOLDOWN_SEC:-900}"       # Minimum seconds between restarts.
UE_HEALTH_WAIT_SEC="${UE_HEALTH_WAIT_SEC:-180}"           # Wait for UE health after restart.
OPENFLY_HEALTH_URL="${OPENFLY_HEALTH_URL:-http://127.0.0.1:8765/api/health}"
OPENFLY_HEALTH_TIMEOUT_SEC="${OPENFLY_HEALTH_TIMEOUT_SEC:-3}"
OPENFLY_NOT_READY_GRACE_SEC="${OPENFLY_NOT_READY_GRACE_SEC:-180}"
OPENFLY_NOT_READY_FILE="${OPENFLY_NOT_READY_FILE:-${STATE_FILE}.openfly_not_ready_since}"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[$(ts)] ue-watchdog: $*"; }

compose() {
  docker compose -f "${STACK_DIR}/${COMPOSE_FILE}" "$@"
}

read_state() {
  LAST_RESTART_EPOCH=0
  LAST_REASON=""
  if [[ -f "${STATE_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${STATE_FILE}" || true
  fi
}

write_state() {
  local epoch="$1"
  local reason="$2"
  cat >"${STATE_FILE}" <<EOF
LAST_RESTART_EPOCH=${epoch}
LAST_REASON=${reason@Q}
EOF
}

read_openfly_health() {
  OPENFLY_READY_STATUS="disabled"
  OPENFLY_NOT_READY_FOR=0

  [[ -n "${OPENFLY_HEALTH_URL}" ]] || return 0

  local body=""
  if command -v curl >/dev/null 2>&1; then
    body="$(curl -fsS --max-time "${OPENFLY_HEALTH_TIMEOUT_SEC}" "${OPENFLY_HEALTH_URL}" 2>/dev/null || true)"
  elif command -v wget >/dev/null 2>&1; then
    body="$(wget -q -T "${OPENFLY_HEALTH_TIMEOUT_SEC}" -O - "${OPENFLY_HEALTH_URL}" 2>/dev/null || true)"
  fi

  if grep -q '"ue_ready"[[:space:]]*:[[:space:]]*true' <<<"${body}"; then
    OPENFLY_READY_STATUS="ready"
    rm -f "${OPENFLY_NOT_READY_FILE}" 2>/dev/null || true
    return 0
  fi

  if [[ -n "${body}" ]]; then
    OPENFLY_READY_STATUS="not_ready"
  else
    OPENFLY_READY_STATUS="unavailable"
  fi

  local not_ready_since=""
  if [[ -f "${OPENFLY_NOT_READY_FILE}" ]]; then
    not_ready_since="$(cat "${OPENFLY_NOT_READY_FILE}" 2>/dev/null || true)"
  fi
  if [[ ! "${not_ready_since}" =~ ^[0-9]+$ ]]; then
    not_ready_since="${now_epoch}"
    echo "${not_ready_since}" >"${OPENFLY_NOT_READY_FILE}"
  fi
  OPENFLY_NOT_READY_FOR=$(( now_epoch - not_ready_since ))
}

now_epoch="$(date +%s)"
read_state
read_openfly_health

ue_id="$(compose ps -q openfly-ue || true)"
val_id="$(compose ps -q subnet-validator || true)"

if [[ -z "${ue_id}" ]]; then
  log "openfly-ue container not found via compose; nothing to do."
  exit 0
fi

ue_health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "${ue_id}" 2>/dev/null || echo unknown)"
reason=""

if [[ "${ue_health}" == "unhealthy" ]]; then
  reason="ue_unhealthy"
fi

timeout_count=0
if [[ -z "${reason}" && -n "${val_id}" ]]; then
  timeout_count="$(docker logs --since "${UE_TIMEOUT_WINDOW_SEC}s" "${val_id}" 2>&1 | grep -c "UE synthetic teleport/capture timed out after" || true)"
  timeout_count="${timeout_count:-0}"
  if (( timeout_count >= UE_TIMEOUT_THRESHOLD )); then
    reason="validator_timeouts_${timeout_count}"
  fi
fi

if [[ -z "${reason}" && "${OPENFLY_READY_STATUS}" != "disabled" && "${OPENFLY_READY_STATUS}" != "ready" && "${OPENFLY_NOT_READY_FOR}" -ge "${OPENFLY_NOT_READY_GRACE_SEC}" ]]; then
  reason="openfly_ue_${OPENFLY_READY_STATUS}_${OPENFLY_NOT_READY_FOR}s"
fi

if [[ -z "${reason}" ]]; then
  log "healthy (ue_health=${ue_health}, openfly_ready=${OPENFLY_READY_STATUS}, openfly_not_ready_for_s=${OPENFLY_NOT_READY_FOR}, recent_timeouts=${timeout_count})."
  exit 0
fi

since_last=$(( now_epoch - LAST_RESTART_EPOCH ))
if (( since_last < RESTART_COOLDOWN_SEC )); then
  log "trigger=${reason}, but in cooldown (${since_last}s < ${RESTART_COOLDOWN_SEC}s), skipping."
  exit 0
fi

log "trigger=${reason}; restarting openfly-ue, then subnet-validator."
compose up -d --force-recreate openfly-ue >/dev/null

deadline=$(( now_epoch + UE_HEALTH_WAIT_SEC ))
while :; do
  ue_id="$(compose ps -q openfly-ue || true)"
  [[ -n "${ue_id}" ]] || break
  ue_health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "${ue_id}" 2>/dev/null || echo unknown)"
  if [[ "${ue_health}" == "healthy" ]]; then
    log "openfly-ue is healthy."
    break
  fi
  if (( "$(date +%s)" >= deadline )); then
    log "openfly-ue still not healthy after ${UE_HEALTH_WAIT_SEC}s (status=${ue_health}). Continuing."
    break
  fi
  sleep 2
done

compose up -d --force-recreate subnet-validator >/dev/null
rm -f "${OPENFLY_NOT_READY_FILE}" 2>/dev/null || true
write_state "${now_epoch}" "${reason}"
log "restart sequence completed."
