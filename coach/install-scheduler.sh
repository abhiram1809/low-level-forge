#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPM_GLOBAL_BIN="${HOME}/.npm-global/bin"
NODE_BIN="$(command -v node || echo /usr/bin/node)"
SYSTEMD_DIR="${HOME}/.config/systemd/user"
SERVICE_FILE="${SYSTEMD_DIR}/low-level-forge-coach.service"
TIMER_FILE="${SYSTEMD_DIR}/low-level-forge-coach.timer"

MODE="${1:---print-only}"

SERVICE_CONTENT="[Unit]
Description=Low-Level Forge Strict Telegram Coach (Codex GPT-6 Luna)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
WorkingDirectory=${PROJECT_ROOT}
Environment=\"PATH=${NPM_GLOBAL_BIN}:/usr/local/bin:/usr/bin:/bin\"
ExecStart=${NODE_BIN} ${PROJECT_ROOT}/coach/strict_coach.mjs
"

TIMER_CONTENT="[Unit]
Description=Low-Level Forge Luna Coach (12:00 PM + 9:00 PM daily alerts + 10:30 PM no-submission fury escalation)

[Timer]
OnBootSec=3min
OnCalendar=*-*-* 12:00:00
OnCalendar=*-*-* 21:00:00
OnCalendar=*-*-* 22:30:00
OnCalendar=*-*-* *:30:00
Persistent=true

[Install]
WantedBy=timers.target
"

CRON_FALLBACK="# Fallback crontab entries (crontab -e) — 12:00 PM Alert #1, 9:00 PM Alert #2, 10:30 PM Fury Escalation:
@reboot sleep 180 && PATH=${NPM_GLOBAL_BIN}:/usr/local/bin:/usr/bin ${NODE_BIN} ${PROJECT_ROOT}/coach/strict_coach.mjs >> ${PROJECT_ROOT}/data/coach.log 2>&1
0 12,21 * * * PATH=${NPM_GLOBAL_BIN}:/usr/local/bin:/usr/bin ${NODE_BIN} ${PROJECT_ROOT}/coach/strict_coach.mjs >> ${PROJECT_ROOT}/data/coach.log 2>&1
30 22 * * * PATH=${NPM_GLOBAL_BIN}:/usr/local/bin:/usr/bin ${NODE_BIN} ${PROJECT_ROOT}/coach/strict_coach.mjs >> ${PROJECT_ROOT}/data/coach.log 2>&1
"

case "${MODE}" in
  --print-only)
    echo "=== ${SERVICE_FILE} ==="
    printf "%s\n" "${SERVICE_CONTENT}"
    echo "=== ${TIMER_FILE} ==="
    printf "%s\n" "${TIMER_CONTENT}"
    echo "=== Fallback Crontab ==="
    printf "%s\n" "${CRON_FALLBACK}"
    ;;
  --install)
    mkdir -p "${SYSTEMD_DIR}"
    printf "%s" "${SERVICE_CONTENT}" > "${SERVICE_FILE}"
    printf "%s" "${TIMER_CONTENT}" > "${TIMER_FILE}"
    systemctl --user daemon-reload
    systemctl --user enable --now low-level-forge-coach.timer
    echo "Installed and enabled low-level-forge-coach.timer:"
    systemctl --user status low-level-forge-coach.timer --no-pager || true
    ;;
  *)
    echo "Usage: $0 [--print-only | --install]" >&2
    exit 1
    ;;
esac
