#!/bin/bash
# ============================================================
# Pellets Analyzer - Docker Entrypoint Script
# Runs as root, fixes permissions, then drops to appuser
# ============================================================

set -e

# Ensure data directories exist and are writable by appuser
mkdir -p /app/data /app/Uploads /app/sessions /app/app/services/models /app/models/v2
chown -R appuser:appuser /app/data /app/Uploads /app/sessions /app/app/services/models /app/models/v2

# Cleanup old temporary uploads (>7 days) and expired sessions (>14 days)
find /app/Uploads -type f -mtime +7 -delete 2>/dev/null || true
find /app/sessions -type f -mtime +14 -delete 2>/dev/null || true

# Retention legacy-моделей: dry-run по умолчанию.
# Реальное удаление только при явном opt-in CLEANUP_APPLY=1.
CLEANUP_MODE_ARGS=(--dry-run)
if [ "${CLEANUP_APPLY:-0}" = "1" ] || [ "${CLEANUP_APPLY:-}" = "true" ] || [ "${CLEANUP_APPLY:-}" = "True" ]; then
  CLEANUP_MODE_ARGS=(--apply)
fi
python /app/scripts/cleanup_models.py \
  --models-dir /app/app/services/models \
  --db-path /app/data/pellets_data.db \
  --days 30 \
  --keep-min 3 \
  "${CLEANUP_MODE_ARGS[@]}" || true

# Drop privileges and run the main command
exec gosu appuser "$@"
