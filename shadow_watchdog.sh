#!/bin/bash
# Restart the shadow (paper) bot if it died. Cron: */10.
# Never touches the live bot or the sampler.
# Env overrides (for dry-run testing): SHADOW_DIR, SHADOW_PIDFILE, DRY_RUN=1
DIR="${SHADOW_DIR:-/root/spread-bot}"
PIDFILE="${SHADOW_PIDFILE:-$DIR/shadow.pid}"
DRY_RUN="${DRY_RUN:-0}"

pid=$(cat "$PIDFILE" 2>/dev/null)
alive=0
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "shadow_bot.py"; then
    alive=1
  fi
fi
[ "$alive" = 1 ] && exit 0

echo "$(date '+%F %T') shadow dead (pid=${pid:-none}), restarting"
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: would start shadow_bot.py in $DIR"
  exit 0
fi
cd "$DIR" || exit 1
setsid nohup python3 shadow_bot.py >> shadow.log 2>&1 < /dev/null &
