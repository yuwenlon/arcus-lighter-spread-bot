#!/bin/bash
# Keep tg_push.py (Telegram watcher) alive. Cron: */10.
# Same pattern as bot2_watchdog.sh. Never touches the bots.
# Env overrides for dry-run: TG_PUSH_DIR, TG_PUSH_PIDFILE, DRY_RUN=1
DIR="${TG_PUSH_DIR:-/root/spread-bot}"
PIDFILE="${TG_PUSH_PIDFILE:-$DIR/tg_push.pid}"
DRY_RUN="${DRY_RUN:-0}"

pid=$(cat "$PIDFILE" 2>/dev/null)
alive=0
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "tg_push.py"; then
    alive=1
  fi
fi
[ "$alive" = 1 ] && exit 0

echo "$(date '+%F %T') tg_push dead (pid=${pid:-none}), restarting"
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: would start tg_push.py in $DIR"
  exit 0
fi
cd "$DIR" || exit 1
setsid nohup python3 tg_push.py --dir "$DIR" \
  >> tg_push.log 2>&1 < /dev/null &
echo $! > "$PIDFILE"
