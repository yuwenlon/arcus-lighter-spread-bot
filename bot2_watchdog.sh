#!/bin/bash
# Restart bot #2 (sub-accounts, 5/7/9 ladder) if it died. Cron: */10.
# Never touches bot #1, the shadow bot, or the sampler.
# NOTE: restart with an open position triggers startup orphan rescue
# (market-close + stop for review) -- still better than a dead bot
# holding a naked pair. Env overrides for dry-run: BOT2_DIR,
# BOT2_PIDFILE, DRY_RUN=1
DIR="${BOT2_DIR:-/root/spread-bot}"
PIDFILE="${BOT2_PIDFILE:-$DIR/bot2.pid}"
DRY_RUN="${DRY_RUN:-0}"

pid=$(cat "$PIDFILE" 2>/dev/null)
alive=0
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "config.bot2.json"; then
    alive=1
  fi
fi
[ "$alive" = 1 ] && exit 0

echo "$(date '+%F %T') bot2 dead (pid=${pid:-none}), restarting"
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: would start bot.py --config config.bot2.json in $DIR"
  exit 0
fi
cd "$DIR" || exit 1
setsid nohup python3 bot.py --config config.bot2.json --live \
  --i-understand-live --no-proxy \
  --warmup-db /root/sampling/basis_lighter_rh.db \
  --pidfile "$DIR/bot2.pid" >> live_bot2.log 2>&1 < /dev/null &
