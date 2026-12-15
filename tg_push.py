#!/usr/bin/env python3
"""Telegram push watcher for the two spread bots (read-only).

Watches, for bot1 (main account) and bot2 (sub-account):
  - journal events table (open / pair_closed / pair_aborted /
    pair_rescued / pair_needs_review) in trades.db / trades_bot2.db
  - bot log tail for "HALT:" lines (halts are not journaled)
  - process presence (via /proc cmdline) and log freshness (>5 min
    stale = alert once per incident, plus a recovery notice)

Never touches bot processes, configs or journals (SQLite opened
mode=ro). Sends via Telegram Bot API sendMessage, Chinese text,
CST timestamps. Token/chat_id come from a 600-perm env file
(default /root/spread-bot/tg_push.env):

    TG_BOT_TOKEN=123456:ABC...
    TG_CHAT_ID=-1001234567890

If the env file is missing/incomplete the watcher waits quietly,
re-checking once a minute (one log line), so it can be started
before the token exists.

Dedupe: state file (tg_push_state.json next to this script) records
per-bot last journal event rowid, log inode+offset, and incident
flags. First run seeds offsets at current journal/log end, so
history is never pushed. An event is only marked consumed after a
successful send (or dry-run print).

Usage:
  tg_push.py                 resident watcher (watchdog cron keeps it up)
  tg_push.py --once          one poll cycle then exit
  tg_push.py --test          send one test message and exit
  tg_push.py --find-chat-id  call getUpdates, print chat ids seen
                             (after adding the bot to the group and
                             sending a message there)
  tg_push.py --dry-run       print messages instead of sending
                             (combine with --once / --state / --dir)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

CST = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent
POLL_SEC = 20
STALE_LOG_SEC = 300
SEND_ATTEMPTS = 3
# Telegram flood control (2026-12-15: retrying every POLL_SEC without
# reading retry_after kept the 429 alive for hours and no alert got
# through; then waiting exactly retry_after ~35s and retrying every
# ~1 min ALSO kept it alive from 05:58 past 13:17 -- each retry
# apparently renews the flood window). So on a 429 we wait
# max(retry_after, ladder[streak]) with a long ladder
# 5min -> 15min -> 30min -> 60min cap, sending NOTHING in between,
# giving the flood window a real chance to cool down. A successful
# send resets the ladder. Other consecutive failures back off
# exponentially. State never advances on a failed send, so queued
# alerts are delayed, never dropped.
MAX_BACKOFF_SEC = 3600.0
FLOOD_BACKOFF_LADDER_SEC = (300.0, 900.0, 1800.0, 3600.0)
_send_blocked_until = 0.0
_send_fail_streak = 0
_send_429_streak = 0

BOTS = [
    {"key": "bot1", "label": "机器人1·主账户", "db": "trades.db",
     "log": "live.log", "cmdline_must": "bot.py",
     "cmdline_must_not": "config.bot2.json"},
    {"key": "bot2", "label": "机器人2·子账户", "db": "trades_bot2.db",
     "log": "live_bot2.log", "cmdline_must": "config.bot2.json",
     "cmdline_must_not": None},
]

DIRECTION_CN = {
    "SHORT": "SHORT（空 Lighter / 多 Arcus）",
    "LONG": "LONG（多 Lighter / 空 Arcus）",
}


def now_cst(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), CST).strftime(
        "%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_cst()}] {msg}", flush=True)


# ---------------------------------------------------------------- config
def load_env(path: Path) -> dict:
    env = {}
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    # Process env wins (handy for --find-chat-id before file exists).
    for k in ("TG_BOT_TOKEN", "TG_CHAT_ID"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


# ---------------------------------------------------------------- sending
class TelegramRateLimited(Exception):
    """HTTP 429 from Telegram; retry_after is the server-mandated wait
    in seconds (parameters.retry_after), or None if not provided."""

    def __init__(self, retry_after=None):
        self.retry_after = retry_after
        super().__init__(f"telegram 429 retry_after={retry_after}")


def parse_retry_after(payload) -> float | None:
    """parameters.retry_after from a Telegram error payload, else None."""
    try:
        value = (payload or {}).get("parameters", {}).get("retry_after")
        return float(value) if value is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def _raise_for_tg_error(out) -> None:
    if isinstance(out, dict) and not out.get("ok", True):
        if out.get("error_code") == 429:
            raise TelegramRateLimited(parse_retry_after(out))
        raise RuntimeError(f"telegram api error: {out}")


def tg_api(token: str, method: str, params: dict, timeout: float = 10):
    url = f"https://api.telegram.org/bot{token}/{method}"
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(url, data=data)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        payload = None
        try:
            payload = json.loads(exc.read().decode())
        except Exception:  # noqa: BLE001 - body may not be JSON
            payload = None
        if exc.code == 429:
            raise TelegramRateLimited(parse_retry_after(payload)) from exc
        raise
    _raise_for_tg_error(out)
    return out


def _reset_send_state() -> None:
    global _send_blocked_until, _send_fail_streak, _send_429_streak
    _send_blocked_until = 0.0
    _send_fail_streak = 0
    _send_429_streak = 0


def send_blocked_remaining(now: float | None = None) -> float:
    return max(0.0, _send_blocked_until - (time.time() if now is None
                                           else now))


def _note_send_failure(retry_after: float | None, now: float,
                       rate_limited: bool = False) -> float:
    """Record a failed send; returns the wait before the next attempt.

    429 (rate_limited): wait max(retry_after, ladder[streak]) where
    the ladder is 5/15/30/60 min by consecutive-429 count, capped at
    MAX_BACKOFF_SEC. Waiting exactly retry_after (~35s) and retrying
    every minute kept the 2026-12-15 flood alive for 7+ hours, so
    consecutive 429s must cool down far longer than retry_after.
    Other failures: exponential POLL_SEC * 2^(streak-1), capped."""
    global _send_blocked_until, _send_fail_streak, _send_429_streak
    _send_fail_streak += 1
    if rate_limited:
        _send_429_streak += 1
        ladder = FLOOD_BACKOFF_LADDER_SEC[
            min(_send_429_streak - 1, len(FLOOD_BACKOFF_LADDER_SEC) - 1)]
        wait = min(max(float(retry_after or 0), ladder),
                   MAX_BACKOFF_SEC)
    elif retry_after is not None and retry_after > 0:
        wait = min(float(retry_after), MAX_BACKOFF_SEC)
    else:
        wait = min(POLL_SEC * (2 ** (_send_fail_streak - 1)),
                   MAX_BACKOFF_SEC)
    _send_blocked_until = now + wait
    return wait


def send_message(token: str, chat_id: str, text: str, *,
                 api=None, sleep=None, clock=None) -> bool:
    """True on success. During a flood/backoff window NOTHING is sent
    (returning False at once): hammering the API is what kept the
    2026-12-15 429 alive. The caller keeps state unadvanced, so the
    message is retried after the wait, never dropped."""
    global _send_blocked_until, _send_fail_streak
    api = api or tg_api
    sleep = sleep or time.sleep
    clock = clock or time.time
    remaining = send_blocked_remaining(clock())
    if remaining > 0:
        log(f"send suppressed: telegram backoff {remaining:.0f}s left")
        return False
    delay = 2
    for attempt in range(1, SEND_ATTEMPTS + 1):
        try:
            out = api(token, "sendMessage",
                      {"chat_id": chat_id, "text": text})
            _raise_for_tg_error(out)
            if out.get("ok"):
                _reset_send_state()
                return True
            log(f"sendMessage not ok: {out}")
            break
        except TelegramRateLimited as exc:
            wait = _note_send_failure(exc.retry_after, clock(),
                                      rate_limited=True)
            log(f"sendMessage 429 (streak {_send_429_streak}): "
                f"retry_after {exc.retry_after}s, backing off "
                f"{wait:.0f}s ({wait / 60:.0f}min ladder), "
                f"alert queued, state not advanced")
            return False
        except Exception as exc:  # network / HTTP / JSON
            log(f"sendMessage attempt {attempt} failed: {exc}")
        if attempt < SEND_ATTEMPTS:
            sleep(delay)
            delay *= 2.5
    wait = _note_send_failure(None, clock())
    log(f"sendMessage failed; exponential backoff {wait:.0f}s "
        f"(streak {_send_fail_streak}), alert queued")
    return False


# ---------------------------------------------------------------- state
def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False))
    tmp.replace(path)


# ---------------------------------------------------------------- journal
def journal_events(db_path: Path, after_rowid: int):
    """(rows, max_rowid) for events after `after_rowid`; read-only."""
    if not db_path.exists():
        return [], after_rowid
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute(
            "SELECT rowid, ts, kind, asset, message FROM events "
            "WHERE rowid > ? ORDER BY rowid", (after_rowid,)).fetchall()
        mx = con.execute(
            "SELECT COALESCE(MAX(rowid), 0) FROM events").fetchone()[0]
        return rows, mx
    finally:
        con.close()


def pair_row(db_path: Path, pair_id: str):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT * FROM pairs WHERE pair_id = ?",
                          (pair_id,)).fetchone()
        return dict(row) if row else None
    finally:
        con.close()


OPEN_RE = re.compile(
    r"^(LONG|SHORT) maker tranche (\d+) entry (-?[\d.]+) bps")
PAIR_RE = re.compile(r"^(\S+) (LONG|SHORT) net (\S+)")


def format_journal_event(bot: dict, db_path: Path, row) -> str | None:
    _rowid, ts, kind, asset, message = row
    label, when = bot["label"], now_cst(ts)
    if kind == "open":
        m = OPEN_RE.match(message or "")
        if m:
            direction, tranche, entry = m.groups()
            return (f"🔵 开仓｜{label}\n{asset} {DIRECTION_CN[direction]}"
                    f" 第{tranche}档\n进场价差 {float(entry):.2f} bps"
                    f"\n{when} CST")
        return f"🔵 开仓｜{label}\n{asset} {message}\n{when} CST"
    if kind in ("pair_closed", "pair_aborted", "pair_rescued",
                "pair_needs_review"):
        m = PAIR_RE.match(message or "")
        pair_id = m.group(1) if m else "?"
        direction = m.group(2) if m else ""
        pair = pair_row(db_path, pair_id) if m else None
        reason = (pair or {}).get("close_reason") or ""
        net = (pair or {}).get("net_usd")
        stop_loss = kind == "pair_closed" and reason.startswith("stop-loss")
        if stop_loss:
            head = "🔴 止损平仓"
        elif kind == "pair_closed":
            if net is not None and net > 0:
                head = "🟢 盈利平仓"
            elif net is not None and net < 0:
                head = "🔴 亏损平仓"
            else:  # net == 0 or 待对账
                head = "⚪ 平仓"
        elif kind == "pair_rescued":
            head = "🔴 孤儿腿救援平仓（需人工复核）"
        elif kind == "pair_needs_review":
            head = "🔴 需人工复核"
        else:
            head = "🟠 开仓中止"
        lines = [f"{head}｜{label}",
                 f"{pair_id} {DIRECTION_CN.get(direction, direction)}"]
        if kind == "pair_closed":
            if net is None:
                lines.append("⚪ 净盈亏：待对账（journal 未记）")
            elif stop_loss:
                # Head already carries the 🔴; don't stack a second one.
                lines.append(f"净盈亏：{net:+.4f} U")
            else:
                dot = "🟢" if net > 0 else "🔴" if net < 0 else "⚪"
                lines.append(f"{dot} 净盈亏：{net:+.4f} U")
        if reason:
            lines.append(f"原因：{reason}")
        lines.append(f"{when} CST")
        return "\n".join(lines)
    return None  # unknown kinds are not pushed


# ---------------------------------------------------------------- log tail
def new_log_lines(log_path: Path, state: dict):
    """Lines appended since last poll. Handles rotation/truncation by
    inode+size check. Updates state in place; returns (lines, ok) --
    caller must only persist state after successful sends."""
    try:
        st = log_path.stat()
    except OSError:
        return [], False
    inode, offset = state.get("log_inode"), state.get("log_offset", 0)
    if inode != st.st_ino or offset > st.st_size:
        offset = 0 if inode is not None else st.st_size  # first sight: seed
    lines = []
    if st.st_size > offset:
        with log_path.open("rb") as fh:
            fh.seek(offset)
            raw = fh.read()
        # Only consume complete lines; keep a partial tail for next poll.
        cut = raw.rfind(b"\n")
        if cut >= 0:
            lines = raw[:cut].decode("utf-8", "replace").splitlines()
            offset += cut + 1
    state["log_inode"], state["log_offset"] = st.st_ino, offset
    return lines, True


def halt_messages(bot: dict, lines: list[str]) -> list[str]:
    out = []
    for line in lines:
        if "HALT" in line and '"assets"' not in line:
            fp = hashlib.sha1(line.encode()).hexdigest()[:12]
            out.append(f"🔴 HALT｜{bot['label']}\n{line.strip()[:300]}"
                       f"\n{now_cst()} CST\n(指纹 {fp})")
    return out


# ---------------------------------------------------------------- health
def bot_alive(bot: dict) -> bool:
    proc = Path("/proc")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(
                b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "tg_push" in cmd:
            continue
        if bot["cmdline_must"] in cmd and (
                not bot["cmdline_must_not"]
                or bot["cmdline_must_not"] not in cmd):
            return True
    return False


def health_messages(bot: dict, base: Path, state: dict,
                    now: float) -> list[str]:
    """Alert once per incident; recovery notice when it clears."""
    msgs = []
    alive = bot_alive(bot)
    log_path = base / bot["log"]
    try:
        stale = now - log_path.stat().st_mtime > STALE_LOG_SEC
    except OSError:
        stale = True
    for flag, bad, text in (
        ("dead", not alive, "进程消失（/proc 里找不到）"),
        ("stale", alive and stale,
         f"日志超过 {STALE_LOG_SEC // 60} 分钟无更新"),
    ):
        was = state.get(flag, False)
        if bad and not was:
            msgs.append(f"🔴 异常｜{bot['label']}\n{text}"
                        f"\n{now_cst(now)} CST")
        elif was and not bad and flag == "dead":
            msgs.append(f"🟢 恢复｜{bot['label']}\n进程已回来"
                        f"\n{now_cst(now)} CST")
        state[flag] = bad
    return msgs


# ---------------------------------------------------------------- poll
def poll_once(base: Path, state: dict, deliver) -> bool:
    """One cycle. deliver(text)->bool. Returns True if state may be
    persisted (all messages delivered); on a failed send the cycle
    stops and state is NOT advanced for undelivered items."""
    now = time.time()
    for bot in BOTS:
        bs = state.setdefault(bot["key"], {})
        db_path = base / bot["db"]
        # Journal events.
        if "event_rowid" not in bs:  # first run: seed, never push history
            _, bs["event_rowid"] = journal_events(db_path, 0)
            log(f"{bot['key']}: seeded journal at rowid {bs['event_rowid']}")
        else:
            rows, _ = journal_events(db_path, bs["event_rowid"])
            for row in rows:
                text = format_journal_event(bot, db_path, row)
                if text is not None and not deliver(text):
                    return False
                bs["event_rowid"] = row[0]
        # Log HALT lines (work on a copy; commit offsets only on success).
        probe = dict(bs)
        lines, _ok = new_log_lines(base / bot["log"], probe)
        for text in halt_messages(bot, lines):
            if not deliver(text):
                return False
        bs.update({k: probe[k] for k in ("log_inode", "log_offset")
                   if k in probe})
        # Health.
        probe = dict(bs)
        for text in health_messages(bot, base, probe, now):
            if not deliver(text):
                return False
        bs.update({k: probe[k] for k in ("dead", "stale") if k in probe})
    return True


def find_chat_id(token: str) -> int:
    out = tg_api(token, "getUpdates", {"timeout": 0})
    seen = {}
    for upd in out.get("result", []):
        chat = (upd.get("message") or upd.get("my_chat_member")
                or {}).get("chat") or {}
        if chat.get("id") is not None:
            seen[chat["id"]] = chat.get("title") or chat.get(
                "username") or chat.get("type")
    if not seen:
        print("没看到任何 chat：确认机器人已拉进群、且群里发过一条消息，"
              "再重试。")
        return 1
    for cid, title in seen.items():
        print(f"TG_CHAT_ID={cid}  # {title}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Spread-bot Telegram watcher")
    ap.add_argument("--dir", default=str(HERE),
                    help="bot directory (journals/logs/state live here)")
    ap.add_argument("--env", default=None,
                    help="env file (default <dir>/tg_push.env)")
    ap.add_argument("--state", default=None,
                    help="state file (default <dir>/tg_push_state.json)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test", action="store_true",
                    help="send one test message and exit")
    ap.add_argument("--find-chat-id", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print messages instead of sending")
    args = ap.parse_args(argv)
    base = Path(args.dir)
    env_path = Path(args.env) if args.env else base / "tg_push.env"
    state_path = (Path(args.state) if args.state
                  else base / "tg_push_state.json")

    if args.find_chat_id:
        token = load_env(env_path).get("TG_BOT_TOKEN")
        if not token:
            print(f"缺 TG_BOT_TOKEN（{env_path} 或环境变量）")
            return 2
        return find_chat_id(token)

    def deliver_factory(env):
        if args.dry_run:
            def deliver(text):
                print("---- would send ----\n" + text, flush=True)
                return True
            return deliver
        return lambda text: send_message(
            env["TG_BOT_TOKEN"], env["TG_CHAT_ID"], text)

    if args.test:
        env = load_env(env_path)
        if not args.dry_run and not (env.get("TG_BOT_TOKEN")
                                     and env.get("TG_CHAT_ID")):
            print(f"缺 TG_BOT_TOKEN/TG_CHAT_ID（{env_path}）")
            return 2
        ok = deliver_factory(env)(
            "✅ TG 推送测试｜差价机器人\n机器人1·主账户 / 机器人2·子账户 "
            "开仓、平仓、止损、HALT、异常都会推到这里\n"
            "颜色标记示例（测试文案，不是真实成交）：\n"
            "🔵 开仓示例\n"
            "🟢 盈利示例 +$0.12\n"
            "🔴 亏损示例 −$0.08\n"
            "⚪ 待对账示例\n"
            f"{now_cst()} CST")
        print("test sent" if ok else "test FAILED")
        return 0 if ok else 1

    waited = False
    while True:
        env = load_env(env_path)
        ready = args.dry_run or (env.get("TG_BOT_TOKEN")
                                 and env.get("TG_CHAT_ID"))
        if not ready:
            if args.once:
                print(f"缺 TG_BOT_TOKEN/TG_CHAT_ID（{env_path}），退出")
                return 2
            if not waited:
                log(f"waiting for {env_path} (TG_BOT_TOKEN/TG_CHAT_ID)")
                waited = True
            time.sleep(60)
            continue
        waited = False
        state = load_state(state_path)
        if poll_once(base, state, deliver_factory(env)):
            save_state(state_path, state)
        else:
            log("delivery failed; state not advanced, will retry")
        if args.once:
            return 0
        # Sleep out any Telegram flood/backoff window in full: polling
        # (and re-sending) every POLL_SEC during a 429 is what kept
        # the 2026-12-15 flood limit alive.
        time.sleep(max(POLL_SEC, send_blocked_remaining()))


if __name__ == "__main__":
    sys.exit(main())
