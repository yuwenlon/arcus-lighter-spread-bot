#!/usr/bin/env python3
"""Fix the 2026-12-12 pair-ID collision in the bot journal (trades.db).

What happened: the 22:23 CRCL pair opened as CRCL-1 (per-process counter
restarted at 1), and TradeJournal.record_pair's INSERT OR REPLACE
overwrote the closed morning CRCL-1 row (net -$0.0375). The journal
summary then read 1 closed pair / -$0.0034 instead of 2 / -$0.0409.

What this does (idempotent -- safe to re-run, e.g. at restart time if
the old bot's close-write overwrote the morning row again):
  1. The 22:23 pair (opened 2026-12-12 22:23:38 CST, qty 2.1882197,
     entry 3.94 bps), wherever it sits, is renamed to the next free
     CRCL-N id (CRCL-2) if it is still called CRCL-1.
  2. The morning pair (opened 04:46:11, qty 2.2550329, entry 1.67 bps)
     is restored as a CLOSED CRCL-1 row if it is missing, with the exact
     values from reconcile_journal.py / the dashboard snapshot.
Rows are matched by opened_ts + qty, never by pair_id alone, so a
re-overwrite is repaired the same way. The bot never reads pairs back
from this DB, so editing it while the bot runs is safe; the running
bot only writes on pair status changes.

Usage (on Altare): python3 /root/spread-bot/fix_journal_collision.py
  [--db /root/spread-bot/trades.db]
"""
import argparse
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8))

# Morning CRCL-1 (closed by the 15:29:50 startup orphan rescue).
MORNING_OPENED_TS = datetime(2026, 12, 12, 4, 46, 11, tzinfo=CST).timestamp()
MORNING_CLOSED_TS = datetime(2026, 12, 12, 15, 29, 50, tzinfo=CST).timestamp()
MORNING_QTY = 2.2550329
MORNING_ENTRY_BPS = 1.6663253378357072

# 22:23 CRCL pair (still open when this script was written).
CURRENT_OPENED_TS = datetime(2026, 12, 12, 22, 23, 38, tzinfo=CST).timestamp()
CURRENT_QTY = 2.1882197


def find_row(con, opened_ts, qty):
    """Find a pair row by opened_ts (+/-10s) and qty (+/-1e-6)."""
    for row in con.execute(
            "SELECT pair_id, asset, direction, route, qty, status,"
            " entry_basis_bps, opened_ts, closed_ts, close_reason, net_bps,"
            " net_usd FROM pairs WHERE asset='CRCL'"):
        if abs(row[7] - opened_ts) <= 10 and abs(row[4] - qty) <= 1e-6:
            return row
    return None


def max_suffix(con, asset):
    best = 0
    for (pid,) in con.execute("SELECT pair_id FROM pairs"):
        if pid.startswith(asset + "-"):
            tail = pid[len(asset) + 1:]
            if tail.isdigit():
                best = max(best, int(tail))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/root/spread-bot/trades.db")
    args = ap.parse_args()
    con = sqlite3.connect(args.db)

    # 1) The 22:23 pair must not be called CRCL-1.
    cur = find_row(con, CURRENT_OPENED_TS, CURRENT_QTY)
    if cur is not None:
        if cur[0] == "CRCL-1":
            nxt = f"CRCL-{max_suffix(con, 'CRCL') + 1}"
            con.execute("UPDATE pairs SET pair_id=? WHERE pair_id='CRCL-1'",
                        (nxt,))
            print(f"renamed 22:23 pair CRCL-1 -> {nxt} (status {cur[5]})")
        else:
            print(f"22:23 pair already {cur[0]} (status {cur[5]}), no rename")
    else:
        print("22:23 pair row not found (already reconciled elsewhere?)")

    # 2) The morning pair must exist as CLOSED CRCL-1.
    morn = find_row(con, MORNING_OPENED_TS, MORNING_QTY)
    if morn is None:
        events = [
            "04:46:11 entry: LONG maker, entry 1.67 bps, qty 2.2550329 "
            "(events_json reconstructed -- the original row was overwritten "
            "by the 22:23 CRCL-1; numbers from reconcile_journal.py)",
            "15:29:50 rescued: Arcus short -2.2550 market-closed, Lighter "
            "long +2.2550 market-closed (startup orphan rescue after "
            "reconcile fix); Lighter +$2.34, Arcus -$2.37, net -$0.04 "
            "(balance deltas)",
        ]
        con.execute(
            "INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("CRCL-1", "CRCL", "LONG", "maker", MORNING_QTY, "CLOSED",
             MORNING_ENTRY_BPS, MORNING_OPENED_TS, MORNING_CLOSED_TS,
             "startup rescue (reconcile halt fix)", -3.75, -0.0375, None,
             json.dumps(events, ensure_ascii=False), 0))
        print("restored morning CRCL-1 CLOSED (net -$0.0375)")
    else:
        print(f"morning pair present as {morn[0]} (status {morn[5]}, "
              f"net {morn[11]}), no restore")

    con.commit()
    print("pairs:", con.execute(
        "SELECT pair_id, asset, status, net_usd FROM pairs").fetchall())
    closed = con.execute(
        "SELECT COUNT(*), ROUND(COALESCE(SUM(net_usd),0),4) FROM pairs "
        "WHERE status='CLOSED'").fetchone()
    print("closed summary (count, total_net_usd):", closed)
    if cur is not None and cur[5] == "OPEN":
        if closed == (2, -0.0409):
            print("OK: journal matches the dashboard snapshot "
                  "(2 closed, -$0.0409)")
        else:
            print("NOTE: closed summary differs from the expected "
                  "(2, -0.0409) -- check before restarting the bot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
