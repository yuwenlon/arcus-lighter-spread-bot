#!/usr/bin/env python3
"""Reconcile the bot journal (trades.db) with reality, 2026-12-12 ~15:40.

The bot never reads pairs back from this DB (TradeJournal is write-only
apart from summary()), so hand-reconciling closed pairs is safe.
- CRCL-1: opened by bot.py, closed by the startup orphan rescue in a NEW
  process (no pair record there), so the journal still says OPEN. Mark
  CLOSED; P&L from balance deltas (Lighter +$2.34, Arcus -$2.37).
- SMOKE-1: the 02:31 smoke-test pair, run by smoke_test.py (not bot.py),
  never journaled. Add it so the dashboard totals include real live P&L.
Run on Altare: python3 /root/spread-bot/reconcile_journal.py
"""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8))
con = sqlite3.connect("/root/spread-bot/trades.db")

# 1) CRCL-1: mark CLOSED (rescue close ~15:29:50 CST)
closed_ts = datetime(2026, 12, 12, 15, 29, 50, tzinfo=CST).timestamp()
row = con.execute("SELECT events_json FROM pairs WHERE pair_id='CRCL-1'").fetchone()
ev = json.loads(row[0]) if row else []
ev.append("15:29:50 rescued: Arcus short -2.2550 market-closed, Lighter long "
          "+2.2550 market-closed (startup orphan rescue after reconcile fix); "
          "Lighter +$2.34, Arcus -$2.37, net -$0.04 (balance deltas)")
con.execute(
    "UPDATE pairs SET status='CLOSED', closed_ts=?, close_reason=?, "
    "net_bps=?, net_usd=?, events_json=? WHERE pair_id='CRCL-1'",
    (closed_ts, "startup rescue (reconcile halt fix)", -3.75, -0.0375,
     json.dumps(ev, ensure_ascii=False)))
con.execute(
    "INSERT INTO events (ts, kind, asset, message) VALUES (?,?,?,?)",
    (closed_ts, "close", "CRCL",
     "CRCL-1 closed by startup orphan rescue; net -$0.04 "
     "(balance deltas: Lighter +$2.34, Arcus -$2.37)"))

# 2) SMOKE-1: the 02:31 smoke-test pair (real live P&L, not journaled)
opened = datetime(2026, 12, 12, 2, 26, 41, tzinfo=CST).timestamp()
sclosed = datetime(2026, 12, 12, 2, 31, 0, tzinfo=CST).timestamp()
sev = ["02:26:41 entry: mid 7.80 bps, buy_e 10.62, LONG; Arcus maker SELL "
       "0.0838 @ 128.19, Lighter hedge BUY 0.0838 @ 128.30",
       "02:31 close: Arcus BUY @ 128.17, Lighter SELL @ 128.24; "
       "net -$0.0034 (hand-computed from fills + balance deltas, "
       "see smoke_test_report.md)"]
con.execute(
    "INSERT OR REPLACE INTO pairs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    ("SMOKE-1", "NVDA", "LONG", "maker", 0.0838, "CLOSED", 8.58, opened,
     sclosed, "smoke test", -3.1, -0.0034, None,
     json.dumps(sev, ensure_ascii=False), 0))
con.execute(
    "INSERT INTO events (ts, kind, asset, message) VALUES (?,?,?,?)",
    (sclosed, "close", "NVDA", "SMOKE-1 smoke test closed; net -$0.0034"))
con.commit()
print("pairs:", con.execute(
    "SELECT pair_id, asset, status, net_usd, net_bps FROM pairs").fetchall())
print("closed total:", con.execute(
    "SELECT COUNT(*), ROUND(COALESCE(SUM(net_usd),0),4) FROM pairs "
    "WHERE status='CLOSED'").fetchone())
