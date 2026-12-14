"""Trade journal (SQLite). The bot's own DB -- never the sampling DBs.

Tables:
  pairs: one row per pair, updated as its lifecycle advances.
  events: append-only log (signals, fills, halts, rescues).
Dry-run and replay write here with dry_run=1; live mode (later) writes
dry_run=0. Nothing here is ever sent anywhere.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class TradeJournal:
    def __init__(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS pairs ("
            " pair_id TEXT PRIMARY KEY, asset TEXT, direction TEXT, route TEXT,"
            " qty REAL, status TEXT, entry_basis_bps REAL, opened_ts REAL,"
            " closed_ts REAL, close_reason TEXT, net_bps REAL, net_usd REAL,"
            " net_usd_bps_math REAL, events_json TEXT, dry_run INTEGER)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            " ts REAL, kind TEXT, asset TEXT, message TEXT)")
        self.conn.commit()

    def record_pair(self, pair, dry_run: bool = True) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO pairs (pair_id, asset, direction, route,"
            " qty, status, entry_basis_bps, opened_ts, closed_ts, close_reason,"
            " net_bps, net_usd, net_usd_bps_math, events_json, dry_run)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (pair.pair_id, pair.asset, pair.direction, pair.route, pair.qty,
             pair.status, pair.entry_basis_bps, pair.opened_ts, pair.closed_ts,
             pair.close_reason, pair.net_bps, pair.net_usd,
             pair.net_usd_bps_math, json.dumps(pair.events,
                                               ensure_ascii=False),
             1 if dry_run else 0))
        self.conn.commit()

    def record_event(self, kind: str, asset: str, message: str,
                     ts: float | None = None) -> None:
        self.conn.execute(
            "INSERT INTO events (ts, kind, asset, message) VALUES (?,?,?,?)",
            (ts if ts is not None else time.time(), kind, asset, message))
        self.conn.commit()

    def max_pair_suffix(self, asset: str) -> int:
        """Highest numeric suffix among pair_ids like 'CRCL-3' for this
        asset (0 = none). IDs that do not match the ASSET-<int> shape
        (e.g. SMOKE-1) do not count. PairManager seeds its per-asset
        counter from this so an ID is never reused across restarts --
        the 2026-12-12 CRCL-1 collision (a new CRCL-1 overwrote the
        closed morning CRCL-1 via INSERT OR REPLACE) must not recur."""
        best = 0
        for (pid,) in self.conn.execute("SELECT pair_id FROM pairs"):
            if pid.startswith(asset + "-"):
                tail = pid[len(asset) + 1:]
                if tail.isdigit():
                    best = max(best, int(tail))
        return best

    def summary(self) -> dict:
        row = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(net_usd), 0), "
            "COALESCE(SUM(net_bps), 0) FROM pairs "
            "WHERE status='CLOSED'").fetchone()
        by_status = dict(self.conn.execute(
            "SELECT status, COUNT(*) FROM pairs GROUP BY status").fetchall())
        by_asset = dict(self.conn.execute(
            "SELECT asset, COUNT(*) FROM pairs WHERE status='CLOSED' "
            "GROUP BY asset").fetchall())
        return {
            "closed_pairs": row[0],
            "total_net_usd": row[1],
            "total_net_bps": row[2],
            "by_status": by_status,
            "closed_by_asset": by_asset,
        }

    def close(self) -> None:
        self.conn.close()
