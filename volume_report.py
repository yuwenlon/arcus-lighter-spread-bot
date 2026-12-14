#!/usr/bin/env python3
"""Per-venue cumulative filled notional for the spread bot (read-only).

Lighter: exact fills from the account trades API (bot trades only, 2026-12-12).
Arcus: no fills endpoint in the client; computed from the journal, with
rescue closes priced at the sampler's Arcus mid at each pair's closed_ts
(estimate, within ~0.1%). The journal records basis, not fill prices, so
Arcus entry prices live in ENTRY_PX below -- add a row when a pair closes.
Run on Altare: python3 /root/spread-bot/volume_report.py
"""
import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8))
KEY_FILE = "/root/spread-bot/lighter.key"
BOT_DAY = datetime(2026, 12, 12, 0, 0, tzinfo=CST).timestamp()
# Lighter market_id -> symbol (RH chain)
MID2SYM = {1: "BTC", 0: "ETH", 3: "SOL", 15: "NVDA", 4110: "SNDK", 29: "AMD",
           26: "SPY", 10: "AAPL", 24: "CRCL", 25: "QQQ"}
# Arcus maker-leg entry fill price per pair (from journal events / fills).
ENTRY_PX = {"SMOKE-1": 128.19, "CRCL-1": 44.23, "CRCL-2": 45.7}
# Known non-rescue close prices (SMOKE-1 closed by signal, not rescue).
CLOSE_PX = {"SMOKE-1": 128.17}


async def lighter_fills():
    from typed_lighter import Lighter
    key = open(KEY_FILE).read().strip()
    async with Lighter.new(network="robinhood", account_index=55742,
                           api_key_index=6, api_private_key=key) as client:
        tr = await client.api.account.orders.trades(
            'timestamp', limit=20, account_index=55742, sort_dir='desc')
    return tr


def main():
    tr = asyncio.run(lighter_fills())
    fills = tr if isinstance(tr, list) else tr.get("trades", tr)
    lighter_vol = 0.0
    print("=== Lighter fills (bot day 2026-12-12) ===")
    for f in fills:
        # timestamp is an ISO string, e.g. "2026-12-12 07:29:54.706000+00:00"
        raw_ts = f.get("timestamp") or f.get("time") or f.get("created_at")
        if not raw_ts:
            continue
        try:
            tsf = datetime.fromisoformat(str(raw_ts)).timestamp()
        except ValueError:
            continue
        if tsf < BOT_DAY:
            continue
        size = float(f.get("size") or f.get("qty") or 0)
        price = float(f.get("price") or f.get("avg_price") or 0)
        sym = MID2SYM.get(f.get("market_id"), str(f.get("market_id")))
        dt = datetime.fromtimestamp(tsf, tz=CST).strftime("%H:%M:%S")
        # usd_amount is the exact filled notional; fall back to size*price
        notional = float(f.get("usd_amount") or abs(size * price))
        lighter_vol += notional
        print(f"{dt} {sym} {size} @ {price} = ${notional:.2f}")
    print(f"Lighter cumulative volume: ${lighter_vol:.2f}")

    # Arcus: journal prices + sampler mid for rescue closes
    print("\n=== Arcus (journal prices) ===")
    jcon = sqlite3.connect("/root/spread-bot/trades.db")
    scon = sqlite3.connect("/root/sampling/basis_lighter_rh.db")
    arcus_vol = 0.0
    for pair_id, asset, qty, closed_ts in jcon.execute(
            "SELECT pair_id, asset, qty, closed_ts FROM pairs "
            "WHERE status='CLOSED' ORDER BY opened_ts"):
        if pair_id not in ENTRY_PX:
            print(f"WARNING: no Arcus entry price for {pair_id}, skipped")
            continue
        open_leg = qty * ENTRY_PX[pair_id]
        if pair_id in CLOSE_PX:
            close_px = CLOSE_PX[pair_id]
            close_note = "journal close price"
        else:
            row = scon.execute(
                "SELECT a_mid FROM samples WHERE asset=? "
                "ORDER BY ABS(ts - ?) LIMIT 1",
                (asset, closed_ts)).fetchone()
            close_px = row[0] if row else None
            close_note = "sampler mid (est.)"
        close_leg = qty * close_px if close_px else 0.0
        arcus_vol += open_leg + close_leg
        print(f"{pair_id}: {qty}x{ENTRY_PX[pair_id]} + {qty}x{close_px} "
              f"({close_note}) = ${open_leg + close_leg:.2f}")
    print(f"Arcus cumulative volume: ${arcus_vol:.2f} "
          f"(rescue close legs estimated from sampler mid)")
    print(f"\nTOTAL: ${lighter_vol + arcus_vol:.2f}")


if __name__ == "__main__":
    main()
