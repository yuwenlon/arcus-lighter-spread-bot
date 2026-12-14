#!/usr/bin/env python3
"""Set Lighter RH leverage to 5x CROSS for the 7 bot markets on sub-account (bot #2). RUN ON ALTARE ONLY.

DO NOT RUN WHILE ANY POSITION EXISTS: changing leverage/margin mode with
an open position is rejected by the venue. This script checks flatness
first (account.get positions must all be zero) and refuses otherwise.
No orders are placed. Never prints the key.

Run AFTER the open CRCL pair has closed and both venues are verified
flat, BEFORE restarting the bot on the ladder config (config.json
leverage 5, margin_mode cross). Verifies by re-reading the account:
expect initial_margin_fraction "20.00" and margin_mode 0 (cross) on
all 7 markets.

imf is in 1e-4 units: 10000 / 5 = 2000. margin_mode "cross" is the
string the SDK takes (set_lev_nvda.py used "isolated" the same way).

Usage (on Altare): python3 /root/spread-bot/set_leverage_5x_cross_lighter.py
"""
import asyncio
import json

from typed_lighter import Lighter

KEY_FILE = "/root/spread-bot/lighter_sub.key"
ACCOUNT_INDEX = 281474976707955
API_KEY_INDEX = 5
# market_id per symbol (matches config / resolve_lighter_ids).
MARKETS = {"NVDA": 15, "SNDK": 4110, "AMD": 29, "SPY": 26, "AAPL": 10,
           "CRCL": 24, "QQQ": 25}


async def main():
    key = open(KEY_FILE).read().strip()
    async with Lighter.new(network="robinhood", account_index=ACCOUNT_INDEX,
                           api_key_index=API_KEY_INDEX,
                           api_private_key=key) as client:
        acct = await client.api.account.get(
            {"by": "index", "value": ACCOUNT_INDEX})
        positions = acct["accounts"][0].get("positions", [])
        open_pos = [p for p in positions
                    if float(p.get("position") or 0) != 0.0]
        if open_pos:
            print("REFUSED: not flat -- close everything first:")
            for p in open_pos:
                print(" ", p.get("symbol"), "position:", p.get("position"))
            return 2
        print("flat on all markets, setting 5x cross (imf=2000) ...")
        failed = []
        for sym, mid in MARKETS.items():
            resp = await client.tx.update_leverage(
                market_index=mid, initial_margin_fraction=2000,
                margin_mode="cross")
            print("update_leverage", sym, mid, "-> code",
                  resp.get("code"), "tx", str(resp.get("tx_hash"))[:16])
            if resp.get("code") != 200:
                failed.append(sym)
        acct = await client.api.account.get(
            {"by": "index", "value": ACCOUNT_INDEX})
        print("read-back:")
        bad = []
        for p in acct["accounts"][0].get("positions", []):
            sym = p.get("symbol")
            if sym not in MARKETS:
                continue
            imf = p.get("initial_margin_fraction")
            mode = p.get("margin_mode")
            print(" ", sym, "imf", imf, "margin_mode", mode,
                  "margin_set_flag", p.get("margin_set_flag"))
            if str(imf) not in ("20.00", "20.0") or int(mode or -1) != 0:
                bad.append(sym)
        if failed or bad:
            print("FAILED/BAD:", failed, bad, "-- re-check before restarting")
            return 1
        print("OK: all 7 Lighter markets at 5x cross (imf 20.00, mode 0).")
        return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
