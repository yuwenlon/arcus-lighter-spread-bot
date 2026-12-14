#!/usr/bin/env python3
"""Set Arcus leverage to 5x CROSS for the 7 bot markets on sub-account index 1 (bot #2). RUN ON ALTARE ONLY.

DO NOT RUN WHILE ANY POSITION OR OPEN ORDER EXISTS on these markets:
the venue rejects leverage/mode changes with an open position (the
client docstring says cross <-> isolated with an open position is
rejected). This script checks flatness first and refuses otherwise.
No orders are placed. Never prints the key.

Run AFTER the open CRCL pair has closed and both venues are verified
flat, BEFORE restarting the bot on the ladder config (config.json
leverage 5, margin_mode cross). Verify each market's setLeverage
response in the output: our client has no separate leverage read-back,
so the response itself is the confirmation (expect a success status).

Usage (on Altare): python3 /root/spread-bot/set_leverage_5x_cross_arcus.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arcus_client import ArcusLiveClient

ADDRESS = "0x2a323c1233c5d008c70eabcc9316c8539d1aca17"
KEY_PATH = "/root/spread-bot/arcus_sub.key"
DISPLAY = ["NVDA-USD", "SNDK-USD", "AMD-USD", "SPY-USD", "AAPL-USD",
           "CRCL-USD", "QQQ-USD"]


def main():
    c = ArcusLiveClient(key_path=KEY_PATH, address=ADDRESS, account_index=1,
                        proxy_url=None)
    # Flatness guard: positions AND open orders on all 7 markets.
    blocked = []
    for d in DISPLAY:
        pos = c.get_positions(d)
        orders = c.get_open_orders(d)
        if pos or orders:
            blocked.append((d, pos, orders))
    if blocked:
        print("REFUSED: not flat -- close everything first:")
        for d, pos, orders in blocked:
            print(" ", d, "positions:", pos, "open orders:", orders)
        return 2
    print("flat on all 7 markets, setting 5x cross ...")
    failed = []
    for d in DISPLAY:
        try:
            r = c.set_leverage(d, 5, isolated=False)
            print(d, "->", json.dumps(r, default=str)[:400])
            if r.get("status") not in (200, 201):
                failed.append(d)
        except Exception as e:  # noqa: BLE001
            print(d, "FAILED:", repr(e)[:300])
            failed.append(d)
    if failed:
        print("FAILED markets:", failed, "-- re-check before restarting")
        return 1
    print("OK: all 7 Arcus markets set to 5x cross (per setLeverage "
          "responses). Re-verify at restart time if in doubt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
