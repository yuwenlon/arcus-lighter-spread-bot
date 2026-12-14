"""Read-only Arcus mainnet check (VM, via acct02 proxy). No orders, no config.
Prints: preflight, free collateral, positions + open orders per symbol,
NVDA market row (tick/step/min notional/min size). Never prints key/proxy."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arcus_client import ArcusLiveClient
from books import load_proxy_url

ADDRESS = "0x2a323c1233c5d008c70eabcc9316c8539d1aca17"
KEY_PATH = str(Path.home() / "workspace/funding-arb/keys/arcus_ed25519.key")
PROXY_ENV = Path.home() / "workspace/tools/binance-wallet/profiles/acct02/proxy.env"
SYMBOLS = ["NVDA", "SNDK", "AMD", "SPY", "AAPL", "CRCL", "QQQ"]


def main():
    proxy = load_proxy_url(PROXY_ENV)
    print("proxy loaded: %s" % bool(proxy))
    c = ArcusLiveClient(key_path=KEY_PATH, address=ADDRESS, account_index=0,
                        proxy_url=proxy)
    ok, msg = c.preflight_whitelist()
    print("preflight_whitelist: ok=%s msg=%s" % (ok, msg))
    try:
        bal = c.get_balance()
        print("free collateral (get_balance): %s" % bal)
    except Exception as e:
        print("get_balance FAILED: %r" % e)
    try:
        rows = c.markets()
        print("markets: %d symbols" % len(rows))
        nv = rows.get("NVDA") or rows.get("NVDA-PERP") or {}
        # markets() keys by marketDisplayName; find NVDA row
        for k, v in rows.items():
            if "NVDA" in str(k):
                nv = v
                print("NVDA market key: %s" % k)
        print("NVDA market row: %s" % json.dumps(nv, default=str)[:1200])
    except Exception as e:
        print("markets FAILED: %r" % e)
    for s in SYMBOLS:
        try:
            pos = c.get_positions(s)
            print("positions %s: %s" % (s, json.dumps(pos, default=str)[:600]))
        except Exception as e:
            print("positions %s FAILED: %r" % (s, e))
        try:
            orders = c.get_open_orders(s)
            print("open_orders %s: %s" % (s, json.dumps(orders, default=str)[:600]))
        except Exception as e:
            print("open_orders %s FAILED: %r" % (s, e))


main()
