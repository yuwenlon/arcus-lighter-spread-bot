"""Read-only Arcus positions/orders retry with display names (NVDA-USD ...).
No orders, no config. Never prints key/proxy."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arcus_client import ArcusLiveClient
from books import load_proxy_url

ADDRESS = "0x2a323c1233c5d008c70eabcc9316c8539d1aca17"
KEY_PATH = str(Path.home() / "workspace/funding-arb/keys/arcus_ed25519.key")
PROXY_ENV = Path.home() / "workspace/tools/binance-wallet/profiles/acct02/proxy.env"
ASSETS = ["NVDA", "SNDK", "AMD", "SPY", "AAPL", "CRCL", "QQQ"]


def main():
    proxy = load_proxy_url(PROXY_ENV)
    c = ArcusLiveClient(key_path=KEY_PATH, address=ADDRESS, account_index=0,
                        proxy_url=proxy)
    rows = c.markets()
    disp = {}
    for k, v in rows.items():
        base = v.get("baseAsset")
        if base in ASSETS:
            disp[base] = k
    print("display names: %s" % json.dumps(disp))
    for a in ASSETS:
        d = disp.get(a)
        if not d:
            print("%s: NO MARKET ROW" % a)
            continue
        v = rows[d]
        print("%s market: marketId=%s tickSize=%s stepSize=%s minOrderNotional=%s "
              "minOrderSize=%s markPrice=%s" % (
                  a, v.get("marketId"), v.get("tickSize"), v.get("stepSize"),
                  v.get("minOrderNotional"), v.get("minOrderSize"),
                  v.get("markPrice")))
        try:
            pos = c.get_positions(d)
            print("  positions %s: %s" % (a, json.dumps(pos, default=str)[:500]))
        except Exception as e:
            print("  positions %s FAILED: %r" % (a, e))
        try:
            orders = c.get_open_orders(d)
            print("  open_orders %s: %s" % (a, json.dumps(orders, default=str)[:500]))
        except Exception as e:
            print("  open_orders %s FAILED: %r" % (a, e))
    # also try positions without market filter (all markets at once)
    try:
        import requests
        url = (f"https://api.arcus.xyz/v1/positions?address={ADDRESS}"
               f"&accountIndex=0")
        r = requests.get(url, timeout=15, proxies={"http": proxy, "https": proxy})
        print("positions (no market filter): HTTP %s %s" % (
            r.status_code, r.text[:800]))
    except Exception as e:
        print("positions (no filter) FAILED: %r" % e)


main()
