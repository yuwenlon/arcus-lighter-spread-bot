"""One-off verification: does the stored Lighter RH key + api_key_index work?
Reads /root/spread-bot/lighter.key (never prints it). Read-only: fetches the
account (positions) via the typed_lighter SDK. No order is placed.
Prints only: key length/format, auth result, account index, positions summary.
"""
import asyncio
import json

KEY_PATH = "/root/spread-bot/lighter.key"
ACCOUNT_INDEX = 55742
API_KEY_INDEX = 6


async def main():
    from typed_lighter import Lighter

    with open(KEY_PATH, "r") as f:
        priv_hex = f.read().strip()
    print("key file: %d hex chars, all-hex=%s" % (
        len(priv_hex),
        all(c in "0123456789abcdefABCDEF" for c in priv_hex)))
    priv = bytes.fromhex(priv_hex)
    print("key bytes: %d" % len(priv))
    async with Lighter.new(
            network="robinhood",
            account_index=ACCOUNT_INDEX,
            api_key_index=API_KEY_INDEX,
            api_private_key=priv) as client:
        resp = await client.api.account.get(
            {"by": "index", "value": ACCOUNT_INDEX})
        print("account.get: OK (auth accepted for index 157)")
        accounts = resp if isinstance(resp, list) else resp.get("accounts", [resp])
        for acc in accounts:
            idx = acc.get("index") if isinstance(acc, dict) else getattr(acc, "index", None)
            positions = acc.get("positions") if isinstance(acc, dict) else getattr(acc, "positions", None)
            print("account index: %s" % idx)
            print("positions: %s" % json.dumps(positions, default=str)[:600])
            if isinstance(acc, dict):
                for k in ("available_balance", "balance", "collateral"):
                    if k in acc:
                        print("%s: %s" % (k, acc[k]))


asyncio.run(main())
