#!/usr/bin/env python3
"""Set Arcus leverage to 2x isolated for the 7 bot markets. No orders. Never prints key/proxy."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arcus_client import ArcusLiveClient
from books import load_proxy_url

ADDRESS = "0x2a323c1233c5d008c70eabcc9316c8539d1aca17"
KEY_PATH = str(Path.home() / "workspace/funding-arb/keys/arcus_ed25519.key")
PROXY_ENV = Path.home() / "workspace/tools/binance-wallet/profiles/acct02/proxy.env"
DISPLAY = ["NVDA-USD", "SNDK-USD", "AMD-USD", "SPY-USD", "AAPL-USD", "CRCL-USD", "QQQ-USD"]


def main():
    proxy = load_proxy_url(PROXY_ENV)
    c = ArcusLiveClient(key_path=KEY_PATH, address=ADDRESS, account_index=0,
                        proxy_url=proxy)
    for d in DISPLAY:
        try:
            r = c.set_leverage(d, 2, isolated=True)
            print(d, "->", json.dumps(r, default=str)[:400])
        except Exception as e:
            print(d, "FAILED:", repr(e)[:300])


if __name__ == "__main__":
    main()
