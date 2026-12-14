"""Public market-data reads for both venues (read-only, no orders, no keys).

  Arcus: GET https://api.arcus.xyz/v1/l2OrderBook/{market}?nLevels=25
    -- direct from this VM is 403, so it goes through the acct02 proxy
    (read from proxy.env, never printed or logged). On Altare direct works.
  Lighter RH: GET https://api.rh.lighter.xyz/api/v1/orderBookOrders
    ?market_id={id}&limit=100 -- public, no auth, direct.
  Market ids are resolved live from /api/v1/orderBooks; the 9 known symbols
  are cross-checked against the 2026-12-09 snapshot, and a mismatch fails
  loudly. SPY/QQQ are not in the snapshot: only perp + active + zero fees
  are required for them.

Transport uses requests (urllib truncates large responses on this VM).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import requests

from basis import Book, aggregate_levels, sample_from_books

ARCUS_API = "https://api.arcus.xyz"
LIGHTER_API = "https://api.rh.lighter.xyz/api/v1"
TIMEOUT_SEC = 10.0
RETRIES = 2

# Lighter RH perp market ids (measured 2026-12-09 via /api/v1/orderBooks).
# Snapshot only; live resolution is authoritative and a mismatch raises.
LIGHTER_MARKET_IDS = {
    "AAPL": 10, "AMD": 29, "CRCL": 24, "GOOGL": 12, "INTC": 30,
    "META": 13, "MU": 31, "NVDA": 15, "QQQ": 25, "SNDK": 4110, "SPY": 26,
}
DEFAULT_ASSETS = ["NVDA", "SNDK", "AMD", "SPY", "AAPL", "CRCL", "QQQ"]  # Doggg table
DEFAULT_NOTIONAL = 500.0


def load_proxy_url(path: Path | str | None) -> str | None:
    """Read a proxy URL from a proxy.env file. Missing/unreadable -> None
    (direct). The URL is NEVER printed, logged, or included in errors."""
    try:
        if not path:
            return None
        path = Path(path).expanduser()
        if not path.exists():
            return None
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("HTTPS_PROXY", "https_proxy") and v.strip():
                return v.strip().strip('"').strip("'")
    except Exception:
        return None
    return None


class _RequestsResponse:
    """Wrap a requests response as a urllib-style context manager (.read())."""

    def __init__(self, resp: requests.Response) -> None:
        self._resp = resp

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._resp.close()
        return False

    def read(self) -> bytes:
        return self._resp.content


class _RequestsOpener:
    """requests.Session with the minimal urllib opener interface (.open).

    trust_env=False: environment proxy variables are ignored; the proxy
    comes only from the URL given at construction.
    """

    def __init__(self, proxy_url: str | None) -> None:
        self.session = requests.Session()
        self.session.trust_env = False
        if proxy_url:
            self.session.proxies = {"http": proxy_url, "https": proxy_url}
        else:
            self.session.proxies = {"http": None, "https": None}

    def open(self, req, timeout=None):
        resp = self.session.request(
            req.get_method(), req.full_url, data=req.data,
            headers=dict(req.header_items()), timeout=timeout)
        resp.raise_for_status()
        return _RequestsResponse(resp)


class Fetcher:
    """Public REST reads for both venues.

    base URLs are injectable for the testnet rehearsal (Arcus testnet
    api.testnet.arcus.xyz, Lighter RH testnet api.rh-testnet.lighter.xyz);
    defaults are mainnet."""

    def __init__(self, arcus_proxy_url: str | None,
                 arcus_api: str | None = None,
                 lighter_api: str | None = None,
                 lighter_ws=None) -> None:
        """lighter_ws: an optional LighterWsBooks (see lighter_ws.py). When
        set, lighter_book() reads the WS snapshot; a missing snapshot raises
        (the asset is skipped that cycle) instead of falling back to REST,
        so the Standard 60-req/min budget is never spent on book polling.
        When None, REST is used (dry-run/backtest compat)."""
        self.arcus_opener = _RequestsOpener(arcus_proxy_url)
        self.direct_opener = _RequestsOpener(None)
        self.arcus_api = (arcus_api or ARCUS_API).rstrip("/")
        self.lighter_api = (lighter_api or LIGHTER_API).rstrip("/")
        self.lighter_ws = lighter_ws

    def _get_json(self, opener, url: str, label: str) -> dict:
        last_exc: Exception | None = None
        for _ in range(RETRIES):
            try:
                req = urllib.request.Request(url, headers={"Accept": "application/json"})
                with opener.open(req, timeout=TIMEOUT_SEC) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(0.5)
        raise RuntimeError(f"{label} request failed: {type(last_exc).__name__}")

    def arcus_markets(self) -> list[dict]:
        payload = self._get_json(self.arcus_opener, f"{self.arcus_api}/v1/markets",
                                 "Arcus /v1/markets")
        rows = payload.get("markets") if isinstance(payload, dict) else payload
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Arcus /v1/markets returned no market list")
        return rows

    def arcus_book(self, symbol: str) -> Book:
        payload = self._get_json(
            self.arcus_opener, f"{self.arcus_api}/v1/l2OrderBook/{symbol}?nLevels=25",
            f"Arcus /v1/l2OrderBook/{symbol}")
        if not isinstance(payload, dict):
            raise RuntimeError(f"Arcus {symbol} returned an unrecognised order book")
        return Book(venue="arcus", symbol=symbol,
                    bids=aggregate_levels(payload.get("bids"), descending=True),
                    asks=aggregate_levels(payload.get("asks"), descending=False))

    def lighter_markets(self) -> dict[str, dict]:
        """symbol -> {market_id, taker_fee, maker_fee, ...}; perp + active only."""
        payload = self._get_json(self.direct_opener, f"{self.lighter_api}/orderBooks",
                                 "Lighter /orderBooks")
        rows = payload.get("order_books") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Lighter /orderBooks returned no market list")
        out: dict[str, dict] = {}
        for raw in rows:
            if not isinstance(raw, dict):
                continue
            if str(raw.get("market_type") or "").lower() != "perp":
                continue
            if str(raw.get("status") or "").lower() != "active":
                continue
            sym = str(raw.get("symbol") or "").upper()
            if sym:
                out[sym] = {
                    "market_id": int(raw["market_id"]),
                    "taker_fee": float(raw.get("taker_fee") or 0),
                    "maker_fee": float(raw.get("maker_fee") or 0),
                    "supported_price_decimals": int(raw.get("supported_price_decimals") or 0),
                    "supported_size_decimals": int(raw.get("supported_size_decimals") or 0),
                }
        return out

    def lighter_book(self, market_id: int, symbol: str) -> Book:
        if self.lighter_ws is not None:
            book = self.lighter_ws.get_book(symbol)
            if book is None:
                raise RuntimeError(
                    f"Lighter WS {symbol}: no snapshot (disconnected or "
                    f"resubscribing) -- no REST fallback while WS is on")
            return book
        payload = self._get_json(
            self.direct_opener,
            f"{self.lighter_api}/orderBookOrders?market_id={market_id}&limit=100",
            f"Lighter book {symbol}")
        if not isinstance(payload, dict) or payload.get("code") != 200:
            raise RuntimeError(f"Lighter {symbol} returned an unrecognised order book")
        return Book(venue="lighter_rh", symbol=symbol,
                    bids=aggregate_levels(payload.get("bids"), descending=True),
                    asks=aggregate_levels(payload.get("asks"), descending=False))


def resolve_arcus_symbols(fetcher: Fetcher, assets: list[str]) -> dict[str, dict]:
    """base asset -> Arcus market (marketDisplayName + off-hours flag).
    Only PERPETUAL + ONLINE markets."""
    out: dict[str, dict] = {}
    for raw in fetcher.arcus_markets():
        if not isinstance(raw, dict):
            continue
        if str(raw.get("type") or "PERPETUAL").upper() != "PERPETUAL":
            continue
        if str(raw.get("status") or "").upper() != "ONLINE":
            continue
        base = str(raw.get("baseAsset") or "").upper()
        name = str(raw.get("marketDisplayName") or "")
        if base in assets and name:
            out[base] = {
                "symbol": name,
                "off_hours": bool(raw.get("isOutsideRth")),
                "market_id": raw.get("marketId"),
                "tick_size": raw.get("tickSize"),
                "step_size": raw.get("stepSize"),
                "min_order_notional": raw.get("minOrderNotional"),
                "min_order_size": raw.get("minOrderSize"),
            }
    missing = [a for a in assets if a not in out]
    if missing:
        raise RuntimeError(f"Arcus markets not found: {','.join(missing)}")
    return out


def resolve_lighter_ids(fetcher: Fetcher, assets: list[str]) -> dict[str, dict]:
    """asset -> Lighter RH perp market info. A snapshot mismatch raises
    (the market may have changed). SPY/QQQ are not in the snapshot: only
    perp + active + zero fees are required for them."""
    markets = fetcher.lighter_markets()
    out: dict[str, dict] = {}
    for a in assets:
        row = markets.get(a)
        if row is None:
            raise RuntimeError(f"Lighter has no perp {a}")
        if LIGHTER_MARKET_IDS.get(a) is not None and row["market_id"] != LIGHTER_MARKET_IDS[a]:
            raise RuntimeError(
                f"Lighter RH {a} market_id changed: snapshot "
                f"{LIGHTER_MARKET_IDS[a]}, live {row['market_id']}")
        if row["taker_fee"] != 0 or row["maker_fee"] != 0:
            raise RuntimeError(
                f"Lighter RH {a} fees are no longer 0: taker={row['taker_fee']} "
                f"maker={row['maker_fee']}")
        out[a] = row
    return out


def sample_once(fetcher: Fetcher, arcus_map: dict[str, dict],
                lighter_map: dict[str, dict], assets: list[str],
                notional: float) -> dict[str, dict]:
    """One round: {asset: {"sample", "lighter_book", "arcus_book"}}.
    An asset whose book fetch fails, or whose depth cannot fill the reference
    notional, is skipped (error on stderr, no raise)."""
    now = time.time()
    out: dict[str, dict] = {}
    for asset in assets:
        try:
            l_book = fetcher.lighter_book(lighter_map[asset]["market_id"], asset)
            a_book = fetcher.arcus_book(arcus_map[asset]["symbol"])
        except Exception as exc:  # noqa: BLE001 -- one asset must not kill the rest
            print(f"[{asset}] book fetch failed: {exc}", file=sys.stderr)
            continue
        s = sample_from_books(asset, l_book, a_book, notional, ts=now)
        if s is None:
            print(f"[{asset}] depth too thin for ${notional:,.0f}, sample dropped",
                  file=sys.stderr)
            continue
        out[asset] = {"sample": s, "lighter_book": l_book, "arcus_book": a_book}
    return out
