"""Live Arcus client (Ed25519 signed REST).

Signing scheme copied from ../engine/venues/arcus.py (verified against the
official docs openapi-2026.11.23 and live public calls, 2026-11-26; no order
was placed there). Do not 'simplify' the payload layout: the signature covers
the exact compact, key-sorted typed payload.

Auth: Ed25519 keypair; the PUBLIC KEY (64 hex chars, no 0x) IS the apiKey.
Key file = 32-byte seed hex, mode 600.

Two signing schemes:
- Scheme 1 (place/cancel): sign the compact, key-sorted typed payload
  itself. Place op=1: {"ad","ai",["c"],"ct","g","m","op":1,"p","q","r","s",
  "t","v":1}; ad = lowercase master address; ct = X-Timestamp (ns);
  g = goodTilTime in ns (body goodTilTime is us); m = marketId;
  p = price in integer ticks; q = size in integer quantums;
  r = reduce-only 0/1; s = 0 buy / 1 sell; t = 0 GTT / 1 FOK / 2 IOC / 3 ALO.
  Cancel op=2: {"ad","ai","ct",["id"],"m","op":2,"v":1}.
- Scheme 2 (setLeverage, cancelAllOrders, ...): sign
  (timestamp_str + action + canonical_json(body)), no delimiters.

Orders are ASYNC: usually 202 Accepted (ACK only). Confirm fills by polling
GET /v1/openOrders + GET /v1/positions, never from the place response.

MAINNET ACCESS GATE (verified live 2026-11-26): Arcus mainnet perps returns
403 {"error":"address not on access whitelist"} for accounts that are not
whitelisted. The preflight MUST get a 200 from GET /v1/positions for the
trading wallet before any mainnet order; 'activated' in the app is not the
same as whitelisted.

RETRY RULE: a signed request is NEVER retried with the same X-Timestamp
(the server rejects the replay with 401, and worse, the first attempt may
already have placed the order). Only 429s (rebuilt with a FRESH timestamp)
and pre-send connection failures are retried. A post-send ambiguity
(timeout, truncated body) raises AmbiguousOrder WITHOUT retry: reconcile
from openOrders/positions by clientId instead.

This module is imported ONLY by the live path. Dry-run never touches it.
Live order placement here is NOT end-to-end tested: testnet rehearsal
(~$1,000 test USDG via the testnet app) is required before mainnet.
"""
from __future__ import annotations

import json
import time
from decimal import Decimal

import requests

from arcus_rate_limit import SharedArcusState

DEFAULT_BASE_URL = "https://api.arcus.xyz"
TESTNET_BASE_URL = "https://api.testnet.arcus.xyz"

SIDE_INT = {"BUY": 0, "SELL": 1}
TIF_INT = {"GTT": 0, "FOK": 1, "IOC": 2, "ALO": 3}
GOOD_TIL_DAYS = 40


class ArcusClientError(RuntimeError):
    pass


class AmbiguousOrder(RuntimeError):
    """The request may or may not have been applied. NEVER re-send it;
    reconcile from openOrders / positions instead."""


class ArcusLiveClient:
    """Synchronous Arcus REST client (requests)."""

    def __init__(self, *, key_path: str | None = None, key_env: str | None = None,
                 address: str = "", account_index: int = 0,
                 base_url: str = DEFAULT_BASE_URL,
                 proxy_url: str | None = None,
                 rate_state: SharedArcusState | None = None) -> None:
        self._key_path = key_path
        self._key_env = key_env
        self.address = (address or "").strip()
        self.account_index = int(account_index)
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._proxies = ({"http": proxy_url, "https": proxy_url}
                         if proxy_url else None)
        self._priv = None
        self._api_key = None
        self._markets_cache = None
        self._markets_cache_ts = 0.0
        # Shared cross-process 429 backoff (books + account reads, one
        # egress IP). Order writes are weight-0 and never blocked by it.
        self._rate_state = rate_state or SharedArcusState()

    # -- key ------------------------------------------------------------
    def _load_key(self):
        if self._priv is not None:
            return self._priv, self._api_key
        from keys import load_hex_key
        seed_hex = load_hex_key(path=self._key_path, env_var=self._key_env,
                                label="arcus")
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PrivateKey)
        except ImportError as exc:
            raise ArcusClientError(
                "cryptography is not installed -- run setup_venv.sh first: "
                f"{exc}")
        seed = bytes.fromhex(seed_hex)
        if len(seed) != 32:
            raise ArcusClientError("arcus key file must be a 32-byte seed hex")
        self._priv = Ed25519PrivateKey.from_private_bytes(seed)
        self._api_key = self._priv.public_key().public_bytes_raw().hex()
        return self._priv, self._api_key

    def _require_address(self) -> str:
        if not self.address:
            raise ArcusClientError(
                "arcus master wallet address is not configured")
        return self.address

    # -- HTTP -----------------------------------------------------------
    def _state_call(self, method: str, *args):
        try:
            return getattr(self._rate_state, method)(*args)
        except Exception:  # noqa: BLE001 -- degrade, never crash trading
            return None

    @staticmethod
    def _retry_after_sec(resp) -> float | None:
        try:
            ms = float(resp.json().get("retryAfterMs") or 0)
            if ms > 0:
                return ms / 1000.0
        except Exception:  # noqa: BLE001
            pass
        hdr = resp.headers.get("Retry-After")
        try:
            return float(hdr) if hdr else None
        except (TypeError, ValueError):
            return None

    def _get_json(self, path: str, attempts: int = 3) -> dict:
        # Shared 429 backoff: while another process (or this one) is
        # rate-limited, account reads wait it out instead of spending
        # more of the empty IP bucket. Fail fast; callers fail closed.
        remaining = self._state_call("backoff_remaining") or 0.0
        if remaining > 0:
            raise ArcusClientError(
                f"arcus GET {path} -> HTTP 429 shared backoff "
                f"{remaining:.0f}s (not sent)")
        url = self.base_url + path
        last_err = None
        for i in range(attempts):
            try:
                resp = requests.get(url, headers={"Accept": "application/json",
                                                  "Accept-Encoding": "identity"},
                                    timeout=15, proxies=self._proxies)
                if resp.status_code == 429:
                    backoff = self._state_call(
                        "record_429", self._retry_after_sec(resp))
                    raise ArcusClientError(
                        f"arcus GET {path} -> HTTP 429 rate limited"
                        + (f", shared backoff {backoff:.0f}s"
                           if backoff else ""))
                if resp.status_code >= 400:
                    raise ArcusClientError(
                        f"arcus GET {path} -> HTTP {resp.status_code}: "
                        f"{resp.text[:300]}")
                payload = resp.json()
                self._state_call("record_success")
                return payload
            except requests.exceptions.RequestException as e:
                last_err = e
                if i < attempts - 1:
                    time.sleep(2 * (i + 1))
        raise ArcusClientError(f"arcus GET {path} failed: {last_err}")

    def _post_signed(self, path: str, body: dict, headers: dict,
                     attempts: int = 3):
        """POST with the X-API-Key/X-Timestamp/X-Signature triple already
        built. Only 429s (rebuilt by the caller with a fresh timestamp) and
        pre-send connection failures are retried; anything post-send raises
        AmbiguousOrder without retry."""
        url = self.base_url + path
        data = json.dumps(body, separators=(",", ":"))
        last_err = None
        for i in range(attempts):
            try:
                resp = requests.post(
                    url, data=data,
                    headers={"Content-Type": "application/json",
                             "Accept": "application/json",
                             "Accept-Encoding": "identity", **headers},
                    timeout=15, proxies=self._proxies)
                if resp.status_code == 429 and i < attempts - 1:
                    wait_s = 1.0
                    try:
                        wait_s = max(float(resp.json().get("retryAfterMs", 0))
                                     / 1000.0, 1.0)
                    except Exception:
                        hdr = resp.headers.get("Retry-After")
                        if hdr:
                            wait_s = max(float(hdr), 1.0)
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 400:
                    raise ArcusClientError(
                        f"arcus POST {path} -> HTTP {resp.status_code}: "
                        f"{resp.text[:300]}")
                raw = resp.text
                return resp.status_code, (json.loads(raw) if raw.strip() else {})
            except requests.exceptions.ConnectionError as e:
                last_err = e
                if i < attempts - 1:
                    time.sleep(2 * (i + 1))
                    continue
                raise ArcusClientError(
                    f"arcus POST {path} -> connection failed: {e}")
            except requests.exceptions.RequestException as e:
                raise AmbiguousOrder(
                    f"arcus POST {path} -> ambiguous outcome, NOT retried "
                    f"(reconcile via openOrders/positions): {e}")
        raise ArcusClientError(f"arcus POST {path} failed: {last_err}")

    # -- signing --------------------------------------------------------
    @staticmethod
    def _canonical(obj) -> str:
        return json.dumps(obj, separators=(",", ":"), sort_keys=True)

    def _headers_scheme1(self, payload_str: str, ts: int):
        """Sign a Scheme-1 payload. `ts` MUST be the same timestamp the
        caller put into the payload's ct field (the server rejects a
        mismatch)."""
        priv, api_key = self._load_key()
        sig = priv.sign(payload_str.encode()).hex()
        return {"X-API-Key": api_key, "X-Timestamp": str(ts),
                "X-Signature": sig}

    def _headers_scheme2(self, action: str, body: dict):
        priv, api_key = self._load_key()
        ts = str(time.time_ns())
        msg = (ts + action + self._canonical(body)).encode()
        sig = priv.sign(msg).hex()
        return {"X-API-Key": api_key, "X-Timestamp": ts, "X-Signature": sig}

    # -- public reads ---------------------------------------------------
    def markets(self) -> dict:
        if (self._markets_cache is None
                or time.time() - self._markets_cache_ts > 300):
            d = self._get_json("/v1/markets")
            rows = {m.get("marketDisplayName") or m.get("market"): m
                    for m in d.get("markets", [])}
            self._markets_cache = rows
            self._markets_cache_ts = time.time()
        return self._markets_cache

    def market_row(self, symbol: str) -> dict:
        row = self.markets().get(symbol)
        if not row:
            raise ArcusClientError(f"arcus market not found: {symbol}")
        return row

    def market_id(self, symbol: str) -> int:
        return int(self.market_row(symbol)["marketId"])

    @staticmethod
    def _to_int(value, unit: str) -> int:
        n = Decimal(str(value)) / Decimal(str(unit))
        if n != n.to_integral_value():
            raise ValueError(f"{value} is not a multiple of {unit}")
        return int(n)

    def mark_price(self, symbol: str) -> Decimal:
        row = self.market_row(symbol)
        for key in ("markPrice", "mark", "indexPrice", "lastPrice"):
            if row.get(key) is not None:
                return Decimal(str(row[key]))
        raise ArcusClientError(f"arcus mark price field unknown; keys: "
                               f"{sorted(row.keys())}")

    # -- account reads --------------------------------------------------
    def get_positions(self, symbol: str | None = None) -> list[dict]:
        """Empty list when flat. Raises ArcusClientError on 403 (not
        whitelisted) -- the preflight turns that into a clear blocker.
        No symbol = whole sub-account in ONE list read (rate-limit fix:
        per-market reads multiplied list weight by the asset count)."""
        addr = self._require_address()
        path = (f"/v1/positions?address={addr}"
                f"&accountIndex={self.account_index}")
        if symbol:
            path += f"&market={symbol}"
        d = self._get_json(path)
        container = d.get("positions", {})
        rows = list(container.values()) if isinstance(container, dict) \
            else (container if isinstance(container, list) else [])
        out = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            size = Decimal(str(r.get("size", "0")))
            side = r.get("side") or ("LONG" if size >= 0 else "SHORT")
            out.append({
                "side": side, "qty": abs(size),
                "entry_price": (Decimal(str(r["averageEntryPrice"]))
                                if r.get("averageEntryPrice") is not None else None),
                "mark_price": (Decimal(str(r["markPx"]))
                               if r.get("markPx") is not None else None),
                "market": r.get("marketDisplayName"),
            })
        return out

    def get_open_orders(self, symbol: str | None = None) -> list[dict]:
        """No symbol = whole sub-account in ONE list read."""
        addr = self._require_address()
        path = (f"/v1/openOrders?address={addr}"
                f"&accountIndex={self.account_index}")
        if symbol:
            path += f"&market={symbol}"
        d = self._get_json(path)
        rows = d.get("orders", [])
        if isinstance(rows, dict):
            rows = list(rows.values())
        out = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            qty = r.get("quantity", r.get("size", r.get("qty")))
            side = r.get("side", r.get("orderSide"))
            if isinstance(side, int):
                side = "BUY" if side == 0 else "SELL"
            out.append({
                "order_id": r.get("orderId", r.get("id")),
                "client_id": r.get("clientId"),
                "market": r.get("marketDisplayName") or r.get("market"),
                "side": side,
                "qty": Decimal(str(qty)) if qty is not None else None,
                "price": (Decimal(str(r["price"]))
                          if r.get("price") is not None else None),
                "status": r.get("status"),
            })
        return out

    def get_fills(self) -> list[dict]:
        """Executed fills for THIS sub-account, newest first (read-only).
        Used to adjudicate a maker order that left openOrders with no
        position change: a matching orderId here means it FILLED even
        if the position read lagged. accountIndex is required, same as
        positions/openOrders. createdAt is microseconds since epoch."""
        addr = self._require_address()
        d = self._get_json(
            f"/v1/fills?address={addr}&accountIndex={self.account_index}")
        rows = d.get("fills", [])
        if isinstance(rows, dict):
            rows = list(rows.values())
        out = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            out.append({
                "order_id": r.get("orderId"),
                "client_id": r.get("clientId"),
                "market": r.get("marketDisplayName") or r.get("market"),
                "side": r.get("side"),
                "size": (Decimal(str(r["size"]))
                         if r.get("size") is not None else None),
                "price": (Decimal(str(r["price"]))
                          if r.get("price") is not None else None),
                "fee": (Decimal(str(r["fee"]))
                        if r.get("fee") is not None else None),
                "closed_pnl": (Decimal(str(r["closedPnl"]))
                               if r.get("closedPnl") is not None else None),
                "role": r.get("role"),
                "remaining_size": (Decimal(str(r["remainingSize"]))
                                   if r.get("remainingSize") is not None
                                   else None),
                "created_at": r.get("createdAt"),
            })
        return out

    def get_balance(self) -> Decimal:
        """Free collateral (USDG) of THIS sub-account. 404 = no activity
        yet (fund it first). accountIndex is REQUIRED: without it the
        venue returns sub-account 0 regardless of the client index
        (verified 2026-12-14: index-1 client read index-0 balance)."""
        addr = self._require_address()
        d = self._get_json(
            f"/v1/account?address={addr}&accountIndex={self.account_index}")
        for key in ("freeCollateral", "free_collateral"):
            if d.get(key) is not None:
                return Decimal(str(d[key]))
        if d.get("equity") is not None:
            return Decimal(str(d["equity"]))
        raise ArcusClientError(f"arcus account balance field unknown; keys: "
                               f"{sorted(d.keys())}")

    # -- trading --------------------------------------------------------
    def _place(self, symbol: str, side: str, qty, price, tif: str,
               reduce_only: bool, order_type: str = "LIMIT") -> dict:
        """Shared place path. Signs the Scheme-1 typed payload and POSTs
        /v1/placeOrder. The payload's ct and the X-Timestamp header come
        from the SAME timestamp (the server rejects mismatches). Returns
        {"status": ..., "order_id": ..., "avg_price": ... (or None),
        "filled_qty": ...}; avg_price is None when the venue did not report
        a fill price -- NEVER fall back to the submit price (that once
        recorded a wrong close price and a false PnL)."""
        addr = self._require_address()
        mid = self.market_id(symbol)
        row = self.market_row(symbol)
        tick = Decimal(str(row.get("tickSize") or "0.01"))
        step = Decimal(str(row.get("stepSize") or "0.0001"))
        price = Decimal(str(price))
        qty = Decimal(str(qty))
        p_int = self._to_int(price, tick)
        q_int = self._to_int(qty, step)
        ts = time.time_ns()
        good_til_us = int((time.time() + GOOD_TIL_DAYS * 86400) * 1_000_000)
        cid = f"arb-{symbol}-{ts}"
        payload = (
            f'{{"ad":"{addr.lower()}","ai":{self.account_index},'
            f'"c":"{cid}","ct":{ts},"g":{good_til_us * 1000},"m":{mid},'
            f'"op":1,"p":{p_int},"q":{q_int},"r":{1 if reduce_only else 0},'
            f'"s":{SIDE_INT[side]},"t":{TIF_INT[tif]},"v":1}}')
        priv, api_key = self._load_key()
        sig = priv.sign(payload.encode()).hex()
        headers = {"X-API-Key": api_key, "X-Timestamp": str(ts),
                   "X-Signature": sig}
        body = {"address": addr, "accountIndex": self.account_index,
                "marketId": mid, "orderSide": side,
                "orderType": order_type, "quantity": str(qty),
                "price": str(price), "timeInForce": tif,
                "goodTilTime": str(good_til_us), "timestamp": ts,
                "clientId": cid}
        if reduce_only:
            body["reduceOnly"] = True
        status, resp = self._post_signed(
            f"/v1/placeOrder?address={addr}", body, headers)
        st = (resp.get("status") or "").upper()
        out = {"status": st, "order_id": resp.get("orderId"),
               "client_id": cid, "raw": resp}
        if st == "FILLED":
            filled = resp.get("filledSize", resp.get("filledQty"))
            out["filled_qty"] = (Decimal(str(filled))
                                 if filled is not None else qty)
            out["avg_price"] = (Decimal(str(resp["avgFillPrice"]))
                                if resp.get("avgFillPrice") else None)
        elif st == "REJECTED":
            out["error"] = (resp.get("rejectionReason") or resp.get("error")
                            or "rejected")
        return out

    def place_maker(self, symbol: str, side: str, qty, price) -> dict:
        """Post-only limit (ALO). Rejected POST_ONLY_WOULD_CROSS if it would
        take liquidity."""
        return self._place(symbol, side, qty, price, "ALO", False)

    def place_maker_close(self, symbol: str, side: str, qty, price) -> dict:
        """Post-only REDUCE-ONLY limit (ALO). Can never open/flip."""
        return self._place(symbol, side, qty, price, "ALO", True)

    def place_market(self, symbol: str, side: str, qty,
                     reduce_only: bool = True) -> dict:
        """Emergency close only. MARKET + IOC; price is a protective bound
        within 10% of mark (we use 5%)."""
        mark = self.mark_price(symbol)
        row = self.market_row(symbol)
        tick = Decimal(str(row.get("tickSize") or "0.01"))
        if side == "BUY":
            bound = (mark * Decimal("1.05") // tick) * tick
        else:
            bound = (mark * Decimal("0.95") // tick) * tick
        return self._place(symbol, side, qty, bound, "IOC", reduce_only,
                           order_type="MARKET")

    def cancel_order(self, symbol: str, order_id: str) -> bool:
        addr = self._require_address()
        mid = self.market_id(symbol)
        ts = time.time_ns()
        payload = (
            f'{{"ad":"{addr.lower()}","ai":{self.account_index},'
            f'"ct":{ts},"id":"{order_id}","m":{mid},"op":2,"v":1}}')
        priv, api_key = self._load_key()
        sig = priv.sign(payload.encode()).hex()
        headers = {"X-API-Key": api_key, "X-Timestamp": str(ts),
                   "X-Signature": sig}
        body = {"address": addr, "accountIndex": self.account_index,
                "marketId": mid, "kind": "orderId", "orderId": order_id,
                "timestamp": ts}
        try:
            status, resp = self._post_signed(
                f"/v1/cancelOrder?address={addr}", body, headers)
        except ArcusClientError as e:
            if "ORDER_NOT_FOUND" in str(e):
                # NOT a confirmed cancel. A young order may not be
                # indexed yet while it is in fact resting and later
                # fills (2026-12-15 NVDA-1/AMD-3 naked legs: treating
                # this as 'already gone' is the bug). Return False;
                # the executor keeps the order NEW and poll/fills
                # adjudicate. Never mark CANCELLED from this.
                return False
            raise
        return status in (200, 202)

    def set_leverage(self, symbol: str, leverage: int, isolated: bool = True) -> dict:
        """Set (account, market) leverage + isolated mode BEFORE any position
        is open. Cross -> isolated with an open position is rejected."""
        addr = self._require_address()
        body = {"address": addr, "accountIndex": self.account_index,
                "marketId": self.market_id(symbol), "leverage": int(leverage),
                "isolated": bool(isolated)}
        headers = self._headers_scheme2("setLeverage", body)
        status, resp = self._post_signed(
            f"/v1/setLeverage?address={addr}", body, headers)
        return {"status": status, "raw": resp}

    def preflight_whitelist(self) -> tuple[bool, str]:
        """GET /v1/account must NOT return the 403 whitelist error for the
        trading wallet. A 404 ('no activity yet') means the gate passed and
        the account is simply unfunded; 200 means funded and readable."""
        addr = self._require_address()
        try:
            self._get_json(
                f"/v1/account?address={addr}"
                f"&accountIndex={self.account_index}")
            return True, "ok"
        except ArcusClientError as e:
            msg = str(e)
            if "403" in msg and "whitelist" in msg.lower():
                return False, ("Arcus mainnet access gate: address is not on "
                               "the perps whitelist (HTTP 403)")
            if "404" in msg:
                return True, "ok (account has no activity yet -- whitelisted, unfunded)"
            return False, f"Arcus account read failed: {msg}"
