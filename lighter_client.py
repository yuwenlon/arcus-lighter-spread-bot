"""Live Lighter RH client via the official typed_lighter SDK (0.3.2).

CORRECTION: Lighter does NOT use Ed25519. Orders are secp256k1
(Ethereum-style) signed transactions built by the SDK's signer; the API
private key is a 40-byte (80 hex chars) key in the old Schnorr format
(verified in ../lighter-test/sig_check.py, where the recovered public key
matched the throwaway key). The 32-byte scalar form is also accepted by
the SDK. Do not confuse this with the Arcus Ed25519 key.

KEY FORM (verified 2026-12-11 against typed_lighter 0.3.2 source): the key
MUST be passed as a hex STRING. The SDK builds a PythonSigner from it via
from_hex (40 bytes -> scalar). Passing raw bytes stores the bytes object
as the "signer", and every call that needs a signature (token auth for
account.limits, tx signing for create_order) fails with
"'bytes' object has no attribute 'sign'". account.get happens to work
with bytes only because it is a public endpoint (no signature checked) --
it does NOT prove the key belongs to the slot. The stored
/root/spread-bot/lighter.key was checked this way on 2026-12-11: its
derived pubkey matches NO registered key on RH account 55742, and
token-authed calls fail with 20013 invalid signature. Do not trust a key
until its derived pubkey matches the slot's registered public key
(public GET /api/v1/apikeys?account_index=...).

This module is imported ONLY by the live path. Dry-run never touches it.
Live order placement here is NOT end-to-end tested yet: it needs the key
installed, the api_key_index confirmed, and a testnet/small-size rehearsal
before any real order. The bot's preflight refuses live mode until then.

SDK surfaces used (read from the installed typed_lighter 0.3.2 source):
  - Lighter.new(network='robinhood', account_index, api_key_index,
    api_private_key) -- api_url https://api.rh.lighter.xyz, chain 466324.
  - client.tx.create_order(order_dict) -- LimitOrder / MarketOrder TypedDicts.
    LimitOrder: order_type='limit', market_index, client_order_index,
    base_amount (scaled by supported_size_decimals), is_ask,
    price (scaled by supported_price_decimals), time_in_force
    'good-till-time' | 'post-only', order_expiry (ms), reduce_only.
    MarketOrder: order_type='market', price = worst acceptable price.
  - client.tx.cancel_order(market_index, order_index=client_order_index).
  - client.api.account.get(by={'by': 'index', 'value': idx}) -> accounts
    with positions: list[AccountPosition] (market_id, symbol, sign, position,
    avg_entry_price, unrealized_pnl).
  - client.api.account.orders.active(...) for open orders.

The SDK is async; this module runs one client on a background thread with
its own event loop and exposes synchronous methods to the bot.
"""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass


@dataclass
class LighterConfig:
    account_index: int
    api_key_index: int
    api_private_key: str  # hex string (40-byte Schnorr key as 80 hex chars,
    # or 32-byte scalar as 64 hex chars). NEVER raw bytes: the SDK builds
    # the signer via from_hex and bytes break every signed call.
    market_decimals: dict         # symbol -> {market_id, price_decimals, size_decimals}
    network: str = "robinhood"    # "robinhood" mainnet, "robinhood-testnet" rehearsal


class LighterClientError(RuntimeError):
    pass


class AmbiguousOrder(RuntimeError):
    """The order may or may not have been placed. NEVER re-send it;
    reconcile from positions / open orders instead."""


class LighterLiveClient:
    """Synchronous wrapper around one typed_lighter RH client."""

    def __init__(self, cfg: LighterConfig) -> None:
        self.cfg = cfg
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client = None
        self._started = False
        self._client_order_seq = int(time.time() * 1000) % (2 ** 47)

    # -- lifecycle ------------------------------------------------------
    def get_available_balance(self) -> float | None:
        """Available (free) balance in USDG from account.get, or None
        when unreadable. Best-effort read, never raises: the margin
        pre-check treats None as 'cannot verify, do not open'. Same
        account API verify_slot6.py uses."""
        try:
            resp = self._call(self._client.api.account.get(
                {"by": "index", "value": self.cfg.account_index}))
            for account in _as_list(resp):
                bal = _get_field(account, "available_balance")
                if bal is not None:
                    return float(bal)
        except Exception:  # noqa: BLE001 - best-effort read
            return None
        return None

    def get_order_fill_avg(self, client_order_index: int) -> float | None:
        """Average fill price of one order (filled_quote / filled_base), or
        None when unknown. Best effort only -- used for P&L accounting, so
        it never raises. Note the venue position average cannot price a
        closing fill (the position is gone once flat), so closes read the
        order's own filled amounts instead.

        BUG (found in the 2026-12-12 smoke test): this used to call
        self.api... -- the client has no `api` attribute (it is
        self._client.api) and the SDK call is async, so it always raised
        AttributeError, was swallowed here, and returned None. Every
        Lighter close then priced None and pair settlement returned
        net_usd=None. Fixed to go through _call(self._client.api...)."""
        try:
            resp = self._call(self._client.api.account.orders.by_client_index(
                [int(client_order_index)],
                account_index=self.cfg.account_index))
            for row in (resp or {}).get("orders") or []:
                base = float(row.get("filled_base_amount") or 0)
                quote = float(row.get("filled_quote_amount") or 0)
                if base > 0 and quote > 0:
                    return quote / base
        except Exception:  # noqa: BLE001 - best-effort P&L read
            return None
        return None

    def start(self) -> None:
        """Build the SDK client on a background thread. No order is placed."""
        if self._started:
            return
        try:
            from typed_lighter import Lighter
        except ImportError as exc:
            raise LighterClientError(
                "typed_lighter is not installed -- run setup_venv.sh "
                f"first: {exc}")
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()
        error: list[BaseException] = []

        def _run() -> None:
            asyncio.set_event_loop(self._loop)
            try:
                self._client = Lighter.new(
                    network=self.cfg.network,
                    account_index=self.cfg.account_index,
                    api_key_index=self.cfg.api_key_index,
                    api_private_key=self.cfg.api_private_key)
                self._loop.run_until_complete(self._client.__aenter__())
                self._started = True
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)
            finally:
                ready.set()
            if self._started:
                self._loop.run_forever()

        self._thread = threading.Thread(target=_run, daemon=True,
                                        name="lighter-rh-loop")
        self._thread.start()
        ready.wait(timeout=30)
        if error:
            raise LighterClientError(f"failed to start Lighter RH client: {error[0]}")
        if not self._started:
            raise LighterClientError("Lighter RH client did not start in 30s")

    def stop(self) -> None:
        if self._loop is not None and self._started:
            async def _close() -> None:
                await self._client.__aexit__(None, None, None)
            try:
                asyncio.run_coroutine_threadsafe(_close(), self._loop).result(timeout=10)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._started = False

    def _call(self, coro, timeout: float = 30.0):
        if not self._started or self._loop is None:
            raise LighterClientError("Lighter RH client is not started")
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
            return fut.result(timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise AmbiguousOrder(
                "Lighter call timed out -- the order may already exist; "
                "reconcile from positions / open orders, do not re-send") from exc

    def _next_client_order_index(self) -> int:
        self._client_order_seq += 1
        return self._client_order_seq

    def next_client_order_index(self) -> int:
        """Reserve the next client order index (so the executor can name
        the order before placing it and cancel by it later)."""
        return self._next_client_order_index()

    # -- market info ----------------------------------------------------
    def _decimals(self, symbol: str) -> tuple[int, int, int]:
        row = self.cfg.market_decimals.get(symbol)
        if row is None:
            raise LighterClientError(f"no market decimals for {symbol}")
        return (row["market_id"], row["price_decimals"], row["size_decimals"])

    @staticmethod
    def _scale(value: float, decimals: int) -> int:
        return int(round(float(value) * (10 ** decimals)))

    # -- orders ---------------------------------------------------------
    def place_limit(self, symbol: str, side: str, qty: float, price: float,
                    *, reduce_only: bool = False,
                    post_only: bool = True,
                    client_order_index: int | None = None) -> dict:
        """Post-only limit by default (maker). Returns the SDK SendTxResponse
        as a plain dict. Acceptance only means the server took the tx;
        confirm the fill from positions / open orders."""
        market_id, price_dec, size_dec = self._decimals(symbol)
        order = {
            "order_type": "limit",
            "market_index": market_id,
            "client_order_index": (client_order_index
                                   if client_order_index is not None
                                   else self._next_client_order_index()),
            "base_amount": self._scale(qty, size_dec),
            "is_ask": side == "SELL",
            "price": self._scale(price, price_dec),
            "time_in_force": "post-only" if post_only else "good-till-time",
            "reduce_only": reduce_only,
        }
        resp = self._call(self._client.tx.create_order(order))
        return dict(resp) if isinstance(resp, dict) else {"raw": str(resp)}

    def place_market(self, symbol: str, side: str, qty: float,
                     worst_price: float, *, reduce_only: bool = False,
                     client_order_index: int | None = None) -> dict:
        """Market (IOC) bounded by a worst acceptable price."""
        market_id, price_dec, size_dec = self._decimals(symbol)
        order = {
            "order_type": "market",
            "market_index": market_id,
            "client_order_index": (client_order_index
                                   if client_order_index is not None
                                   else self._next_client_order_index()),
            "base_amount": self._scale(qty, size_dec),
            "is_ask": side == "SELL",
            "price": self._scale(worst_price, price_dec),
            "reduce_only": reduce_only,
        }
        resp = self._call(self._client.tx.create_order(order))
        return dict(resp) if isinstance(resp, dict) else {"raw": str(resp)}

    def cancel(self, symbol: str, client_order_index: int) -> dict:
        market_id, _, _ = self._decimals(symbol)
        resp = self._call(self._client.tx.cancel_order(
            market_index=market_id, order_index=client_order_index))
        return dict(resp) if isinstance(resp, dict) else {"raw": str(resp)}

    # -- reads ----------------------------------------------------------
    def get_positions(self, symbol: str | None = None) -> list[dict]:
        """Positions for one symbol (or all). Returns [{market_id, symbol,
        qty (signed), avg_entry_price, unrealized_pnl}]. Flat markets are
        skipped."""
        resp = self._call(self._client.api.account.get(
            {"by": "index", "value": self.cfg.account_index}))
        accounts = _as_list(resp)
        out: list[dict] = []
        for account in accounts:
            positions = _get_field(account, "positions") or []
            for pos in positions:
                qty = _to_float(_get_field(pos, "position"))
                sign = _get_field(pos, "sign") or 1
                if not qty:
                    continue
                row = {
                    "market_id": _get_field(pos, "market_id"),
                    "symbol": _get_field(pos, "symbol"),
                    "qty": qty * (1 if sign >= 0 else -1),
                    "avg_entry_price": _to_float(_get_field(pos, "avg_entry_price")),
                    "unrealized_pnl": _to_float(_get_field(pos, "unrealized_pnl")),
                }
                if symbol is None or row["symbol"] == symbol:
                    out.append(row)
        return out

    def get_open_orders(self, symbol: str | None = None) -> list[dict]:
        """Open orders. The SDK surface for this is version-sensitive; if it
        fails, the caller must fall back to the account stream / REST."""
        try:
            resp = self._call(self._client.api.account.orders.active(
                account_index=self.cfg.account_index))
        except Exception as exc:  # noqa: BLE001
            raise LighterClientError(
                f"open-orders read failed (verify the SDK call at preflight): {exc}")
        rows = _as_list(resp)
        out: list[dict] = []
        for row in rows:
            sym = _get_field(row, "symbol")
            if symbol is not None and sym != symbol:
                continue
            out.append({
                "order_index": _get_field(row, "order_index"),
                "client_order_index": _get_field(row, "client_order_index"),
                "symbol": sym,
                "side": _get_field(row, "side"),
                "price": _to_float(_get_field(row, "price")),
                "size": _to_float(_get_field(row, "size")),
                "status": _get_field(row, "status"),
            })
        return out


def _as_list(resp) -> list:
    if isinstance(resp, list):
        return resp
    if isinstance(resp, dict):
        for key in ("accounts", "data", "items"):
            if isinstance(resp.get(key), list):
                return resp[key]
        return [resp]
    items = getattr(resp, "accounts", None)
    if isinstance(items, list):
        return items
    return [resp]


def _get_field(obj, name: str):
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _to_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
