"""Arcus account WebSocket feed: userFills + orders push (read-only).

Why: maker fill detection used to wait for the bot's main cycle
(~6.5s: book sampling + sleep), so the Lighter hedge went out on
average ~4s after the Arcus maker filled. Arcus pushes order
lifecycle events on the `orders` / `userFills` channels; subscribing
needs NO authentication (official docs, verified live 2026-12-15:
account-scoped channels are public reads keyed by address +
accountIndex, same as the REST account reads). This module only
RECEIVES: it never places/cancels anything and holds no key.

Threading contract: a background thread owns the socket and appends
parsed events to a queue, setting `wake` on every event. ALL trading
state stays on the bot's main thread, which drains the queue and
acts (PairManager.advance_ws_fills). A dead/stalled WS therefore
degrades to the old REST polling path -- it can never block or
corrupt trading, and REST poll_maker_fills remains the fallback
reconciler every cycle (a missed push is caught there, exactly as
before this module existed).

Events (dicts):
  fill:  {kind, trade_id, order_id, client_id, market, side, size,
          price, remaining, created_at_us, recv_ts, is_snapshot}
  order: {kind, order_id, client_id, market, side, status,
          filled_size, remaining, avg_fill_price, price,
          updated_at_us, recv_ts, is_snapshot}
Snapshot frames (subscribe reply, incl. after reconnect) are queued
with is_snapshot=True: the consumer only acts on events matching a
currently-resting maker order and dedupes fills by trade_id, so
replayed history is inert while a fill that happened during a
disconnect is still picked up fast.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8))

try:
    import websockets
except ImportError:  # noqa: BLE001
    websockets = None  # type: ignore[assignment]

ARCUS_WS_URL = "wss://api.arcus.xyz/v1/ws?compression=0"
WS_BACKOFF_MAX = 30.0
# Snapshot sizes: enough to cover fills/orders from a disconnect gap
# for our order rate (a handful per day), small enough to stay cheap.
N_FILLS_SNAPSHOT = 20
N_CLOSED_SNAPSHOT = 20


def _log(msg: str) -> None:
    now = datetime.now(tz=CST).strftime("%H:%M:%S")
    print(f"[{now}] [arcus-ws] {msg}", flush=True)


def _f(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def parse_frame(msg: dict, recv_ts: float) -> list[dict]:
    """One WS frame -> zero or more events. Pure; unit-tested."""
    if not isinstance(msg, dict):
        return []
    channel = msg.get("channel")
    contents = msg.get("contents")
    if not isinstance(contents, dict):
        return []
    is_snapshot = bool(contents.get("isSnapshot")) \
        or msg.get("type") == "subscribed"
    events: list[dict] = []
    if channel == "userFills":
        for row in contents.get("fills") or []:
            if not isinstance(row, dict):
                continue
            events.append({
                "kind": "fill",
                "trade_id": str(row.get("tradeId") or ""),
                "order_id": str(row.get("orderId") or ""),
                "client_id": str(row.get("clientId") or ""),
                "market": row.get("marketDisplayName") or msg.get("market"),
                "side": row.get("side"),
                "size": _f(row.get("size")) or 0.0,
                "price": _f(row.get("price")),
                "remaining": _f(row.get("remainingSize")),
                "created_at_us": row.get("createdAt"),
                "recv_ts": recv_ts,
                "is_snapshot": is_snapshot,
            })
    elif channel == "orders":
        rows = []
        if is_snapshot:
            rows += [(r, True) for r in contents.get("openOrders") or []]
            rows += [(r, True)
                     for r in contents.get("recentClosedOrders") or []]
        elif contents.get("orderId"):
            rows.append((contents, False))
        for row, snap in rows:
            if not isinstance(row, dict):
                continue
            events.append({
                "kind": "order",
                "order_id": str(row.get("orderId") or ""),
                "client_id": str(row.get("clientId") or ""),
                "market": row.get("marketDisplayName") or msg.get("market"),
                "side": row.get("side"),
                "status": str(row.get("status") or "").upper(),
                "filled_size": _f(row.get("filledSize")),
                "remaining": _f(row.get("remainingSize")),
                "avg_fill_price": _f(row.get("avgFillPrice")),
                "price": _f(row.get("price")),
                "updated_at_us": row.get("updatedAt"),
                "recv_ts": recv_ts,
                "is_snapshot": snap,
            })
    return events


class ArcusWsFills:
    """Background-thread Arcus account feed for ONE subaccount.

    address: master wallet; account_index: 0 = bot1, 1 = bot2.
    ws_url injectable for tests. No auth: subscribe frames carry only
    the address + accountIndex (docs: subscribing is never
    authenticated; the API key authorizes writes only).
    """

    def __init__(self, address: str, account_index: int = 0,
                 ws_url: str | None = None) -> None:
        if websockets is None:
            raise RuntimeError(
                "missing websockets library: pip install websockets==17.4")
        self.address = (address or "").strip().lower()
        self.account_index = int(account_index)
        self._ws_url = ws_url or ARCUS_WS_URL
        self._lock = threading.Lock()
        self._queue: list[dict] = []
        self.wake = threading.Event()
        self._connected = False
        self._subscribed: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reconnects = 0
        self.messages = 0
        self.events_queued = 0
        self.last_error: str | None = None
        self.last_frame_ts: float | None = None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._thread_main,
                                        name="arcus-ws", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.wake.set()

    # -- consumer side (main thread) ------------------------------------
    def drain(self) -> list[dict]:
        """All queued events; clears the wake flag when empty."""
        with self._lock:
            events, self._queue = self._queue, []
        if not self.has_pending():
            self.wake.clear()
        return events

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._queue)

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected and len(self._subscribed) >= 2

    def status(self) -> dict:
        with self._lock:
            return {
                "connected": self._connected,
                "subscribed": sorted(self._subscribed),
                "reconnects": self.reconnects,
                "messages": self.messages,
                "events_queued": self.events_queued,
                "pending": len(self._queue),
                "last_error": self.last_error,
                "last_frame_age_sec": (
                    round(time.time() - self.last_frame_ts, 1)
                    if self.last_frame_ts else None),
            }

    # -- producer side (WS thread) --------------------------------------
    def _enqueue(self, events: list[dict]) -> None:
        if not events:
            return
        with self._lock:
            self._queue.extend(events)
            self.events_queued += len(events)
        self.wake.set()

    def _thread_main(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                asyncio.run(self._run_once())
                backoff = 1.0
            except Exception as exc:  # noqa: BLE001 -- never kill the bot
                with self._lock:
                    self.last_error = f"{type(exc).__name__}: {exc}"[:200]
                _log(f"disconnected ({self.last_error}); REST polling "
                     f"covers fills, reconnect in {backoff:.0f}s")
            with self._lock:
                self._connected = False
                self._subscribed = set()
            if self._stop.is_set():
                break
            self.reconnects += 1
            self._stop.wait(backoff)
            backoff = min(backoff * 2, WS_BACKOFF_MAX)

    async def _run_once(self) -> None:
        async with websockets.connect(
                self._ws_url, ping_interval=30, ping_timeout=20,
                close_timeout=5) as ws:
            for channel, extra in (
                    ("userFills", {"nFills": N_FILLS_SNAPSHOT}),
                    ("orders", {"nRecentClosed": N_CLOSED_SNAPSHOT})):
                await ws.send(json.dumps({
                    "type": "subscribe", "channel": channel,
                    "id": self.address,
                    "accountIndex": self.account_index, **extra}))
            with self._lock:
                self._connected = True
            _log(f"connected, subscribing userFills+orders "
                 f"(accountIndex={self.account_index})")
            while not self._stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                except asyncio.TimeoutError:
                    continue
                recv_ts = time.time()
                with self._lock:
                    self.messages += 1
                    self.last_frame_ts = recv_ts
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if msg.get("type") == "subscribed" and msg.get("channel"):
                    with self._lock:
                        self._subscribed.add(msg["channel"])
                    _log(f"subscribed {msg['channel']} "
                         f"(accountIndex={msg.get('accountIndex')})")
                elif msg.get("type") == "error":
                    _log(f"error frame: {str(msg)[:200]}")
                    with self._lock:
                        self.last_error = f"error frame: {msg}"[:200]
                # Account-scoped frames carry accountIndex; never queue
                # another subaccount's events (same address, other bot).
                idx = msg.get("accountIndex")
                if idx is not None and int(idx) != self.account_index:
                    continue
                self._enqueue(parse_frame(msg, recv_ts))
