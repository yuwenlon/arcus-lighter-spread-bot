"""Lighter RH order-book WebSocket feed for the bot (read-only, no orders).

Adapted from the proven sampler (/root/sampling/sample_lighter_rh.py,
LighterWsBooks, verified 2026-12-11 on Altare): one WS connection to
wss://api.rh.lighter.xyz/stream, subscribe order_book/<market_id> per
market, maintain the local book from snapshot + deltas, resubscribe on a
nonce gap, auto-reconnect with backoff. get_book() returns None while
disconnected or before the first snapshot -- never fake data.

Why WS: the Standard tier allows 60 REST requests per rolling minute; the
bot polls 7 markets every 3s, which would exceed it. REST stays as the
transport only when no WS object is configured (dry-run/backtest compat).
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import datetime, timedelta, timezone

from basis import Book, Level

CST = timezone(timedelta(hours=8))

try:
    import websockets
except ImportError:  # noqa: BLE001
    websockets = None  # type: ignore[assignment]

LIGHTER_WS_URL = "wss://api.rh.lighter.xyz/stream"
WS_PING_SEC = 60.0
WS_BACKOFF_MAX = 30.0


def _log(msg: str) -> None:
    now = datetime.now(tz=CST).strftime("%H:%M:%S")
    print(f"[{now}] [lighter-ws] {msg}", flush=True)


class LighterWsBooks:
    """Background-thread WS book keeper. Main thread reads via get_book().

    market_ids: {asset: lighter market_id}. ws_url is injectable so unit
    tests can point it at a fake local server.
    """

    def __init__(self, market_ids: dict[str, int], ws_url: str | None = None,
                 proxy_url: str | None = None) -> None:
        if websockets is None:
            raise RuntimeError("missing websockets library: pip install websockets==17.4")
        self.market_ids = dict(market_ids)
        self.id_to_asset = {v: k for k, v in market_ids.items()}
        self._ws_url = ws_url or LIGHTER_WS_URL
        self._proxy_url = proxy_url
        self._lock = threading.Lock()
        self._books: dict[int, dict] = {}
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reconnects = 0
        self.messages = 0
        self.resubscribes = 0
        self.last_error: str | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._thread_main,
                                        name="lighter-ws", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    def ready_assets(self) -> list[str]:
        with self._lock:
            return [self.id_to_asset[mid] for mid, b in self._books.items()
                    if b.get("snapshot") and self._connected]

    def wait_ready(self, timeout: float) -> list[str]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready = self.ready_assets()
            if len(ready) >= len(self.market_ids):
                return ready
            time.sleep(0.2)
        return self.ready_assets()

    def get_book(self, asset: str) -> Book | None:
        """Latest local snapshot as a bot Book; None when disconnected or
        before the first snapshot (never fake data)."""
        mid = self.market_ids[asset]
        with self._lock:
            if not self._connected:
                return None
            b = self._books.get(mid)
            if not b or not b.get("snapshot"):
                return None
            bids = [Level(p, s) for p, s in sorted(b["bids"].items(), reverse=True) if s > 0]
            asks = [Level(p, s) for p, s in sorted(b["asks"].items()) if s > 0]
        if not bids or not asks:
            return None
        return Book(venue="lighter_rh", symbol=asset, bids=bids, asks=asks)

    def status(self) -> dict:
        with self._lock:
            return {
                "connected": self._connected,
                "reconnects": self.reconnects,
                "messages": self.messages,
                "resubscribes": self.resubscribes,
                "last_error": self.last_error,
                "snapshot": {self.id_to_asset[mid]: bool(b.get("snapshot"))
                             for mid, b in self._books.items()},
            }

    # -- background thread ----------------------------------------------
    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run())
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            _log(f"thread exited: {self.last_error}")
        finally:
            with self._lock:
                self._connected = False
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    async def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                await self._connect_and_stream()
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"
                _log(f"disconnected: {self.last_error}, retry in {backoff:.0f}s")
            with self._lock:
                self._connected = False
            if self._stop.is_set():
                return
            self.reconnects += 1
            for _ in range(int(backoff * 10)):
                if self._stop.is_set():
                    return
                await asyncio.sleep(0.1)
            backoff = min(backoff * 2, WS_BACKOFF_MAX)

    async def _connect_and_stream(self) -> None:
        async with websockets.connect(
                self._ws_url, proxy=self._proxy_url, ping_interval=20,
                close_timeout=5, max_size=10 * 1024 * 1024) as ws:
            try:
                hello = await asyncio.wait_for(ws.recv(), timeout=15)
                _log(f"connected: {str(hello)[:120]}")
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"waiting for WS hello failed: {type(exc).__name__}") from exc
            for mid in self.market_ids.values():
                await ws.send(json.dumps({"type": "subscribe",
                                          "channel": f"order_book/{mid}"}))
                await asyncio.sleep(0.05)
            with self._lock:
                self._connected = True
            _log(f"subscribed to {len(self.market_ids)} order_book channels")
            ping_task = asyncio.create_task(self._pinger(ws))
            try:
                async for msg in ws:
                    if self._stop.is_set():
                        return
                    await self._handle_message(ws, msg)
            finally:
                ping_task.cancel()
                with self._lock:
                    self._connected = False

    async def _pinger(self, ws) -> None:
        try:
            while not self._stop.is_set():
                await asyncio.sleep(WS_PING_SEC)
                if self._stop.is_set():
                    return
                await ws.send(json.dumps({"type": "ping"}))
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            _log(f"ping failed: {type(exc).__name__}: {exc}")

    async def _handle_message(self, ws, msg: str) -> None:
        try:
            d = json.loads(msg)
        except Exception:  # noqa: BLE001
            return
        self.messages += 1
        t = d.get("type")
        if t == "ping":
            try:
                await ws.send(json.dumps({"type": "pong"}))
            except Exception:  # noqa: BLE001
                pass
            return
        if t == "pong":
            return
        if "error" in d:
            self.last_error = str(d.get("error"))[:200]
            _log(f"server error: {self.last_error}")
            return
        if t not in ("subscribed/order_book", "update/order_book"):
            return
        ch = str(d.get("channel") or "")
        try:
            mid = int(ch.split(":")[1])
        except (IndexError, ValueError):
            return
        ob = d.get("order_book") or {}
        levels_b = ob.get("bids") or []
        levels_a = ob.get("asks") or []
        try:
            nonce = int(ob["nonce"])
            begin = int(ob.get("begin_nonce", 0))
        except (KeyError, TypeError, ValueError):
            return
        resub: list[int] = []
        with self._lock:
            book = self._books.setdefault(
                mid, {"bids": {}, "asks": {}, "nonce": None, "snapshot": False})
            if t == "subscribed/order_book":
                book["bids"] = {float(l["price"]): float(l["size"]) for l in levels_b
                                if float(l.get("size", 0)) > 0}
                book["asks"] = {float(l["price"]): float(l["size"]) for l in levels_a
                                if float(l.get("size", 0)) > 0}
                book["nonce"] = nonce
                book["snapshot"] = True
            else:  # update/order_book: only the changed levels
                if not book.get("snapshot"):
                    return
                if begin != book.get("nonce"):
                    book["snapshot"] = False
                    book["bids"] = {}
                    book["asks"] = {}
                    book["nonce"] = None
                    resub.append(mid)
                    _log(f"{self.id_to_asset.get(mid, mid)} nonce gap "
                         f"(begin {begin} != last {book.get('nonce')}), resubscribing")
                else:
                    for l in levels_b:
                        p, s = float(l["price"]), float(l["size"])
                        if s <= 0:
                            book["bids"].pop(p, None)
                        else:
                            book["bids"][p] = s
                    for l in levels_a:
                        p, s = float(l["price"]), float(l["size"])
                        if s <= 0:
                            book["asks"].pop(p, None)
                        else:
                            book["asks"][p] = s
                    book["nonce"] = nonce
        for mid in resub:
            self.resubscribes += 1
            try:
                await ws.send(json.dumps({"type": "unsubscribe",
                                          "channel": f"order_book/{mid}"}))
                await asyncio.sleep(0.05)
                await ws.send(json.dumps({"type": "subscribe",
                                          "channel": f"order_book/{mid}"}))
            except Exception as exc:  # noqa: BLE001
                _log(f"{self.id_to_asset.get(mid, mid)} resubscribe failed: {exc}")
