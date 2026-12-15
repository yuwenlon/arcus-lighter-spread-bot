"""Execution: simulated (dry-run) and live executors + pair lifecycle.

Design (lessons + SoDEX-Bulk pair 009):
  - The maker leg is ALWAYS Arcus (post-only ALO; posting there saves the
    2.25 bps taker fee). The hedge leg is ALWAYS Lighter taker (free).
  - Before sending the hedge, RE-READ the maker leg's actual position:
    zero -> abort the pair (no hedge); partial -> hedge only the actual qty.
  - Close Lighter first, then Arcus by the amount actually closed on Lighter.
    If the Arcus close is rejected, re-open Lighter by the over-closed amount
    and halt (never leave a naked leg by choice).
  - An order whose outcome is unknown (timeout, ambiguous response) is NEVER
    re-sent: reconcile from positions / open orders instead. Unclear state
    fails closed (pause new opens).
  - An orphan leg (a position with no matching pair) is market-closed
    immediately, no threshold check.

Dry-run fills are simulated against live books (or reconstructed prices in
replay). The live executor wraps the real venue clients and is gated by
preflight; dry-run never imports it.
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from basis import Book, Sample, vwap

BUY = "BUY"
SELL = "SELL"


@dataclass
class Order:
    order_id: str
    venue: str            # "arcus" | "lighter_rh"
    asset: str
    side: str             # BUY | SELL
    qty: float
    price: float          # limit price, or worst price for a taker order
    tif: str              # "ALO" (maker) | "IOC" (taker)
    status: str = "NEW"   # NEW | FILLED | CANCELLED | REJECTED | UNKNOWN
    filled_qty: float = 0.0
    avg_price: float | None = None
    ts: float = 0.0
    error: str = ""


@dataclass
class Position:
    venue: str
    asset: str
    qty: float = 0.0      # signed: + long, - short
    avg_price: float | None = None
    realised_pnl_usd: float = 0.0


@dataclass
class Pair:
    pair_id: str
    asset: str
    direction: str        # "SHORT" (short Lighter / long Arcus) | "LONG"
    route: str            # "maker" | "taker"
    qty: float            # intended qty per leg
    tranche: int = 1       # ladder level 1..N (one pair record per tranche)
    exit_level_bps: float | None = None  # exit when deviation falls to this
    status: str = "OPENING_MAKER"
    maker_order_id: str = ""
    hedge_order_id: str = ""
    legs: dict = field(default_factory=dict)  # venue -> {side, qty, avg_price}
    entry_basis_bps: float | None = None
    entry_trade_e_bps: float | None = None  # tradeable spread (bps)
    # locked at the fill (sell_e SHORT / buy_e LONG), from the
    # fill-time sample; the journal net uses this, not the signal-time
    # entry_basis_bps (AMD-4: signal 11.61 vs locked 10.36).
    opened_ts: float = 0.0
    maker_placed_ts: float = 0.0
    reprices: int = 0
    closed_ts: float | None = None
    close_reason: str = ""
    net_bps: float | None = None
    net_usd: float | None = None
    net_usd_bps_math: float | None = None
    exit_arcus_taker: bool = False  # True when the Arcus exit fell back to taker
    events: list[str] = field(default_factory=list)

    def log(self, msg: str) -> None:
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")


class BookMarketView:
    """Live books for one cycle: {asset: (lighter_book, arcus_book)}."""

    def __init__(self, books: dict[str, tuple[Book, Book]]) -> None:
        self.books = books

    def _pair(self, asset: str) -> tuple[Book, Book]:
        return self.books[asset]

    def mid_price(self, asset: str) -> float:
        l_book, a_book = self._pair(asset)
        return ((l_book.best_bid + l_book.best_ask) / 2
                + (a_book.best_bid + a_book.best_ask) / 2) / 2

    def _arcus_fresh(self, asset: str) -> bool:
        book = self._pair(asset)[1]
        if getattr(book, "stale", False):
            return False
        fetched = getattr(book, "fetched_ts", None)
        return fetched is None or time.time() - fetched <= 6.0

    def arcus_bid(self, asset: str) -> float | None:
        # Maker pricing must use a fresh book: a stale touch is how
        # POST_ONLY_WOULD_CROSS rejections happen. VWAP below stays
        # available for taker/rescue bounds, where the venue executes
        # at market and the stale figure is only a sanity bound.
        return self._pair(asset)[1].best_bid if self._arcus_fresh(asset) else None

    def arcus_ask(self, asset: str) -> float | None:
        return self._pair(asset)[1].best_ask if self._arcus_fresh(asset) else None

    def arcus_vwap(self, asset: str, side: str, qty: float) -> float | None:
        book = self._pair(asset)[1]
        return vwap(book.bids if side == SELL else book.asks, qty)

    def lighter_vwap(self, asset: str, side: str, qty: float) -> float | None:
        book = self._pair(asset)[0]
        return vwap(book.bids if side == SELL else book.asks, qty)


class SampleMarketView:
    """Replay view: reconstruct absolute VWAP prices from a recorded Sample.

    The sample stores tradeable bases, not absolute VWAPs. Reconstruction:
    a_buy / a_sell ~= Arcus mid +/- half the top spread; then
    e_sell = sell_e / k + a_buy, e_buy = buy_e / k + a_sell.
    Approximate (top spread stands in for the VWAP walk); the error is
    second-order for P&L, and replay also records the exact bps-math P&L
    as a cross-check.
    """

    def __init__(self, sample: Sample) -> None:
        self.s = sample

    def mid_price(self, asset: str) -> float:
        return (self.s.e_mid + self.s.a_mid) / 2

    def arcus_bid(self, asset: str) -> float | None:
        return self.s.a_mid * (1 - self.s.a_spread / 20000)

    def arcus_ask(self, asset: str) -> float | None:
        return self.s.a_mid * (1 + self.s.a_spread / 20000)

    def _arcus_vwap(self, side: str) -> float:
        half = self.s.a_mid * self.s.a_spread / 20000
        return self.s.a_mid - half if side == SELL else self.s.a_mid + half

    def arcus_vwap(self, asset: str, side: str, qty: float) -> float | None:
        return self._arcus_vwap(side)

    def lighter_vwap(self, asset: str, side: str, qty: float) -> float | None:
        mid_px = self.mid_price(asset)
        k = 10_000.0 / mid_px
        if side == SELL:
            return self.s.sell_e / k + self._arcus_vwap(BUY)
        return self.s.buy_e / k + self._arcus_vwap(SELL)


class DryRunExecutor:
    """Simulated venue: positions + resting maker orders, filled against a
    MarketView. No network, no keys. Maker fills only when the opposite
    side's best price crosses the limit (post-only at the touch)."""

    def __init__(self) -> None:
        self.positions: dict[tuple[str, str], Position] = {}
        self.orders: dict[str, Order] = {}
        self._seq = itertools.count(1)

    def available_margin(self) -> tuple[float, float]:
        """Dry-run: no real money, margin is never the constraint."""
        return float("inf"), float("inf")

    def _next_id(self, venue: str) -> str:
        return f"dry-{venue}-{next(self._seq)}"

    def get_position(self, venue: str, asset: str) -> Position:
        return self.positions.get((venue, asset), Position(venue, asset))

    def _apply_fill(self, venue: str, asset: str, side: str, qty: float,
                    price: float) -> None:
        pos = self.positions.setdefault((venue, asset), Position(venue, asset))
        signed = qty if side == BUY else -qty
        if pos.qty == 0 or (pos.qty > 0) == (signed > 0):
            total = abs(pos.qty) + qty
            pos.avg_price = ((abs(pos.qty) * (pos.avg_price or price)
                              + qty * price) / total) if total else price
            pos.qty += signed
        else:
            closed = min(abs(pos.qty), qty)
            pnl = (price - (pos.avg_price or price)) * closed
            if pos.qty < 0:
                pnl = -pnl
            pos.realised_pnl_usd += pnl
            pos.qty += signed
            if abs(pos.qty) < 1e-12:
                pos.qty = 0.0
                pos.avg_price = None

    def place_maker(self, venue: str, asset: str, side: str, qty: float,
                    price: float, now: float) -> Order:
        order = Order(order_id=self._next_id(venue), venue=venue, asset=asset,
                      side=side, qty=qty, price=price, tif="ALO", ts=now)
        self.orders[order.order_id] = order
        return order

    def place_taker(self, venue: str, asset: str, side: str, qty: float,
                    view, now: float, worst_bps: float = 2.0) -> Order:
        """Immediate-or-cancel at VWAP. worst_bps bounds the acceptable
        slippage vs the touch; depth insufficient -> REJECTED (never partial
        in dry-run: a partial fill is worse than a clean reject for the
        hedge-size logic)."""
        fn = view.arcus_vwap if venue == "arcus" else view.lighter_vwap
        fill_px = fn(asset, side, qty)
        order = Order(order_id=self._next_id(venue), venue=venue, asset=asset,
                      side=side, qty=qty, price=fill_px or 0.0, tif="IOC", ts=now)
        if fill_px is None:
            order.status = "REJECTED"
            order.error = "insufficient depth for taker fill"
            self.orders[order.order_id] = order
            return order
        order.status = "FILLED"
        order.filled_qty = qty
        order.avg_price = fill_px
        self._apply_fill(venue, asset, side, qty, fill_px)
        self.orders[order.order_id] = order
        return order

    def cancel(self, order_id: str) -> bool:
        order = self.orders.get(order_id)
        if order is None:
            return True  # never placed / already gone: nothing to cancel
        if order.status == "NEW":
            order.status = "CANCELLED"
        return True

    def poll_maker_fills(self, view) -> list[Order]:
        """Check resting Arcus maker orders against the current view.
        A buy limit fills when the best ask touches the limit; a sell limit
        fills when the best bid touches it. Full qty at the limit price."""
        filled: list[Order] = []
        for order in list(self.orders.values()):
            if order.status != "NEW" or order.venue != "arcus":
                continue
            if order.side == BUY:
                ask = view.arcus_ask(order.asset)
                if ask is not None and ask <= order.price:
                    self._fill_maker(order)
                    filled.append(order)
            else:
                bid = view.arcus_bid(order.asset)
                if bid is not None and bid >= order.price:
                    self._fill_maker(order)
                    filled.append(order)
        return filled

    def apply_ws_events(self) -> list[Order]:
        """Dry-run has no venue push feed; fills simulate in poll."""
        return []

    def _fill_maker(self, order: Order) -> None:
        order.status = "FILLED"
        order.filled_qty = order.qty
        order.avg_price = order.price
        self._apply_fill(order.venue, order.asset, order.side,
                         order.qty, order.price)

    def market_close(self, venue: str, asset: str, qty: float, view,
                     now: float) -> Order:
        """Reduce-only taker close, capped at the actual position size.
        Never flips a position. Returns the fill order (possibly REJECTED)."""
        pos = self.get_position(venue, asset)
        close_qty = min(abs(pos.qty), qty)
        if close_qty <= 0:
            order = Order(order_id=self._next_id(venue), venue=venue, asset=asset,
                          side=BUY if pos.qty < 0 else SELL, qty=0.0,
                          price=0.0, tif="IOC", ts=now, status="REJECTED",
                          error="no position to close")
            self.orders[order.order_id] = order
            return order
        side = SELL if pos.qty > 0 else BUY
        return self.place_taker(venue, asset, side, close_qty, view, now)


class LiveNotReady(RuntimeError):
    """Live trading is blocked: the message lists exactly what is missing."""


class LiveExecutor:
    """Real venue executor (wraps arcus_client + lighter_client).

    Same interface as DryRunExecutor so PairManager works unchanged:
    place_maker / place_taker / cancel / poll_maker_fills / market_close /
    get_position, plus .orders and .positions dicts.

    Rules (same as dry-run, enforced against real venues):
      - Maker leg is always Arcus (ALO); hedge leg always Lighter taker.
      - Fills are confirmed ONLY from venue positions / open orders, never
        from a place response (Arcus answers 202 Accepted; Lighter answers
        tx acceptance). avg_price comes from the venue's own fill price
        when reported, else from the position's average entry price ONLY
        when the order opened the position from flat; on a close/add
        with no reported fill price it is None (unknown), never the
        remaining position's entry price and never the submit price.
      - An order whose outcome is unknown is NEVER re-sent; it is marked
        UNKNOWN and PairManager fails closed.
      - Quantities are floored to the venue step size and prices to the tick
        before sending; below-minimum orders are rejected locally.
      - Venue reads are synced (positions + open orders); every
        position-critical read forces a fresh sync of the affected
        venue/asset only, to stay inside REST rate limits.
    """

    def __init__(self, config: dict, *, arcus=None, lighter=None,
                 arcus_map: dict | None = None,
                 lighter_map: dict | None = None,
                 sync_interval_sec: float = 1.0) -> None:
        self.config = config
        self._arcus = arcus
        self._lighter = lighter
        self.arcus_map = arcus_map or {}
        self.lighter_map = lighter_map or {}
        self.sync_interval_sec = float(sync_interval_sec)
        self.orders: dict[str, Order] = {}
        self.positions: dict[tuple[str, str], Position] = {}
        self._refs: dict[str, dict] = {}
        self._venue_open: dict[str, dict] = {}
        self._seq = itertools.count(1)
        self._last_sync = 0.0
        self._started = False
        # Maker index-lag guards (2026-12-15 NVDA-1 / AMD-3 naked legs):
        # a just-placed order can be missing from openOrders for a while
        # (venue index lag) while it is in fact resting and later fills.
        # Judging that first absence as UNKNOWN + HALT left both legs
        # naked when the orders filled minutes later. A never-seen order
        # younger than the grace stays NEW; a seen-then-gone order needs
        # consecutive gone polls; either way fills are checked before
        # UNKNOWN is judged.
        self.maker_index_grace_sec = 90.0
        self.maker_gone_confirm_polls = 3
        # Arcus WS fill push (2026-12-15 latency fix): background feed
        # of userFills/orders events; the main thread drains it via
        # apply_ws_events() and hedges immediately instead of waiting
        # for the next ~6.5s cycle. REST poll_maker_fills stays as the
        # fallback reconciler -- WS is an accelerator, never the only
        # path. config execution.arcus_ws=false disables it.
        self.arcus_ws = None
        self._arcus_ws_enabled = bool(
            config.get("execution", {}).get("arcus_ws", True))

    # -- preflight (config level, no network) ---------------------------
    def ensure_live_ready(self) -> list[str]:
        """Preflight. Returns a list of blockers (empty = ready)."""
        blockers: list[str] = []
        if self.config.get("dry_run", True):
            blockers.append("config dry_run is still true")
        arcus_cfg = self.config.get("arcus", {})
        if not (arcus_cfg.get("key_path") or arcus_cfg.get("key_env")):
            blockers.append("no Arcus key path or env var configured")
        if not arcus_cfg.get("address"):
            blockers.append("no Arcus master wallet address configured")
        lighter_cfg = self.config.get("lighter", {})
        if not (lighter_cfg.get("key_path") or lighter_cfg.get("key_env")):
            blockers.append("no Lighter RH key path or env var configured")
        if lighter_cfg.get("api_key_index") is None:
            blockers.append("no Lighter RH api_key_index configured")
        if not lighter_cfg.get("account_index"):
            blockers.append("no Lighter RH account_index configured")
        return blockers

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        if self._lighter is not None:
            self._lighter.start()
        self._started = True
        self._start_arcus_ws()
        self.sync(force=True)

    def _start_arcus_ws(self) -> None:
        """Start the Arcus fill-push feed. Fail-safe: any failure logs
        and leaves REST polling as the only (previous) path."""
        if not self._arcus_ws_enabled or self._arcus is None:
            return
        try:
            from arcus_ws import ArcusWsFills
            address = getattr(self._arcus, "address", "") or \
                self.config.get("arcus", {}).get("address", "")
            if not address:
                self._log("arcus WS fill feed skipped: no address")
                return
            index = int(getattr(self._arcus, "account_index",
                                self.config.get("arcus", {})
                                .get("account_index", 0)))
            ws_url = self.config.get("arcus", {}).get("ws_url")
            if not ws_url:
                base = getattr(self._arcus, "base_url", "") or ""
                if base.startswith("https://"):
                    ws_url = "wss://" + base[len("https://"):] + \
                        "/v1/ws?compression=0"
            self.arcus_ws = ArcusWsFills(address, index, ws_url=ws_url)
            self.arcus_ws.start()
            self._log(f"arcus WS fill feed starting (accountIndex={index})")
        except Exception as exc:  # noqa: BLE001 -- degrade to polling
            self.arcus_ws = None
            self._log(f"arcus WS fill feed unavailable ({exc}); "
                      f"REST polling only")

    def stop(self) -> None:
        if self.arcus_ws is not None:
            try:
                self.arcus_ws.stop()
            except Exception:
                pass
            self.arcus_ws = None
        if self._lighter is not None:
            try:
                self._lighter.stop()
            except Exception:
                pass
        self._started = False

    # -- Arcus WS fill push (accelerator; REST poll is the fallback) ---
    @property
    def ws_wake_event(self):
        """threading.Event set on every queued WS event, or None."""
        return self.arcus_ws.wake if self.arcus_ws is not None else None

    def ws_has_pending(self) -> bool:
        return bool(self.arcus_ws is not None
                    and self.arcus_ws.has_pending())

    def apply_ws_events(self) -> list[Order]:
        """Drain queued Arcus WS events into maker-order state.

        Returns maker orders that became terminal (FILLED / CANCELLED /
        REJECTED) from these events, for PairManager to advance at
        once. Matching is strict: only a currently-NEW Arcus maker
        order, matched by venue orderId or clientId, same side. Fill
        events dedupe by tradeId (snapshot replays after reconnect
        are inert); a partial fill only accumulates filled_qty -- the
        order turns FILLED when remainingSize hits 0, or when a
        terminal order event arrives with fills on record (partial
        fill then cancel: hedge the actual filled qty, same as the
        REST poll path). Events for anything else are ignored: the
        REST poll remains the reconciler of record."""
        if self.arcus_ws is None:
            return []
        events = self.arcus_ws.drain()
        if not events:
            return []
        terminal: list[Order] = []
        for ev in events:
            order = self._match_ws_order(ev)
            if order is None or order.status != "NEW":
                continue
            ref = self._refs.setdefault(order.order_id, {})
            if ev["kind"] == "fill":
                self._apply_ws_fill(order, ref, ev)
            elif ev["kind"] == "order":
                self._apply_ws_order_event(order, ref, ev)
            if order.status in ("FILLED", "CANCELLED", "REJECTED") \
                    and order not in terminal:
                terminal.append(order)
        return terminal

    def _match_ws_order(self, ev: dict) -> Order | None:
        oid = ev.get("order_id") or ""
        cid = ev.get("client_id") or ""
        for order in list(self.orders.values()):
            if order.venue != "arcus" or order.status != "NEW":
                continue
            ref = self._refs.get(order.order_id, {})
            if oid and oid in (order.order_id, str(ref.get("order_id"))):
                pass
            elif cid and cid == str(ref.get("client_id") or ""):
                pass
            else:
                continue
            if ev.get("side") and ev["side"] != order.side:
                continue
            if ev.get("market") and ref.get("symbol") \
                    and ev["market"] != ref["symbol"]:
                continue
            return order
        return None

    def _apply_ws_fill(self, order: Order, ref: dict, ev: dict) -> None:
        seen = ref.setdefault("ws_trade_ids", set())
        trade_id = ev.get("trade_id") or ""
        if trade_id and trade_id in seen:
            return
        if trade_id:
            seen.add(trade_id)
        size = float(ev.get("size") or 0.0)
        if size <= 0:
            return
        prev_qty = order.filled_qty
        prev_notional = prev_qty * (order.avg_price or 0.0)
        order.filled_qty = min(prev_qty + size, order.qty)
        if ev.get("price") is not None and order.filled_qty > 0:
            order.avg_price = (prev_notional + size * float(ev["price"])) \
                / order.filled_qty
        ref["ws_last_fill_recv_ts"] = ev.get("recv_ts")
        ref["ws_last_fill_created_us"] = ev.get("created_at_us")
        remaining = ev.get("remaining")
        if remaining is not None and remaining <= 0:
            order.status = "FILLED"
            self._log(f"{order.order_id} FILLED via WS userFills "
                      f"({order.filled_qty} @ {order.avg_price})")

    def _apply_ws_order_event(self, order: Order, ref: dict,
                              ev: dict) -> None:
        status = ev.get("status") or ""
        if status in ("OPEN", "NEW", "PARTIALLY_FILLED"):
            ref["seen_open"] = True
            ref["gone_polls"] = 0
            return
        if status == "FILLED":
            filled = ev.get("filled_size")
            if filled is not None and filled > order.filled_qty:
                order.filled_qty = min(filled, order.qty)
            if order.filled_qty <= 0:
                order.filled_qty = order.qty
            if ev.get("avg_fill_price") is not None:
                order.avg_price = float(ev["avg_fill_price"])
            elif order.avg_price is None:
                order.avg_price = order.price
            order.status = "FILLED"
            self._log(f"{order.order_id} FILLED via WS orders "
                      f"({order.filled_qty} @ {order.avg_price})")
            return
        if status in ("CANCELLED", "CANCELED", "REJECTED", "EXPIRED"):
            if order.filled_qty > 0:
                # Partial fill, then terminal: hedge what actually
                # filled (REST poll does the same via position move).
                if order.avg_price is None:
                    order.avg_price = order.price
                order.status = "FILLED"
                self._log(f"{order.order_id} {status} via WS after "
                          f"partial fill {order.filled_qty} -- FILLED "
                          f"for the filled qty")
            else:
                order.status = "CANCELLED" if "CANCEL" in status \
                    else "REJECTED"
                order.error = f"venue {status} (WS orders)"
                self._log(f"{order.order_id} {order.status} via WS "
                          f"orders (no fill)")

    def available_margin(self) -> tuple[float | None, float | None]:
        """(Lighter available balance, Arcus free collateral) in USDG.
        Either side is None when its read fails -- the caller must treat
        that as 'cannot verify, do not open' (fail-closed). Best effort:
        never raises."""
        lighter_avail: float | None = None
        arcus_free: float | None = None
        if self._lighter is not None:
            try:
                lighter_avail = self._lighter.get_available_balance()
            except Exception:  # noqa: BLE001 - unreadable means do not open
                lighter_avail = None
        if self._arcus is not None:
            try:
                arcus_free = float(self._arcus.get_balance())
            except Exception:  # noqa: BLE001 - unreadable means do not open
                arcus_free = None
        return lighter_avail, arcus_free

    # -- helpers --------------------------------------------------------
    def _arcus_symbol(self, asset: str) -> str:
        row = self.arcus_map.get(asset) or {}
        sym = row.get("symbol")
        if not sym:
            raise LiveNotReady(f"no Arcus market mapped for {asset}")
        return sym

    def _arcus_row(self, asset: str) -> dict:
        return self.arcus_map.get(asset) or {}

    @staticmethod
    def _floor_step(qty: float, step: float) -> float:
        """Floor qty to the venue step size, computed in Decimal. Float
        arithmetic is NOT exact here: math.floor(0.0838239.../1e-7)*1e-7
        gives 0.08382389999999999, which the Arcus client's _to_int rejects
        ('not a multiple of 1E-7') -- that killed the 2026-12-12 smoke test
        maker order (UNKNOWN, fail-closed, no order placed)."""
        if step and step > 0:
            q = Decimal(str(qty))
            s = Decimal(str(step))
            return float((q / s).to_integral_value(rounding=ROUND_FLOOR) * s)
        return qty

    @staticmethod
    def _quantize_price(price: float, tick: float, side: str) -> float:
        """Round a limit price to the tick WITHOUT crossing the spread:
        buys round down, sells round up (post-only safety). Decimal, for
        the same reason as _floor_step: float ceil/floor can land a hair
        off the tick (128.20000000000002) and the venue rejects it."""
        if tick and tick > 0:
            p = Decimal(str(price))
            t = Decimal(str(tick))
            rounding = ROUND_FLOOR if side == BUY else ROUND_CEILING
            return float((p / t).to_integral_value(rounding=rounding) * t)
        return price

    def _log(self, msg: str) -> None:
        print(f"[live] {msg}", file=sys.stderr)

    # -- venue sync -----------------------------------------------------
    def sync(self, assets: list[str] | None = None,
             venues: list[str] | None = None, force: bool = False,
             kinds: set[str] | None = None) -> None:
        """Refresh positions + open orders from the venues into
        self.positions / self._venue_open. Raises LiveNotReady on any venue
        read failure (fail-closed: callers must not act on stale state).

        Arcus account reads are ONE list call per kind for the whole
        sub-account (2026-12-15 rate-limit fix: the old per-asset loop
        spent 14 list reads per startup sync and 2 per reconcile cycle,
        which helped empty the shared IP bucket). kinds restricts the
        read to {"positions"} or {"open_orders"} when only one is
        needed."""
        now = time.time()
        if not force and now - self._last_sync < self.sync_interval_sec:
            return
        self._last_sync = now
        tracked = list(assets) if assets else list(self.arcus_map.keys())
        want = set(venues) if venues else {"arcus", "lighter_rh"}
        want_kinds = set(kinds) if kinds else {"positions", "open_orders"}
        errors: list[str] = []
        if "arcus" in want and self._arcus is not None:
            symbol_to_asset = {
                (row or {}).get("symbol"): asset
                for asset, row in self.arcus_map.items()
                if (row or {}).get("symbol")}
            if "positions" in want_kinds:
                try:
                    rows = self._arcus.get_positions()
                    for asset in self.arcus_map:
                        self.positions[("arcus", asset)] = Position(
                            "arcus", asset)
                    for row in rows:
                        asset = symbol_to_asset.get(row.get("market"))
                        if asset is None:
                            continue
                        qty = float(row["qty"]) * (
                            1 if row["side"] == "LONG" else -1)
                        avg = row.get("entry_price")
                        self.positions[("arcus", asset)] = Position(
                            "arcus", asset, qty=qty,
                            avg_price=float(avg) if avg is not None else None)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Arcus positions: {exc}")
            if "open_orders" in want_kinds:
                try:
                    rows = self._arcus.get_open_orders()
                    for k in [k for k in self._venue_open
                              if k.startswith("arcus:")]:
                        del self._venue_open[k]
                    for row in rows:
                        asset = symbol_to_asset.get(
                            row.get("market") or row.get("symbol"))
                        if asset is None:
                            continue
                        key = str(row.get("order_id")
                                  or row.get("client_id") or "")
                        if key:
                            self._venue_open[f"arcus:{asset}:{key}"] = dict(row)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Arcus open orders: {exc}")
        if "lighter_rh" in want and self._lighter is not None:
            seen: set[str] = set()
            try:
                pos_rows = (self._lighter.get_positions()
                            if "positions" in want_kinds else [])
                for row in pos_rows:
                    sym = row.get("symbol")
                    if sym is None:
                        continue
                    seen.add(sym)
                    self.positions[("lighter_rh", sym)] = Position(
                        "lighter_rh", sym, qty=float(row["qty"] or 0.0),
                        avg_price=row.get("avg_entry_price"))
                if "positions" in want_kinds:
                    for asset in tracked:
                        if asset not in seen:
                            self.positions[("lighter_rh", asset)] = Position(
                                "lighter_rh", asset)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Lighter positions: {exc}")
            try:
                if "open_orders" in want_kinds:
                    rows = self._lighter.get_open_orders()
                    for k in [k for k in self._venue_open
                              if k.startswith("lighter_rh:")]:
                        del self._venue_open[k]
                else:
                    rows = []
                for row in rows:
                    key = str(row.get("client_order_index")
                              or row.get("order_index") or "")
                    sym = row.get("symbol") or ""
                    if key:
                        self._venue_open[f"lighter_rh:{sym}:{key}"] = dict(row)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Lighter open orders: {exc}")
        if errors:
            raise LiveNotReady("venue sync failed: " + "; ".join(errors))

    def get_position(self, venue: str, asset: str) -> Position:
        """Live position (syncs first, interval-cached within a cycle)."""
        self.sync(assets=[asset], venues=[venue], kinds={"positions"})
        return self.positions.get((venue, asset), Position(venue, asset))

    def _confirm_move(self, venue: str, asset: str, side: str,
                      expect_qty: float, baseline: float,
                      timeout_sec: float = 10.0) -> tuple[bool, float | None]:
        """Poll venue positions until the signed position moved by
        ~expect_qty in `side` direction from `baseline`, or timeout.
        Returns (moved, new_avg_price). A timeout is NOT a rejection:
        the order may still exist -- the caller must mark UNKNOWN."""
        deadline = time.time() + timeout_sec
        while True:
            try:
                self.sync(assets=[asset], venues=[venue], force=True,
                          kinds={"positions"})
            except LiveNotReady:
                pass
            pos = self.positions.get((venue, asset))
            qty = pos.qty if pos is not None else 0.0
            moved = (qty - baseline) if side == BUY else (baseline - qty)
            if moved >= expect_qty * 0.99:
                avg = pos.avg_price if pos is not None else None
                return True, (float(avg) if avg is not None else None)
            if time.time() >= deadline:
                return False, None
            # 0.25s poll (was 1.0s): this confirm sits on the hedge
            # path, so its granularity was up to ~1s of fill->hedge
            # latency. Reads are position list calls, a handful per
            # hedge, hedges are rare -- inside the Lighter budget.
            time.sleep(0.25)

    # -- orders ---------------------------------------------------------
    def place_maker(self, venue: str, asset: str, side: str, qty: float,
                    price: float, now: float) -> Order:
        """Post-only Arcus maker. The maker leg is ALWAYS Arcus by design."""
        local_id = f"live-{venue}-{next(self._seq)}"
        if venue != "arcus":
            order = Order(order_id=local_id, venue=venue, asset=asset, side=side,
                          qty=qty, price=price, tif="ALO", ts=now,
                          status="REJECTED",
                          error="live maker leg is Arcus only")
            self.orders[local_id] = order
            return order
        row = self._arcus_row(asset)
        tick = float(row.get("tick_size") or 0.01)
        step = float(row.get("step_size") or 0.0001)
        q = self._floor_step(qty, step)
        p = self._quantize_price(price, tick, side)
        min_notional = float(row.get("min_order_notional") or 0)
        min_size = float(row.get("min_order_size") or 0)
        if q <= 0 or q < min_size or q * p < min_notional:
            order = Order(order_id=local_id, venue=venue, asset=asset, side=side,
                          qty=qty, price=price, tif="ALO", ts=now,
                          status="REJECTED",
                          error=f"quantized qty {q} / notional {q * p:.2f} "
                                f"below minimums (size {min_size}, "
                                f"notional {min_notional})")
            self.orders[local_id] = order
            return order
        try:
            symbol = self._arcus_symbol(asset)
            baseline = self.get_position("arcus", asset).qty
            resp = self._arcus.place_maker(symbol, side, q, p)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if ("POST_ONLY" in msg or "WOULD_CROSS" in msg
                    or "INSUFFICIENT" in msg
                    or "not a multiple of" in msg):
                # "not a multiple of" is a pre-send client-side validation
                # error: nothing reached the venue, so it is a clean
                # REJECT, not an ambiguous UNKNOWN.
                status, error = "REJECTED", msg[:200]
            else:
                status, error = "UNKNOWN", f"place failed/ambiguous: {msg[:200]}"
            order = Order(order_id=local_id, venue=venue, asset=asset, side=side,
                          qty=q, price=p, tif="ALO", ts=now, status=status,
                          error=error)
            self.orders[local_id] = order
            return order
        st = str(resp.get("status") or "").upper()
        vid = resp.get("order_id")
        key = str(vid) if vid else f"cid:{resp.get('client_id')}"
        self._refs[key] = {"venue": "arcus", "symbol": symbol, "asset": asset,
                           "order_id": vid, "client_id": resp.get("client_id"),
                           "qty": q, "side": side, "baseline_qty": baseline,
                           "placed_ts": now, "seen_open": False,
                           "gone_polls": 0, "last_wait_log_ts": 0.0}
        if st == "FILLED":
            avg = resp.get("avg_price")
            order = Order(order_id=key, venue=venue, asset=asset, side=side,
                          qty=q, price=p, tif="ALO", ts=now, status="FILLED",
                          filled_qty=float(resp.get("filled_qty") or q),
                          avg_price=float(avg) if avg is not None else None)
        elif st == "REJECTED":
            order = Order(order_id=key, venue=venue, asset=asset, side=side,
                          qty=q, price=p, tif="ALO", ts=now, status="REJECTED",
                          error=str(resp.get("error") or "rejected")[:200])
        else:
            order = Order(order_id=key, venue=venue, asset=asset, side=side,
                          qty=q, price=p, tif="ALO", ts=now, status="NEW")
        self.orders[order.order_id] = order
        return order

    def _taker(self, venue: str, asset: str, side: str, qty: float,
               worst: float, now: float, reduce_only: bool = False) -> Order:
        """Place a taker order and confirm the fill from positions.
        Never re-sends: a placement error or a confirm timeout is UNKNOWN."""
        local_id = f"live-{venue}-{next(self._seq)}"
        resp: dict = {}
        resp_avg: float | None = None
        try:
            if venue == "arcus":
                row = self._arcus_row(asset)
                step = float(row.get("step_size") or 0.0001)
                q = self._floor_step(qty, step)
                if q <= 0:
                    raise ValueError(f"quantized qty {q} <= 0")
                symbol = self._arcus_symbol(asset)
                baseline = self.get_position("arcus", asset).qty
                resp = self._arcus.place_market(symbol, side, q,
                                                reduce_only=reduce_only)
                if str(resp.get("status") or "").upper() == "REJECTED":
                    order = Order(order_id=local_id, venue=venue, asset=asset,
                                  side=side, qty=q, price=worst, tif="IOC",
                                  ts=now, status="REJECTED",
                                  error=str(resp.get("error") or "rejected")[:200])
                    self.orders[local_id] = order
                    return order
                if resp.get("avg_price") is not None:
                    resp_avg = float(resp["avg_price"])
            elif venue == "lighter_rh":
                row = self.lighter_map.get(asset) or {}
                # The raw map from resolve_lighter_ids uses
                # "supported_size_decimals"; the executor used to read
                # "size_decimals" (the client's config naming) and got 0,
                # so every Lighter hedge quantized to 0.0 and was rejected
                # -- that killed the 2026-12-12 smoke test after a good
                # Arcus maker fill. Accept both namings.
                size_dec = int(row.get("size_decimals")
                               or row.get("supported_size_decimals") or 0)
                # Decimal floor: float floor can land a hair below the step
                # (same trap as the Arcus _floor_step fix).
                q = float((Decimal(str(qty)) * (10 ** size_dec))
                          .to_integral_value(rounding=ROUND_FLOOR)
                          / (10 ** size_dec))
                min_notional = float(
                    self.config.get("risk", {}).get("min_order_notional_usd", 5.0))
                if q <= 0 or q * worst < min_notional:
                    order = Order(order_id=local_id, venue=venue, asset=asset,
                                  side=side, qty=qty, price=worst, tif="IOC",
                                  ts=now, status="REJECTED",
                                  error=f"quantized qty {q} / notional "
                                        f"{q * worst:.2f} below minimum "
                                        f"${min_notional:.2f}")
                    self.orders[local_id] = order
                    return order
                baseline = self.get_position("lighter_rh", asset).qty
                idx = self._lighter.next_client_order_index()
                resp = self._lighter.place_market(
                    asset, side, q, worst, reduce_only=reduce_only,
                    client_order_index=idx)
                local_id = f"live-lighter-{idx}"
                self._refs[local_id] = {"venue": "lighter_rh", "asset": asset,
                                        "client_order_index": idx, "qty": q,
                                        "side": side, "baseline_qty": baseline,
                                        "resp": resp}
            else:
                order = Order(order_id=local_id, venue=venue, asset=asset,
                              side=side, qty=qty, price=worst, tif="IOC",
                              ts=now, status="REJECTED",
                              error=f"unknown taker venue {venue}")
                self.orders[local_id] = order
                return order
        except Exception as exc:  # noqa: BLE001
            order = Order(order_id=local_id, venue=venue, asset=asset,
                          side=side, qty=qty, price=worst, tif="IOC", ts=now,
                          status="UNKNOWN",
                          error=f"taker place failed/ambiguous: {str(exc)[:200]}")
            self.orders[local_id] = order
            return order
        moved, avg = self._confirm_move(venue, asset, side, q, baseline)
        if not moved:
            order = Order(order_id=local_id, venue=venue, asset=asset,
                          side=side, qty=q, price=worst, tif="IOC", ts=now,
                          status="UNKNOWN",
                          error="taker fill not confirmed from positions "
                                "within 10s -- never re-sent")
            self.orders[local_id] = order
            return order
        # avg (from _confirm_move) is the position's average ENTRY
        # price after the move. That prices this fill ONLY when the
        # order opened the position from flat. On a close (or an add)
        # it is the remaining/blended position's entry price, NOT the
        # fill price -- booking it as such made CRCL-3's journal net
        # -1.359 USD on 2026-12-14 (one of two tranches closed; the
        # surviving tranche's 45.61 entry was recorded as the close
        # price; the real close was ~45.01). Prefer the venue's own
        # fill price; when none is reported and the position did not
        # start flat, the fill price is unknown (None) and settle
        # records net None -- never a substitute price.
        if venue == "lighter_rh":
            fill_avg = self._lighter.get_order_fill_avg(idx)
            if fill_avg is not None:
                avg = fill_avg
            elif baseline != 0:
                avg = None
        elif resp_avg is not None:
            avg = resp_avg
        elif baseline != 0:
            avg = None
        order = Order(order_id=local_id, venue=venue, asset=asset, side=side,
                      qty=q, price=worst, tif="IOC", ts=now, status="FILLED",
                      filled_qty=q,
                      avg_price=avg)
        self.orders[local_id] = order
        return order

    def place_taker(self, venue: str, asset: str, side: str, qty: float,
                    view, now: float, worst_bps: float = 2.0) -> Order:
        """IOC taker at VWAP, bounded by worst_bps of slippage vs the
        touch. For Arcus the venue-side bound is the client's 5% mark
        band; the worst price is enforced on Lighter (SDK market order)
        and recorded for both."""
        fn = view.arcus_vwap if venue == "arcus" else view.lighter_vwap
        fill_px = fn(asset, side, qty)
        if fill_px is None:
            order = Order(order_id=f"live-{venue}-{next(self._seq)}",
                          venue=venue, asset=asset, side=side, qty=qty,
                          price=0.0, tif="IOC", ts=now, status="REJECTED",
                          error="insufficient depth for taker fill")
            self.orders[order.order_id] = order
            return order
        worst = (fill_px * (1 + worst_bps / 10_000) if side == BUY
                 else fill_px * (1 - worst_bps / 10_000))
        return self._taker(venue, asset, side, qty, worst, now)

    def _order_age_sec(self, order: Order, ref: dict,
                       now: float | None = None) -> float:
        placed = ref.get("placed_ts") or order.ts or 0.0
        if not placed:
            return float("inf")
        return (time.time() if now is None else now) - float(placed)

    def cancel(self, order_id: str) -> bool:
        """True ONLY when the venue confirmed the cancel (or the order is
        already terminal). ORDER_NOT_FOUND is NOT confirmation: a young
        order may simply not be indexed yet while it is in fact resting
        (2026-12-15 NVDA-1/AMD-3) -- marking it CANCELLED and placing a
        replacement is how a double order / naked leg happens. Callers
        must treat False as 'may still rest': no reprice, no taker
        fallback, no ABORTED; wait for poll_maker_fills to resolve it
        (seen -> gone confirm -> fills -> FILLED/UNKNOWN)."""
        order = self.orders.get(order_id)
        ref = self._refs.get(order_id, {})
        venue = (order.venue if order is not None else ref.get("venue"))
        if order is not None and order.status in ("CANCELLED", "FILLED",
                                                  "REJECTED"):
            return True  # terminal: nothing rests under this id
        if venue == "arcus":
            symbol = ref.get("symbol")
            if not symbol and order is not None:
                try:
                    symbol = self._arcus_symbol(order.asset)
                except LiveNotReady:
                    return False
            vid = ref.get("order_id") or (
                None if str(order_id).startswith("cid:") else order_id)
            if vid is None:
                return False
            try:
                ok = self._arcus.cancel_order(symbol, vid)
            except Exception as exc:  # noqa: BLE001
                self._log(f"cancel {order_id} unconfirmed: {exc}")
                return False
            if ok:
                if order is not None:
                    order.status = "CANCELLED"
                return True
            age = self._order_age_sec(order, ref) if order else -1.0
            self._log(f"cancel {order_id} unconfirmed (ORDER_NOT_FOUND or "
                      f"refused, age {age:.0f}s) -- order may still rest, "
                      f"NOT marked CANCELLED")
            return False
        if venue == "lighter_rh":
            # Lighter orders in this design are IOC takers; nothing rests.
            if order is not None:
                order.status = "CANCELLED"
            return True
        return False

    def _fills_for_order(self, order: Order,
                         ref: dict) -> tuple[float, float | None] | None:
        """(filled_qty, vwap_price) from Arcus /v1/fills for this order,
        (0.0, None) when fills were read and none match, or None when
        the fills read itself failed (caller must not judge UNKNOWN on
        a failed read -- wait and retry next poll)."""
        get_fills = getattr(self._arcus, "get_fills", None)
        if get_fills is None:
            return 0.0, None
        try:
            rows = get_fills()
        except Exception as exc:  # noqa: BLE001
            self._log(f"fills check for {order.order_id} failed: {exc}")
            return None
        want_ids = {str(order.order_id)}
        if ref.get("order_id"):
            want_ids.add(str(ref["order_id"]))
        want_cids = {str(ref["client_id"])} if ref.get("client_id") else set()
        qty = 0.0
        notional = 0.0
        for row in rows or []:
            oid = str(row.get("order_id") or row.get("orderId") or "")
            cid = str(row.get("client_id") or row.get("clientId") or "")
            if oid not in want_ids and cid not in want_cids:
                continue
            size = float(row.get("size") or 0.0)
            price = row.get("price")
            qty += size
            if price is not None:
                notional += size * float(price)
        if qty <= 0:
            return 0.0, None
        return qty, (notional / qty if notional > 0 else None)

    def poll_maker_fills(self, view) -> list[Order]:
        """Check resting Arcus maker orders against VENUE state (the book
        view is only used by the dry-run simulator, not here).

        Index-lag guards (2026-12-15 NVDA-1/AMD-3: orders absent from
        openOrders ~1s after placement were judged UNKNOWN+HALT, then
        filled minutes later as naked legs):
          - never seen in openOrders and younger than the grace (90s):
            stay NEW (position is still checked every poll, so a fill
            during the grace is caught immediately);
          - seen open, then gone with no position change: need
            maker_gone_confirm_polls consecutive gone polls;
          - before UNKNOWN is judged, /v1/fills is checked by orderId:
            a matching fill means FILLED (qty/avg from fills), a failed
            fills read means wait, only a clean no-fill read judges
            UNKNOWN."""
        filled: list[Order] = []
        resting = [o for o in list(self.orders.values())
                   if o.status == "NEW" and o.venue == "arcus"]
        if not resting:
            return filled
        assets = sorted({o.asset for o in resting})
        try:
            # Open orders first (one list read); positions are read only
            # when an order actually left the book, halving the account
            # read rate while a maker rests (2026-12-15 rate-limit fix).
            self.sync(assets=assets, venues=["arcus"], force=True,
                      kinds={"open_orders"})
        except LiveNotReady as exc:
            self._log(f"poll_maker_fills sync failed: {exc}")
            return filled
        open_keys: set[str] = set()
        for k, row in self._venue_open.items():
            if k.startswith("arcus:"):
                open_keys.add(k.rsplit(":", 1)[-1])
                if row.get("clientId"):
                    open_keys.add(str(row["clientId"]))
                if row.get("client_id"):
                    open_keys.add(str(row["client_id"]))

        def _still_open(order: Order) -> bool:
            ref = self._refs.get(order.order_id, {})
            return (order.order_id in open_keys
                    or str(ref.get("client_id") or "") in open_keys)

        gone = [o for o in resting if not _still_open(o)]
        if gone:
            try:
                self.sync(assets=assets, venues=["arcus"], force=True,
                          kinds={"positions"})
            except LiveNotReady as exc:
                self._log(f"poll_maker_fills position sync failed: {exc}")
                return filled
        now = time.time()
        for order in resting:
            ref = self._refs.setdefault(order.order_id, {})
            pos = self.positions.get(("arcus", order.asset))
            base = float(ref.get("baseline_qty") or 0.0)
            cur = pos.qty if pos is not None else 0.0
            moved = (cur - base) if order.side == BUY else (base - cur)
            if _still_open(order):
                ref["seen_open"] = True
                ref["gone_polls"] = 0
                if moved > 0:
                    order.filled_qty = min(moved, order.qty)
                continue
            if moved > 0:
                # Position moved: filled (possibly before the order was
                # ever indexed). Fills, when readable, price it exactly;
                # otherwise a resting limit fills at its limit price
                # (the position average is a blend and is gone entirely
                # once a close flattens the position).
                order.filled_qty = min(moved, order.qty)
                order.avg_price = order.price
                fills = self._fills_for_order(order, ref)
                if fills is not None and fills[0] > 0:
                    order.filled_qty = min(fills[0], order.qty)
                    if fills[1] is not None:
                        order.avg_price = fills[1]
                order.status = "FILLED"
                filled.append(order)
                continue
            age = self._order_age_sec(order, ref, now)
            if not ref.get("seen_open") and age < self.maker_index_grace_sec:
                if now - float(ref.get("last_wait_log_ts") or 0.0) >= 15.0:
                    ref["last_wait_log_ts"] = now
                    self._log(f"{order.order_id} not in openOrders yet "
                              f"(age {age:.0f}s < grace "
                              f"{self.maker_index_grace_sec:.0f}s) -- "
                              f"index lag assumed, staying NEW")
                continue
            if ref.get("seen_open"):
                ref["gone_polls"] = int(ref.get("gone_polls") or 0) + 1
                if ref["gone_polls"] < self.maker_gone_confirm_polls:
                    self._log(f"{order.order_id} gone from openOrders, no "
                              f"fill (confirm {ref['gone_polls']}/"
                              f"{self.maker_gone_confirm_polls}) -- waiting")
                    continue
            fills = self._fills_for_order(order, ref)
            if fills is None:
                continue  # fills unreadable: never judge UNKNOWN blind
            if fills[0] > 0:
                order.filled_qty = min(fills[0], order.qty)
                order.avg_price = fills[1] if fills[1] is not None \
                    else order.price
                order.status = "FILLED"
                self._log(f"{order.order_id} FILLED per /v1/fills "
                          f"({order.filled_qty} @ {order.avg_price}) "
                          f"despite no position change seen")
                filled.append(order)
                continue
            order.status = "UNKNOWN"
            order.error = ("maker order left the book with no position "
                           "change and no fill in /v1/fills after index "
                           "grace + gone confirmation -- outcome unknown, "
                           "never re-sent")
            self._log(f"{order.order_id} UNKNOWN: left book, no fill "
                      f"(age {age:.0f}s, seen_open="
                      f"{bool(ref.get('seen_open'))})")
        return filled

    def market_close(self, venue: str, asset: str, qty: float, view,
                     now: float) -> Order:
        """Reduce-only taker close, capped at the actual position size.
        Never flips a position."""
        try:
            pos = self.get_position(venue, asset)
        except LiveNotReady as exc:
            order = Order(order_id=f"live-{venue}-{next(self._seq)}",
                          venue=venue, asset=asset,
                          side=BUY if qty < 0 else SELL, qty=0.0, price=0.0,
                          tif="IOC", ts=now, status="UNKNOWN",
                          error=f"position read failed: {exc}")
            self.orders[order.order_id] = order
            return order
        close_qty = min(abs(pos.qty), qty)
        if close_qty <= 0:
            order = Order(order_id=f"live-{venue}-{next(self._seq)}",
                          venue=venue, asset=asset,
                          side=BUY if pos.qty < 0 else SELL, qty=0.0, price=0.0,
                          tif="IOC", ts=now, status="REJECTED",
                          error="no position to close")
            self.orders[order.order_id] = order
            return order
        side = SELL if pos.qty > 0 else BUY
        fn = view.arcus_vwap if venue == "arcus" else view.lighter_vwap
        fill_px = fn(asset, side, close_qty)
        if fill_px is None:
            order = Order(order_id=f"live-{venue}-{next(self._seq)}",
                          venue=venue, asset=asset, side=side, qty=close_qty,
                          price=0.0, tif="IOC", ts=now, status="REJECTED",
                          error="insufficient depth for taker close")
            self.orders[order.order_id] = order
            return order
        worst = (fill_px * (1 + 2.0 / 10_000) if side == BUY
                 else fill_px * (1 - 2.0 / 10_000))
        return self._taker(venue, asset, side, close_qty, worst, now,
                           reduce_only=True)


class PairManager:
    """Pair lifecycle: maker entry -> hedge -> hold -> maker exit -> close.

    Exit design (deliberate, documented): the exit closes the Arcus leg FIRST
    with a maker limit, then the Lighter hedge with a taker order once Arcus
    is flat. The pair stays hedged while the exit maker rests; closing the
    taker leg first would leave the Arcus leg naked during the wait, and a
    stock's outright move dwarfs the ~1 bp expected profit. If the exit
    maker does not fill inside its window it falls back to taker. The
    RESCUE path (orphan leg) is different: market-close RH first, then
    Arcus, exactly as specified -- both legs are taker there, so there is
    no wait and no naked exposure.
    """

    def __init__(self, executor, cfg: dict, risk=None, on_event=None,
                 id_seed: dict[str, int] | None = None) -> None:
        self.ex = executor
        self.cfg = cfg
        self.risk = risk
        self.on_event = on_event or (lambda msg: None)
        self.pairs: dict[str, Pair] = {}
        self._pair_seq: dict[str, itertools.count] = defaultdict(
            lambda: itertools.count(1))
        # Collision-proof IDs (2026-12-12 CRCL-1 overwrite): seed each
        # asset's counter past the highest suffix already in the journal,
        # so a pair ID is never reused across restarts.
        for asset, start in (id_seed or {}).items():
            self._pair_seq[asset] = itertools.count(int(start) + 1)
        # pair_id -> first ts a cancel went unconfirmed. While a cancel
        # is unconfirmed the maker may still rest/fill, so the pair
        # waits (no reprice / taker fallback / ABORTED); only a cancel
        # unconfirmed for >120s escalates to NEEDS_REVIEW + HALT.
        self._cancel_wait_since: dict[str, float] = {}

    def _emit(self, msg: str) -> None:
        self.on_event(msg)

    def _touch_price(self, view, asset: str, side: str) -> float | None:
        """Post-only price at the touch: buy joins the best bid, sell joins
        the best ask. Never crosses the spread (ALO would reject it)."""
        if side == BUY:
            return view.arcus_bid(asset)
        return view.arcus_ask(asset)

    def _arcus_tick(self, asset: str) -> Decimal | None:
        """Venue tick for maker pricing, from market metadata plumbed
        through cfg["arcus_tick_sizes"] by bot.py (resolve_arcus_symbols
        tickSize). None (dry-run/replay without metadata) keeps the
        legacy unquantized formula."""
        raw = (self.cfg.get("arcus_tick_sizes") or {}).get(asset)
        if raw is None:
            return None
        try:
            tick = Decimal(str(raw))
        except Exception:  # noqa: BLE001
            return None
        return tick if tick > 0 else None

    def _maker_price(self, view, asset: str, side: str) -> float | None:
        """Aggressive maker price (Captain's fill-speed fix, 2026-12-13):
        the most aggressive price that does NOT cross the spread -- just
        inside the opposite side's best price -- but never more than
        maker_aggress_bps (default 0.75) away from the passive touch, so
        the give-up vs the old passive placement is at most ~1 bp. Our
        Arcus maker fills took 24-71s and the edge decayed 1-3 bps
        (AMD-1: signal 10.57 -> locked spread 7.5; the exit maker sat
        5 min unfilled, then taker fallback). A price nearer the touch
        fills in seconds instead. Falls back to the passive touch when
        the spread is too narrow for the offset or a side is missing.

        Tick-aware clamp (2026-12-15 POST_ONLY_WOULD_CROSS fix): the
        raw candidate can sit inside a narrow spread yet tick-quantize
        onto the passive touch (AMD bid 414.32 / ask 414.36: sell
        candidate 414.351 ceils to the 414.36 ask; buy candidate
        414.329 floors to the 414.32 bid). Joining the touch leaves
        zero buffer -- a one-tick move during placement latency makes
        the post-only order cross and the venue rejects it (AMD-13,
        CRCL-7). So with a known tick, pick the most aggressive TICK
        price that stays strictly inside the spread: BUY at most
        ask - 1 tick, SELL at least bid + 1 tick, still bounded by
        maker_aggress_bps from the passive touch. A one-tick spread
        has no interior tick, so join the passive touch (bid for BUY,
        ask for SELL); _place_maker retries one tick more passive if
        the market moves into it anyway. Wide spreads quantize to the
        same sent price as before."""
        bid = view.arcus_bid(asset)
        ask = view.arcus_ask(asset)
        if bid is None or ask is None:
            return None
        a = float(self.cfg.get("maker_aggress_bps", 0.75)) / 10_000.0
        tick = self._arcus_tick(asset)
        if tick is None:
            if side == BUY:
                # min() takes the less aggressive of the two bounds: just
                # inside the ask, or at most maker_aggress_bps above bid.
                cand = min(ask * (1 - a), bid * (1 + a))
                return cand if cand > bid else bid
            cand = max(bid * (1 + a), ask * (1 - a))
            return cand if cand < ask else ask
        bid_d, ask_d = Decimal(str(bid)), Decimal(str(ask))
        a_d = Decimal(str(a))
        if side == BUY:
            # Highest tick price that is <= ask - tick (never crosses,
            # one tick of buffer) and <= bid + aggress bound.
            cap = min(ask_d - tick, bid_d * (1 + a_d))
            price = (cap / tick).to_integral_value(
                rounding=ROUND_FLOOR) * tick
            return float(price) if price >= bid_d else float(bid_d)
        # Lowest tick price that is >= bid + tick and >= ask - aggress.
        floor = max(bid_d + tick, ask_d * (1 - a_d))
        price = (floor / tick).to_integral_value(
            rounding=ROUND_CEILING) * tick
        return float(price) if price <= ask_d else float(ask_d)

    def _place_maker(self, pair: Pair, asset: str, side: str, qty: float,
                     price: float, now: float) -> Order:
        """Place the Arcus maker leg, retrying a POST_ONLY_WOULD_CROSS
        rejection one tick more passive (max 2 retries).

        Even a correctly clamped price can cross by arrival: the book
        is up to ~5s cached and placement adds latency, so a one-tick
        move into our price makes the venue reject it (AMD-13: sell
        joined the 415.85 ask, bid reached it before arrival). The
        rejection is clean (nothing rested, no fill), so stepping one
        tick away from the cross and re-sending is safe; any other
        rejection / UNKNOWN is returned untouched, fail-closed."""
        order = self.ex.place_maker("arcus", asset, side, qty, price, now)
        tick = self._arcus_tick(asset)
        retries = 0
        while (order.status == "REJECTED" and tick is not None
               and retries < 2
               and ("POST_ONLY" in (order.error or "")
                    or "WOULD_CROSS" in (order.error or ""))):
            retries += 1
            step = float(tick) if side == SELL else -float(tick)
            price = float(Decimal(str(price)) + Decimal(str(step)))
            pair.log(f"maker {side} rejected POST_ONLY_WOULD_CROSS; "
                     f"retry {retries}/2 one tick more passive @ {price}")
            order = self.ex.place_maker("arcus", asset, side, qty,
                                        price, now)
        return order

    def open_pair(self, asset: str, direction: str, route: str, view,
                  now: float, entry_basis_bps: float, tranche: int = 1,
                  exit_level_bps: float | None = None,
                  notional_usd: float | None = None) -> Pair | None:
        """Start a pair: place the Arcus maker leg. The Lighter hedge is
        sent only after the maker leg actually fills (see on_tick)."""
        notional = (notional_usd if notional_usd is not None
                    else float(self.cfg.get("per_tranche_notional_usd",
                                           self.cfg.get("per_leg_notional_usd",
                                                        20.0))))
        qty = notional / view.mid_price(asset)
        maker_side = BUY if direction == "SHORT" else SELL
        price = self._maker_price(view, asset, maker_side)
        if price is None:
            self._emit(f"{asset} open aborted: no Arcus touch price")
            return None
        pair = Pair(pair_id=f"{asset}-{next(self._pair_seq[asset])}", asset=asset,
                    direction=direction, route=route, qty=qty,
                    tranche=tranche, exit_level_bps=exit_level_bps,
                    entry_basis_bps=entry_basis_bps, opened_ts=now,
                    maker_placed_ts=now)
        if route == "taker":
            # Taker route: both legs immediate. Maker window does not apply.
            arcus_fill = self.ex.place_taker("arcus", asset, maker_side, qty,
                                             view, now)
            if arcus_fill.status != "FILLED":
                pair.status = "ABORTED"
                pair.log(f"Arcus taker entry rejected: {arcus_fill.error}")
                self.pairs[pair.pair_id] = pair
                return pair
            pair.legs["arcus"] = {"side": maker_side, "qty": qty,
                                  "avg_price": arcus_fill.avg_price}
            return self._hedge(pair, view, now)
        order = self._place_maker(pair, asset, maker_side, qty, price, now)
        pair.maker_order_id = order.order_id
        pair.log(f"maker {maker_side} {qty:.4f} @ {order.price} "
                 f"({order.order_id})")
        self.pairs[pair.pair_id] = pair
        return pair

    def _hedge(self, pair: Pair, view, now: float,
               actual_override: float | None = None) -> Pair:
        """Send the Lighter hedge, sized by the maker leg's ACTUAL position
        (pair 009 lesson). Zero actual position -> abort, no hedge is sent.
        Partial fill -> hedge only the actual qty. With the ladder, the
        Arcus position also holds earlier tranches on the same asset:
        subtract the Arcus legs already covered by other open pairs, so
        this tranche hedges only its own new fill.

        actual_override: the venue-reported filled qty of THIS maker
        order from the WS userFills push (remainingSize==0, matched by
        orderId/clientId). That is the execution report itself, so it
        sizes the hedge without the extra REST position re-read (the
        re-read was ~0.1-0.4s of the fill->hedge latency). It is
        tranche-specific by construction, so no covered subtraction.
        REST reconcile still verifies legs vs venue positions on the
        next cycle and halts on mismatch."""
        maker_side = BUY if pair.direction == "SHORT" else SELL
        if actual_override is not None:
            actual = min(float(actual_override), pair.qty)
            if actual <= 0:
                pair.status = "ABORTED"
                pair.log("hedge aborted: WS fill qty is 0")
                return pair
        else:
            pos = self.ex.get_position("arcus", pair.asset)
            actual_total = pos.qty if maker_side == BUY else -pos.qty
            covered = 0.0
            for other in self.pairs.values():
                if (other is not pair and other.asset == pair.asset
                        and other.status in ("OPEN", "CLOSING_MAKER",
                                             "OPENING_MAKER")
                        and "arcus" in other.legs
                        and other.legs["arcus"]["side"] == maker_side):
                    covered += other.legs["arcus"]["qty"]
            actual = actual_total - covered
            if actual <= 0:
                pair.status = "ABORTED"
                pair.log(f"hedge aborted: Arcus actual position is {pos.qty} "
                         f"({covered:.4f} already covered by other tranches)")
                return pair
        hedge_qty = min(actual, pair.qty)
        if hedge_qty < pair.qty:
            pair.log(f"maker filled only {actual:.4f} of {pair.qty:.4f}; "
                     f"hedging the actual qty")
            pair.qty = hedge_qty
        hedge_side = SELL if pair.direction == "SHORT" else BUY
        fill = self.ex.place_taker("lighter_rh", pair.asset, hedge_side,
                                   hedge_qty, view, now)
        pair.hedge_order_id = fill.order_id
        if fill.status != "FILLED":
            pair.status = "ORPHAN"
            pair.log(f"Lighter hedge REJECTED ({fill.error}); Arcus leg is "
                     f"orphaned, rescuing now")
            return self._rescue_pair(pair, view, now)
        # Record the EXECUTED qty, not the requested hedge_qty: the venue
        # floors the order to its size step (CRCL 2026-12-12: requested
        # 2.2550329, executed 2.255). Recording the request made
        # reconcile() trip on 0.0000329 dust and halt the bot for 10.5h.
        leg_qty = fill.filled_qty if fill.filled_qty > 0 else hedge_qty
        pair.legs["lighter_rh"] = {"side": hedge_side, "qty": leg_qty,
                                   "avg_price": fill.avg_price}
        pair.status = "OPEN"
        pair.log(f"hedged {hedge_side} {hedge_qty:.4f} Lighter @ "
                 f"{fill.avg_price}; pair OPEN")
        return pair

    def on_tick(self, view, now: float, taker_ok, entry_ok=None) -> None:
        """Advance every non-terminal pair one cycle.

        taker_ok(pair) -> bool: whether the CURRENT sample for the pair's
        asset still clears the taker threshold, for the maker->taker
        fallback decision.
        entry_ok(pair) -> bool (optional): whether the CURRENT sample
        still clears the ENTRY gate for the pair's tranche/direction.
        Checked before a maker reprice: if the market moved so the
        locked spread would fall below the gate, the entry is aborted,
        not chased. None = no gate check (legacy callers, e.g. replay).
        """
        filled = self.ex.poll_maker_fills(view)
        filled_ids = {o.order_id for o in filled}
        for pair in list(self.pairs.values()):
            if pair.status == "OPENING_MAKER":
                self._tick_opening(pair, view, now, filled_ids, taker_ok,
                                   entry_ok)
            elif pair.status == "CLOSING_MAKER":
                self._tick_closing(pair, view, now, filled_ids)

    def advance_ws_fills(self, view, now: float) -> int:
        """Fast path: apply queued Arcus WS events and advance any pair
        whose maker order just went terminal -- hedge/close NOW, not
        at the next main cycle. Returns pairs advanced.

        Only terminal maker outcomes are acted on (FILLED -> hedge or
        Lighter close; CANCELLED/REJECTED -> the same branches the
        cycle tick takes). Resting-order logic (reprice, window,
        entry gate) stays on the cycle tick with a fresh sample:
        taker_ok/entry_ok are never consulted here, so a stale view
        cannot abort or chase an entry. The view only prices the
        Lighter taker leg (caller passes a fresh single-asset book).
        REST poll_maker_fills on the cycle remains the fallback if a
        push is ever missed."""
        apply_events = getattr(self.ex, "apply_ws_events", None)
        if apply_events is None:
            return 0
        terminal = apply_events()
        if not terminal:
            return 0
        terminal_ids = {o.order_id for o in terminal}
        advanced = 0
        for pair in list(self.pairs.values()):
            if pair.maker_order_id not in terminal_ids:
                continue
            order = self.ex.orders.get(pair.maker_order_id)
            if order is None:
                continue
            if pair.status == "OPENING_MAKER":
                if order.status == "FILLED":
                    pair.legs["arcus"] = {"side": order.side,
                                          "qty": order.filled_qty,
                                          "avg_price": order.avg_price}
                    ref = getattr(self.ex, "_refs", {}).get(
                        order.order_id, {})
                    created_us = ref.get("ws_last_fill_created_us")
                    latency = (f", fill->hedge "
                               f"{(now - created_us / 1e6) * 1000:.0f}ms"
                               if created_us else "")
                    pair.log(f"maker filled {order.filled_qty:.4f} @ "
                             f"{order.avg_price} (WS push{latency})")
                    self._hedge(pair, view, now,
                                actual_override=order.filled_qty)
                else:
                    self._tick_opening(pair, view, now, set(),
                                       lambda p: False, None)
                advanced += 1
            elif pair.status == "CLOSING_MAKER":
                self._tick_closing(pair, view, now, terminal_ids)
                advanced += 1
        return advanced

    def _cancel_confirmed(self, pair: Pair, now: float,
                          context: str) -> bool:
        """Cancel the pair's maker; True only on venue confirmation.

        Unconfirmed (ORDER_NOT_FOUND on a possibly-unindexed young
        order, network error, refusal): the order may still rest and
        fill, so the caller must NOT reprice, NOT taker-fallback and
        NOT mark ABORTED -- it waits for the next tick, where
        poll_maker_fills resolves the order (indexed again / FILLED /
        UNKNOWN after grace+gone-confirm+fills). A cancel still
        unconfirmed after 120s escalates fail-closed:
        NEEDS_REVIEW + HALT (returns False; pair is terminal)."""
        if self.ex.cancel(pair.maker_order_id):
            self._cancel_wait_since.pop(pair.pair_id, None)
            return True
        since = self._cancel_wait_since.setdefault(pair.pair_id, now)
        if now - since >= 120.0:
            pair.status = "NEEDS_REVIEW"
            pair.log(f"cancel unconfirmed for {now - since:.0f}s "
                     f"({context}) -- maker may still rest; fail-closed")
            self._halt(f"cancel unconfirmed >120s ({pair.pair_id})")
        elif since == now:
            pair.log(f"cancel unconfirmed ({context}); maker may still "
                     f"rest -- waiting, no replacement order")
        return False

    def _tick_opening(self, pair: Pair, view, now: float, filled_ids: set,
                      taker_ok, entry_ok=None) -> None:
        order = self.ex.orders.get(pair.maker_order_id)
        if order is None:
            pair.status = "ABORTED"
            pair.log("maker order vanished (unknown state) -- fail-closed")
            self._halt("maker order vanished")
            return
        if order.order_id in filled_ids or order.status == "FILLED":
            pair.legs["arcus"] = {"side": order.side, "qty": order.filled_qty,
                                  "avg_price": order.avg_price}
            pair.log(f"maker filled {order.filled_qty:.4f} @ {order.avg_price}")
            self._hedge(pair, view, now)
            return
        if order.status == "REJECTED":
            pair.status = "ABORTED"
            pair.log(f"maker rejected ({order.error}); pair aborted, no hedge")
            return
        if order.status == "UNKNOWN":
            pair.status = "NEEDS_REVIEW"
            pair.log("maker outcome UNKNOWN -- never re-sent; fail-closed")
            self._halt("maker order outcome unknown")
            return
        if order.status == "CANCELLED":
            pair.status = "ABORTED"
            pair.log("maker cancelled (confirmed); pair aborted, no hedge")
            return
        # Still resting: reprice on schedule, or fall back / abort on window.
        # The window is measured from the ORIGINAL open (opened_ts), not
        # from the last reprice: a reprice resets maker_placed_ts, so
        # measuring the window from it would let the order sit stale for
        # a full window AFTER the reprice cap is exhausted (and, with a
        # high cap, chase the market indefinitely). With the window from
        # opened_ts the entry lasts at most maker_window_sec total, and
        # max_maker_reprices = window / reprice interval covers it exactly.
        if now - pair.opened_ts >= self.cfg["maker_window_sec"]:
            if not self._cancel_confirmed(pair, now, "maker window expiry"):
                return
            if taker_ok(pair):
                pair.log("maker window expired; signal still clears taker "
                         "threshold -> taker fallback")
                pair.route = "taker"
                maker_side = BUY if pair.direction == "SHORT" else SELL
                fill = self.ex.place_taker("arcus", pair.asset, maker_side,
                                           pair.qty, view, now)
                if fill.status != "FILLED":
                    pair.status = "ABORTED"
                    pair.log(f"taker fallback rejected: {fill.error}")
                    return
                pair.legs["arcus"] = {"side": maker_side, "qty": pair.qty,
                                      "avg_price": fill.avg_price}
                self._hedge(pair, view, now)
            else:
                pair.status = "ABORTED"
                pair.log("maker window expired; signal no longer clears taker "
                         "threshold -> aborted, no chase")
            return
        if (now - pair.maker_placed_ts >= self.cfg["maker_reprice_sec"]
                and pair.reprices < self.cfg["max_maker_reprices"]):
            # Entry gate re-check (2026-12-14, entry fill-speed): never
            # chase a collapsing spread. If the current sample no longer
            # clears the entry gate for this tranche/direction, abort
            # instead of repricing to a worse spread.
            if entry_ok is not None and not entry_ok(pair):
                if not self._cancel_confirmed(pair, now,
                                              "entry gate abort"):
                    return
                pair.status = "ABORTED"
                pair.log("entry gate no longer clears; aborting, no chase")
                return
            maker_side = BUY if pair.direction == "SHORT" else SELL
            new_price = self._maker_price(view, pair.asset, maker_side)
            if new_price is not None and new_price != order.price:
                if not self._cancel_confirmed(pair, now, "reprice"):
                    return
                new_order = self._place_maker(pair, pair.asset, maker_side,
                                              pair.qty, new_price, now)
                pair.maker_order_id = new_order.order_id
                pair.maker_placed_ts = now
                pair.reprices += 1
                pair.log(f"repriced maker to {new_order.price} "
                         f"({pair.reprices}/{self.cfg['max_maker_reprices']})")

    def _tick_closing(self, pair: Pair, view, now: float, filled_ids: set) -> None:
        order = self.ex.orders.get(pair.maker_order_id)
        if order is None or order.status == "UNKNOWN":
            pair.status = "NEEDS_REVIEW"
            pair.log("exit maker outcome UNKNOWN -- fail-closed")
            self._halt("exit maker order outcome unknown")
            return
        if order.order_id in filled_ids or order.status == "FILLED":
            pair.legs["arcus"] = {"side": order.side,
                                  "qty": order.filled_qty,
                                  "avg_price": order.avg_price}
            pair.log(f"exit maker filled {order.filled_qty:.4f} @ "
                     f"{order.avg_price}")
            self._close_lighter(pair, view, now)
            return
        if order.status == "REJECTED":
            pair.log("exit maker rejected; falling back to taker close")
            self._close_arcus_taker(pair, view, now)
            return
        if order.status == "CANCELLED":
            pair.log("exit maker cancelled (confirmed); taker close")
            self._close_arcus_taker(pair, view, now)
            return
        if now - pair.maker_placed_ts >= self.cfg["maker_window_sec"]:
            if not self._cancel_confirmed(pair, now,
                                          "exit maker window expiry"):
                return
            pair.log("exit maker window expired; taker fallback")
            self._close_arcus_taker(pair, view, now)

    def request_close(self, pair: Pair, view, now: float, reason: str) -> None:
        """Start the exit: Arcus maker close first (pair stays hedged while
        it rests), Lighter taker after Arcus is flat."""
        if pair.status != "OPEN":
            return
        pair.status = "CLOSING_MAKER"
        pair.close_reason = reason
        arcus_leg = pair.legs.get("arcus", {})
        close_side = SELL if arcus_leg.get("side") == BUY else BUY
        price = self._maker_price(view, pair.asset, close_side)
        if price is None:
            pair.log("no Arcus touch price for exit; taker fallback")
            self._close_arcus_taker(pair, view, now)
            return
        order = self._place_maker(pair, pair.asset, close_side,
                                  pair.qty, price, now)
        pair.maker_order_id = order.order_id
        pair.maker_placed_ts = now
        pair.log(f"exit maker {close_side} {pair.qty:.4f} @ {order.price} "
                 f"({reason})")

    def _close_arcus_taker(self, pair: Pair, view, now: float) -> None:
        arcus_leg = pair.legs.get("arcus", {})
        close_side = SELL if arcus_leg.get("side") == BUY else BUY
        fill = self.ex.market_close("arcus", pair.asset, pair.qty, view, now)
        if fill.status != "FILLED":
            pair.status = "NEEDS_REVIEW"
            pair.log(f"Arcus taker close failed ({fill.error}) -- manual review")
            self._halt("Arcus taker close failed")
            return
        pair.exit_arcus_taker = True
        pair.legs["arcus"] = {"side": close_side, "qty": fill.filled_qty,
                              "avg_price": fill.avg_price}
        pair.log(f"Arcus taker-closed {fill.filled_qty:.4f} @ {fill.avg_price}")
        self._close_lighter(pair, view, now)

    def _close_lighter(self, pair: Pair, view, now: float) -> None:
        """Close the Lighter leg by the amount actually closed on Arcus.
        If the Lighter close fails, re-open nothing -- the pair is flagged
        and risk halts; a human decides (never silently leave a leg)."""
        arcus_closed = pair.legs.get("arcus", {}).get("qty", 0.0)
        fill = self.ex.market_close("lighter_rh", pair.asset, arcus_closed,
                                    view, now)
        if fill.status != "FILLED":
            pair.status = "NEEDS_REVIEW"
            pair.log(f"Lighter close failed ({fill.error}) -- manual review")
            self._halt("Lighter close failed")
            return
        pair.legs["lighter_rh"] = {"side": fill.side, "qty": fill.filled_qty,
                                   "avg_price": fill.avg_price}
        self._settle(pair, now)

    def _settle(self, pair: Pair, now: float) -> None:
        """Book the pair's P&L two ways: from fill prices, and from basis
        math (entry basis vs exit basis minus fees). They should agree
        closely; a large gap is a data / logic warning."""
        a = pair.legs.get("arcus", {})
        l = pair.legs.get("lighter_rh", {})
        pair.status = "CLOSED"
        pair.closed_ts = now
        if a.get("avg_price") and l.get("avg_price"):
            mid = (a["avg_price"] + l["avg_price"]) / 2
            exit_basis = (l["avg_price"] - a["avg_price"]) / mid * 10_000
            # Entry value for the net: the tradeable spread locked at the
            # fill (fill-time sample), NOT the signal-time entry_basis_bps
            # -- the signal can be ~100s stale by the time the maker fills
            # (AMD-4: signal 11.61 vs locked 10.36; the signal-based net
            # understated the loss by ~0.013 USD). Fall back to the
            # signal-time basis when the fill-time value is unknown.
            entry_bps = (pair.entry_trade_e_bps
                         if pair.entry_trade_e_bps is not None
                         else pair.entry_basis_bps)
            if pair.direction == "SHORT":
                net_bps = entry_bps - exit_basis
            else:
                net_bps = exit_basis - entry_bps
            entry_fee = (self.cfg["fees"]["arcus_taker"]
                         + self.cfg["fees"]["lighter_taker"]
                         if pair.route == "taker" else 0.0)
            exit_fee = (self.cfg["fees"]["arcus_taker"]
                        if pair.exit_arcus_taker else 0.0)
            pair.net_bps = net_bps - entry_fee - exit_fee
            pair.net_usd = pair.net_bps * pair.qty * mid / 10_000
            pair.log(f"closed: entry {entry_bps:.2f} bps, exit "
                     f"{exit_basis:.2f} bps, net {pair.net_bps:.2f} bps "
                     f"(${pair.net_usd:.4f}) [{pair.close_reason}]")

    def _rescue_pair(self, pair: Pair, view, now: float) -> Pair:
        """Orphan rescue: market-close RH first, then Arcus, unconditionally.
        The pair is marked RESCUED and risk halts for manual review. A leg
        that is already flat ('no position to close') counts as closed --
        the rescue's goal is flat legs, and the hedge leg may never have
        existed (e.g. the hedge was rejected before any fill)."""
        pair.status = "RESCUED"
        pair.closed_ts = now
        rh = self.ex.market_close("lighter_rh", pair.asset, pair.qty, view, now)
        pair.log(f"rescue: RH market-close -> {rh.status}")
        ar = self.ex.market_close("arcus", pair.asset, pair.qty, view, now)
        pair.log(f"rescue: Arcus market-close -> {ar.status}")
        rh_ok = (rh.status == "FILLED"
                 or (rh.status == "REJECTED"
                     and "no position to close" in (rh.error or "")))
        ar_ok = (ar.status == "FILLED"
                 or (ar.status == "REJECTED"
                     and "no position to close" in (ar.error or "")))
        if rh_ok and ar_ok:
            pair.log("rescue complete: both legs flat")
        else:
            pair.status = "NEEDS_REVIEW"
            pair.log("rescue INCOMPLETE -- manual review required")
        self._halt("orphan leg rescued; manual review required")
        return pair

    def rescue_orphans(self, view, now: float) -> list[str]:
        """Scan real positions for legs no live pair covers; market-close
        the uncovered remainder immediately. Returns the list of rescued
        (venue, asset). Legs are aggregated per (venue, asset) across all
        live pairs (ladder: several pairs share one venue position)."""
        covered: dict[tuple[str, str], float] = {}
        for pair in self.pairs.values():
            if pair.status in ("CLOSED", "ABORTED", "RESCUED", "NEEDS_REVIEW"):
                continue
            for venue, leg in pair.legs.items():
                key = (venue, pair.asset)
                signed = leg["qty"] if leg["side"] == BUY else -leg["qty"]
                covered[key] = covered.get(key, 0.0) + signed
        rescued: list[str] = []
        for (venue, asset), pos in list(self.ex.positions.items()):
            if abs(pos.qty) < 1e-12:
                continue
            cov = covered.get((venue, asset), 0.0)
            uncovered = pos.qty - cov
            if abs(uncovered) <= 1e-6:
                continue
            if cov != 0.0 and (cov > 0) != (pos.qty > 0):
                # Pairs and venue disagree on direction: a reconcile
                # problem, not an orphan leg -- leave it (reconcile halts).
                continue
            if (uncovered > 0) != (pos.qty > 0):
                # Pairs claim more than the venue holds: again a reconcile
                # problem, not an orphan leg.
                continue
            fill = self.ex.market_close(venue, asset, abs(uncovered), view, now)
            rescued.append(f"{venue}:{asset} {pos.qty:+.4f} "
                           f"(uncovered {uncovered:+.4f}) -> {fill.status}")
            self._emit(f"ORPHAN rescued {venue}:{asset} qty {pos.qty:+.4f} "
                       f"(uncovered {uncovered:+.4f}) -> {fill.status}")
        if rescued:
            self._halt("orphan leg(s) rescued; manual review required")
        return rescued

    def reconcile(self) -> list[str]:
        """Pair legs vs executor positions, aggregated per (venue, asset)
        across all open pairs (ladder: several pairs share one venue
        position). Any mismatch fails closed."""
        problems: list[str] = []
        want: dict[tuple[str, str], float] = {}
        for pair in self.pairs.values():
            if pair.status not in ("OPEN", "CLOSING_MAKER"):
                continue
            for venue, leg in pair.legs.items():
                key = (venue, pair.asset)
                signed = leg["qty"] if leg["side"] == BUY else -leg["qty"]
                want[key] = want.get(key, 0.0) + signed
        for (venue, asset), want_qty in want.items():
            pos = self.ex.get_position(venue, asset)
            # 1e-6 absorbs float noise only (ulp ~1e-16). Quantity-step
            # dust must NOT be tolerated here -- it is eliminated by
            # recording the executed qty (see _hedge); swallowing it
            # would let a real short leg pass on a small-qty asset.
            if abs(pos.qty - want_qty) > 1e-6:
                problems.append(
                    f"{venue}:{asset} legs {want_qty:+.4f} "
                    f"vs actual {pos.qty:+.4f}")
        if problems:
            self._halt("reconciliation mismatch: " + "; ".join(problems))
        return problems

    def unrealised_bps(self, pair: Pair, sample: Sample) -> float | None:
        """Current unrealised P&L in bps from the live tradeable basis."""
        if pair.entry_basis_bps is None:
            return None
        if pair.direction == "SHORT":
            return pair.entry_basis_bps - sample.buy_e
        return sample.sell_e - pair.entry_basis_bps

    def open_pairs(self) -> list[Pair]:
        return [p for p in self.pairs.values()
                if p.status in ("OPENING_MAKER", "OPEN", "CLOSING_MAKER")]

    def _halt(self, reason: str) -> None:
        self._emit(f"HALT: {reason}")
        if self.risk is not None:
            self.risk.halt(reason)
