"""Basis pure logic (no network, no keys, unit-testable).

Adapted from ../arcus-entropy-spread/basis_lib.py (Parallax v1.12.0), reoriented
to Arcus-Lighter RH: e_* = Lighter RH, a_* = Arcus.

Basis in bps: mid = (Lighter - Arcus) / mid;
sell_e = tradeable basis for short Lighter / long Arcus;
buy_e = tradeable basis for long Lighter / short Arcus.

Iron rules: VWAP returns None when depth is insufficient, never falls back to
top of book; rolling mean uses only samples from before the current tick.
"""
from __future__ import annotations

import math
import sqlite3
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# Fees in bps (verified 2026-12-10: Lighter 0, Arcus maker 0 / taker 2.25)
ARCUS_TAKER_BPS = 2.25
ARCUS_MAKER_BPS = 0.0
LIGHTER_TAKER_BPS = 0.0
LIGHTER_MAKER_BPS = 0.0
ROUND_TRIP_TAKER_BPS = 2 * (ARCUS_TAKER_BPS + LIGHTER_TAKER_BPS)  # 4.50
# Maker route = Arcus maker + Lighter TAKER hedge (x2). Lighter maker and
# taker fees are equal on both Standard (0/0) and Plus (1.5/1.5), so using
# the taker fee here is numerically identical and conceptually correct.
ROUND_TRIP_MAKER_BPS = 2 * (ARCUS_MAKER_BPS + LIGHTER_TAKER_BPS)  # 0.00

BACKTEST_THRESHOLDS = (2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0)
BACKTEST_MAX_HOLD_HOURS = 24.0
MIN_WINDOW_MINUTES = 30.0
FRESH_SEC = 45.0
KEEP_DAYS = 7
DEFAULT_DELAY_SEC = 5.0


@dataclass(frozen=True)
class Level:
    price: float
    size: float


@dataclass(frozen=True)
class Book:
    venue: str
    symbol: str
    bids: list[Level]  # high to low
    asks: list[Level]  # low to high
    # Arcus REST books carry their fetch time; stale=True means the book
    # was served from the shared cache during a 429 backoff / fetch
    # failure and must never price an order (2026-12-15 rate-limit fix).
    fetched_ts: float | None = None
    stale: bool = False

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None


def aggregate_levels(rows: Any, *, descending: bool) -> list[Level]:
    """Merge exchange levels into one structure. Lighter RH sends per-order
    {price, remaining_base_amount}; Arcus sends [price, size] arrays
    ({price, size} objects also accepted). Same price on several rows merges."""
    combined: dict[float, float] = {}
    for row in rows or []:
        try:
            if isinstance(row, (list, tuple)):
                if len(row) < 2:
                    continue
                price, size = float(row[0] or 0), float(row[1] or 0)
            elif isinstance(row, dict):
                price = float(row.get("price", row.get("px", 0)) or 0)
                size = float(row.get("remaining_base_amount",
                                     row.get("size", row.get("sz", 0))) or 0)
            else:
                continue
        except (TypeError, ValueError):
            continue
        if price > 0 and size > 0:
            combined[price] = combined.get(price, 0.0) + size
    return [Level(price=p, size=combined[p])
            for p in sorted(combined, reverse=descending)]


def vwap(levels: list[Level], quantity: float) -> float | None:
    """Average fill price for walking the levels to take `quantity`.
    Returns None when depth is insufficient -- NEVER fall back to the top
    level, or the program would think it can fill when it cannot."""
    if quantity <= 0:
        return None
    remaining = quantity
    notional = 0.0
    for level in levels:
        take = min(remaining, level.size)
        notional += take * level.price
        remaining -= take
        if remaining <= 1e-12:
            return notional / quantity
    return None


@dataclass(frozen=True)
class Sample:
    ts: float
    asset: str
    mid: float        # mid-price basis, bps
    sell_e: float     # tradeable basis, short Lighter / long Arcus
    buy_e: float      # tradeable basis, long Lighter / short Arcus
    e_spread: float   # Lighter bid-ask spread, bps
    a_spread: float   # Arcus bid-ask spread, bps
    notional: float   # reference notional the tradeable basis was computed for
    e_mid: float | None = None
    a_mid: float | None = None
    e_age: float | None = None
    a_age: float | None = None
    arcus_stale: bool = False


def is_crossed_book(s: Sample, eps: float = 1e-9) -> bool:
    """True when the sample's tradeable bases are impossible for fresh,
    consistent books: sell_e <= mid <= buy_e must always hold (sell_e
    sells Lighter at its bid VWAP and buys Arcus at its ask VWAP, so it
    can never exceed the mid basis; buy_e is the mirror). A violation
    means one venue's book was stale or crossed when the sample was
    built -- 2026-12-14 CRCL exit: sell_e printed ~9.34 with mid ~7
    for one tick and fired a real exit. In 977k recorded sampler rows
    the invariant held every time (max sell_e-mid was -0.02 bps), so a
    crossed sample is always a glitch, never a tradeable opportunity.
    Callers must not signal on it or record it into the means."""
    return s.sell_e > s.mid + eps or s.buy_e < s.mid - eps


def sample_from_books(asset: str, lighter: Book, arcus: Book, notional: float,
                      ts: float | None = None, e_age: float | None = None,
                      a_age: float | None = None,
                      arcus_stale: bool = False) -> Sample | None:
    """Two books -> one sample. None when either side lacks depth for the
    reference notional."""
    eb, ea, ab, aa = lighter.best_bid, lighter.best_ask, arcus.best_bid, arcus.best_ask
    if not all((eb, ea, ab, aa)) or ea < eb or aa < ab:
        return None
    e_mid, a_mid = (eb + ea) / 2, (ab + aa) / 2
    mid = (e_mid + a_mid) / 2
    qty = float(notional) / mid
    e_sell, e_buy = vwap(lighter.bids, qty), vwap(lighter.asks, qty)
    a_sell, a_buy = vwap(arcus.bids, qty), vwap(arcus.asks, qty)
    if None in (e_sell, e_buy, a_sell, a_buy):
        return None
    k = 10_000.0 / mid
    return Sample(
        ts=ts if ts is not None else time.time(), asset=asset,
        mid=(e_mid - a_mid) * k, sell_e=(e_sell - a_buy) * k,
        buy_e=(e_buy - a_sell) * k,
        e_spread=(ea - eb) / e_mid * 10_000, a_spread=(aa - ab) / a_mid * 10_000,
        notional=float(notional), e_mid=e_mid, a_mid=a_mid, e_age=e_age, a_age=a_age,
        arcus_stale=arcus_stale,
    )


class RollingWindow:
    """Mid basis over the last W hours: O(1) mean / sd updates."""

    def __init__(self, hours: float) -> None:
        self.span = float(hours) * 3600
        self.items: deque[tuple[float, float]] = deque()
        self.s = 0.0
        self.s2 = 0.0

    def add(self, ts: float, value: float) -> None:
        self.items.append((ts, value))
        self.s += value
        self.s2 += value * value
        self.trim(ts)

    def trim(self, now: float) -> None:
        while self.items and self.items[0][0] < now - self.span:
            _, v = self.items.popleft()
            self.s -= v
            self.s2 -= v * v

    @property
    def n(self) -> int:
        return len(self.items)

    @property
    def coverage_minutes(self) -> float:
        return (self.items[-1][0] - self.items[0][0]) / 60 if len(self.items) > 1 else 0.0

    @property
    def mean(self) -> float | None:
        return self.s / self.n if self.n else None

    @property
    def sd(self) -> float | None:
        if self.n < 2:
            return None
        m = self.s / self.n
        return math.sqrt(max(0.0, self.s2 / self.n - m * m))

    @property
    def ready(self) -> bool:
        return self.coverage_minutes >= MIN_WINDOW_MINUTES


class OneMinuteMean:
    """Mean of samples over the last 60 seconds (timing: 85% of apparent
    10-second basis 'opportunities' appear for one tick and bounce back).

    Uses only samples from BEFORE the current tick, never the current one.
    """

    def __init__(self, seconds: float = 60.0) -> None:
        self.span = float(seconds)
        self.items: deque[tuple[float, float]] = deque()

    def add(self, ts: float, value: float) -> None:
        self.items.append((ts, value))
        while self.items and self.items[0][0] < ts - self.span:
            self.items.popleft()

    @property
    def n(self) -> int:
        return len(self.items)

    @property
    def span_seconds(self) -> float:
        return (self.items[-1][0] - self.items[0][0]) if len(self.items) > 1 else 0.0

    @property
    def mean(self) -> float | None:
        if not self.items:
            return None
        return sum(v for _, v in self.items) / len(self.items)


def backtest(samples: Iterable[Sample], *, threshold: float, window_hours: float,
             fee_bps_round_trip: float, max_hold_hours: float = BACKTEST_MAX_HOLD_HOURS,
             delay_sec: float = 0.0) -> dict[str, Any]:
    """Mean-reversion replay: the mean uses only data from BEFORE the current
    tick. Enter on tradeable basis, exit when the opposite tradeable basis
    returns to the mean (or on timeout). Fees are deducted per round trip."""
    win = RollingWindow(window_hours)
    position = 0          # +1 long Lighter, -1 short Lighter
    entry = opened = 0.0
    pending: tuple[float, str] | None = None
    trades: list[tuple[float, float]] = []
    first = last_ts = None
    for s in samples:
        if first is None:
            first = s.ts
        last_ts = s.ts
        mean = win.mean if win.ready else None
        if pending is not None and s.ts >= pending[0]:
            action, pending = pending[1], None
            if action == "short":
                position, entry, opened = -1, s.sell_e, s.ts
            elif action == "long":
                position, entry, opened = 1, s.buy_e, s.ts
            elif position == -1:
                trades.append((entry - s.buy_e - fee_bps_round_trip, (s.ts - opened) / 60))
                position = 0
            elif position == 1:
                trades.append((s.sell_e - entry - fee_bps_round_trip, (s.ts - opened) / 60))
                position = 0
        elif mean is not None and pending is None:
            if position == 0:
                if s.sell_e - mean >= threshold:
                    pending = (s.ts + delay_sec, "short")
                elif mean - s.buy_e >= threshold:
                    pending = (s.ts + delay_sec, "long")
            else:
                timeout = s.ts - opened >= max_hold_hours * 3600
                if (position == -1 and s.buy_e <= mean) or \
                        (position == 1 and s.sell_e >= mean) or timeout:
                    pending = (s.ts + delay_sec, "exit")
            if pending is not None and delay_sec <= 0:
                action, pending = pending[1], None
                if action == "short":
                    position, entry, opened = -1, s.sell_e, s.ts
                elif action == "long":
                    position, entry, opened = 1, s.buy_e, s.ts
                elif position == -1:
                    trades.append((entry - s.buy_e - fee_bps_round_trip, (s.ts - opened) / 60))
                    position = 0
                else:
                    trades.append((s.sell_e - entry - fee_bps_round_trip, (s.ts - opened) / 60))
                    position = 0
        win.add(s.ts, s.mid)
    days = max((last_ts or 0) - (first or 0), 0) / 86400
    nets = [t[0] for t in trades]
    return {
        "threshold": threshold, "trades": len(trades),
        "per_day": len(trades) / days if days > 0 else None,
        "avg_net_bps": sum(nets) / len(nets) if nets else None,
        "win_rate": sum(1 for x in nets if x > 0) / len(nets) if nets else None,
        "avg_hold_min": sum(t[1] for t in trades) / len(trades) if trades else None,
        "total_net_bps": sum(nets), "open_at_end": position != 0,
    }


def backtest_asset(samples: list[Sample], *, window_hours: float,
                   fee_bps_round_trip: float,
                   delay_sec: float = DEFAULT_DELAY_SEC) -> dict[str, Any]:
    rows = [backtest(samples, threshold=k, window_hours=window_hours,
                     fee_bps_round_trip=fee_bps_round_trip, delay_sec=delay_sec)
            for k in BACKTEST_THRESHOLDS]
    best = max(rows, key=lambda r: r["total_net_bps"]) if rows else None
    mids = [s.mid for s in samples]
    span_h = (samples[-1].ts - samples[0].ts) / 3600 if len(samples) > 1 else 0.0
    return {
        "samples": len(samples), "hours": span_h,
        "fee_round_trip_bps": fee_bps_round_trip,
        "mid_mean": sum(mids) / len(mids) if mids else None,
        "mid_sd": _sd(mids),
        "cross_cost": _median([s.buy_e - s.sell_e for s in samples]),
        "rows": rows,
        "best": best if best and best["trades"] and best["total_net_bps"] > 0 else None,
    }


def _sd(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    n = len(ys)
    return ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2


def load_samples_ro(db_path: Path, asset: str | None, since: float) -> list[Sample]:
    """Read an existing sample DB read-only (replay.py). Returns [] when the
    DB or table does not exist. Never writes, never creates tables."""
    if not db_path.exists():
        return []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        sql = ("SELECT ts, asset, mid, sell_e, buy_e, e_spread, a_spread, notional,"
               " e_mid, a_mid, e_age, a_age FROM samples"
               " WHERE ts>=?" + (" AND asset=?" if asset else "") + " ORDER BY ts")
        args: tuple = (since, asset) if asset else (since,)
        return [Sample(*r) for r in conn.execute(sql, args)]
    except sqlite3.Error:
        return []
    finally:
        conn.close()
