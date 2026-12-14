"""Risk limits and guards (no network, no keys, unit-testable).

All limits are config items; the bot refuses to open when any of them trips.
Fail-closed: anything unknown (a lost position read, an unclear order state)
pauses new opens -- it never guesses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
US_OPEN = dtime(9, 30)  # regular session open, New York time


def in_market_open_guard(ts: float, guard_min: int) -> bool:
    """True when `ts` is within +/- guard_min of the 09:30 ET regular open.

    Doggg's data: median slippage 1.2-1.5 bps normally, 3.19 bps in the first
    5 minutes after the open; the 5 worst hedges in two weeks were all within
    90 seconds of the open. No new opens around it.
    """
    if guard_min <= 0:
        return False
    dt = datetime.fromtimestamp(ts, tz=NY)
    if dt.weekday() >= 5:  # weekend: no regular session
        return False
    open_dt = datetime.combine(dt.date(), US_OPEN, tzinfo=NY)
    return abs((dt - open_dt).total_seconds()) <= guard_min * 60


@dataclass
class RiskConfig:
    max_open_assets: int = 2       # distinct assets with open tranches
    max_pairs_per_symbol: int = 3  # ladder tranches per asset
    max_loss_usd: float = 10.0            # total drawdown cap for the test
    max_loss_per_pair_usd: float = 2.0    # single-pair stop-loss
    consecutive_losses_pause: int = 3     # pause new opens after N losses in a row
    pause_after_loss_sec: float = 3600.0
    cooldown_after_close_sec: float = 120.0
    market_open_guard_min: int = 5
    min_order_notional_usd: float = 5.0   # venue minimums still need verification


def check_margin(lighter_available: float | None, arcus_free: float | None,
                 required_usd: float, reserved_usd: float = 0.0
                 ) -> tuple[bool, str, str]:
    """Pre-open margin gate for one ladder tranche: each side must have
    at least `required_usd` free AFTER the margin already reserved by
    tranches opened earlier in this cycle. Returns (ok, reason, kind)
    with kind in {"ok", "lighter", "arcus", "unreadable"}. Fail-closed:
    an unreadable balance never opens. Never raises."""
    if lighter_available is None or arcus_free is None:
        return False, ("margin unreadable (lighter=%s, arcus=%s) -- "
                       "skipping open" % (lighter_available, arcus_free)), \
            "unreadable"
    if lighter_available - reserved_usd < required_usd:
        return False, (f"Lighter available ${lighter_available:.2f} "
                       f"(- ${reserved_usd:.2f} reserved) < "
                       f"${required_usd:.2f} required for one tranche"), \
            "lighter"
    if arcus_free - reserved_usd < required_usd:
        return False, (f"Arcus free ${arcus_free:.2f} "
                       f"(- ${reserved_usd:.2f} reserved) < "
                       f"${required_usd:.2f} required for one tranche"), \
            "arcus"
    return True, "ok", "ok"


@dataclass
class RiskState:
    realised_pnl_usd: float = 0.0
    consecutive_losses: int = 0
    paused_until: float = 0.0
    last_close_ts: float = 0.0
    halted: bool = False
    halt_reason: str = ""


class RiskManager:
    """Stateless checks + mutable loss/pause state."""

    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()
        self.state = RiskState()

    def can_open(self, *, asset: str, now: float, open_assets: int,
                 pairs_for_asset: int, notional_usd: float) -> tuple[bool, str]:
        """Return (allowed, reason). Every refusal names its cause."""
        if self.state.halted:
            return False, f"HALTED: {self.state.halt_reason}"
        if now < self.state.paused_until:
            return False, (f"paused after consecutive losses until "
                           f"{self.state.paused_until:.0f}")
        if now - self.state.last_close_ts < self.cfg.cooldown_after_close_sec:
            return False, "cooling down after a close"
        if in_market_open_guard(now, self.cfg.market_open_guard_min):
            return False, "inside US market-open guard (+/- 5 min of 09:30 ET)"
        if open_assets >= self.cfg.max_open_assets:
            return False, f"max open assets reached ({self.cfg.max_open_assets})"
        if pairs_for_asset >= self.cfg.max_pairs_per_symbol:
            return False, (f"{asset} already has "
                           f"{self.cfg.max_pairs_per_symbol} open tranches")
        if notional_usd < self.cfg.min_order_notional_usd:
            return False, (f"notional ${notional_usd:.2f} below minimum "
                           f"${self.cfg.min_order_notional_usd:.2f}")
        if self.state.realised_pnl_usd <= -self.cfg.max_loss_usd:
            return False, (f"total loss cap hit "
                           f"(${self.state.realised_pnl_usd:.2f} <= "
                           f"-${self.cfg.max_loss_usd:.2f})")
        return True, "ok"

    def record_close(self, pnl_usd: float, ts: float) -> None:
        """Book a closed pair's realised P&L; update the loss streak / pause."""
        self.state.realised_pnl_usd += pnl_usd
        self.state.last_close_ts = ts
        if pnl_usd < 0:
            self.state.consecutive_losses += 1
            if self.state.consecutive_losses >= self.cfg.consecutive_losses_pause:
                self.state.paused_until = ts + self.cfg.pause_after_loss_sec
        else:
            self.state.consecutive_losses = 0
        if self.state.realised_pnl_usd <= -self.cfg.max_loss_usd:
            self.state.halted = True
            self.state.halt_reason = (
                f"total loss cap hit (${self.state.realised_pnl_usd:.2f})")

    def check_pair_loss(self, pair_pnl_usd: float) -> tuple[bool, str]:
        """Per-pair stop-loss check. Returns (breached, reason)."""
        if pair_pnl_usd <= -self.cfg.max_loss_per_pair_usd:
            return True, (f"pair stop-loss: ${pair_pnl_usd:.2f} <= "
                          f"-${self.cfg.max_loss_per_pair_usd:.2f}")
        return False, "ok"

    def halt(self, reason: str) -> None:
        """Fail-closed: stop new opens until a human clears the halt."""
        self.state.halted = True
        self.state.halt_reason = reason

    def clear_halt(self) -> None:
        self.state.halted = False
        self.state.halt_reason = ""
