"""Mean-reversion signal engine (no network, no keys, unit-testable).

Rules (from lessons-from-panda-arb-parallax.md):
  - 4h rolling mean of the mid basis; ready only with >= 30 min coverage.
    The mean uses only samples from BEFORE the current tick.
  - Timing uses the 1-minute mean basis (85% of apparent 10-second
    opportunities appear for one tick and bounce back).
  - Enter only when the deviation (1-min mean - 4h mean) is >= target profit
    + true round-trip cost, AND the live tradeable basis (VWAP) shows the
    same deviation -- a good-looking mid with a bad fill price does not enter.
  - Only trade towards mean reversion: basis above the mean -> SHORT Lighter
    / LONG Arcus; basis below the mean -> LONG Lighter / SHORT Arcus.
  - Exit when the opposite tradeable basis returns to the mean, or on timeout.

Directions:
  SHORT = short Lighter (sell Lighter) + long Arcus (buy Arcus); earns the
          basis falling back from a high.
  LONG  = long Lighter (buy Lighter) + short Arcus (sell Arcus); earns the
          basis rising back from a low.

Fees (verified 2026-12-10; account tier matters, see below):
  The maker route is Arcus maker + Lighter TAKER hedge (the hedge always
  takes), so the maker round trip is 2 * (Arcus maker + Lighter taker),
  NOT 2 * (Arcus maker + Lighter maker). On Standard both Lighter legs
  are 0, so the maker round trip is 0; on Plus both are 1.5 bps, so it
  is 3.0 bps. The market /orderBooks fee fields show the market base fee
  (0), NOT the account's actual fee -- the account tier (Standard/Plus/
  Premium) decides. 2026-12-11 the account was found to be Plus
  (1.5/1.5 bps); the user switched it back to Standard in the App the
  same evening (API re-verification pending -- it needs a valid key).
  Taker round trip = 2 * (Arcus taker + Lighter taker): 4.50 Standard,
  7.50 Plus. Maker fills suffer adverse selection, booked as 1 bp
  (Captain's estimate, config adverse_selection_bps).
"""
from __future__ import annotations

from dataclasses import dataclass

from basis import (
    ARCUS_MAKER_BPS,
    ARCUS_TAKER_BPS,
    LIGHTER_TAKER_BPS,
    MIN_WINDOW_MINUTES,
    OneMinuteMean,
    RollingWindow,
    Sample,
    is_crossed_book,
)


@dataclass
class Signal:
    asset: str
    direction: str            # "SHORT" | "LONG" | "EXIT" | "NONE"
    route: str                # "maker" | "taker" | "-"
    deviation_bps: float      # 1-min mean minus 4h mean
    entry_basis_bps: float | None  # tradeable basis used for entry
    threshold_bps: float      # entry threshold for this signal
    mean_bps: float | None
    reason: str
    tranche: int | None = None       # ladder level 1..N (OPEN/EXIT signals)
    exit_level_bps: float | None = None  # deviation at which this tranche exits


@dataclass
class TrancheState:
    """One open ladder tranche on an asset."""
    direction: str            # "SHORT" | "LONG"
    level_bps: float          # entry deviation level (3 / 5 / 7)
    exit_level_bps: float     # exit when the exit deviation falls to this
    entry_basis: float        # tradeable basis at entry
    opened_ts: float
    entry_mid: float | None = None  # mid basis (bps) when the pair opened
    # (fill-time); kept for diagnostics only -- the exit spread rule
    # (2026-12-14) measures the TRADEABLE spread, not the mid.
    entry_trade_e: float | None = None  # tradeable spread (bps) locked
    # at the fill: sell_e for SHORT, buy_e for LONG. None = unknown,
    # the spread check then passes so an exit is never blocked by
    # missing data.


@dataclass
class StrategyConfig:
    window_hours: float = 4.0
    min_window_minutes: float = MIN_WINDOW_MINUTES
    one_min_seconds: float = 60.0
    one_min_min_samples: int = 3  # min ticks in the 1-min buffer
    one_min_min_span_sec: float = 20.0  # ... covering >= this many seconds
    target_profit_bps: float = 2.0
    adverse_selection_bps: float = 1.0   # maker-fill adverse-selection haircut
    max_hold_hours: float = 24.0
    arcus_taker_bps: float = ARCUS_TAKER_BPS
    lighter_taker_bps: float = LIGHTER_TAKER_BPS
    arcus_maker_bps: float = ARCUS_MAKER_BPS
    # Ladder (user-approved 2026-12-12): tranches open at these 1-min-mean
    # deviations and each exits `ladder_exit_drop_bps` below its entry level.
    ladder_levels_bps: tuple[float, ...] = (3.0, 5.0, 7.0)
    ladder_exit_drop_bps: float = 2.0
    # Entry cap (2026-12-13, AMD-1 lesson): never open tranche 1 when
    # the mid deviation exceeds this. The only live fill came at
    # 10.57 bps -- a level shift, not a spike -- and extremes are the
    # least reliable entries. 7.0 is the top ladder level, so normal
    # 3/5/7 signals are unaffected. The cap is tranche-1 only: a
    # blanket cap would make tranche 3 (level 7.0) unreachable.
    entry_dev_cap_bps: float = 7.0
    # Exit spread rule (2026-12-13, AMD-1 lesson; 2026-12-14, AMD-4
    # lesson: the rule now measures the TRADEABLE spread, not the mid).
    # The exit also requires the tradeable spread to have narrowed by at
    # least this much since entry. AMD-1's deviation fell 10.57 -> 0.87
    # while the spread never narrowed (mid 9.99 -> 10.32); the mean rose
    # to meet it. AMD-4 proved the mid is the wrong gauge: at exit the
    # mid had narrowed 2.90 bps (so the mid-based rule fired) while the
    # tradeable spread had WIDENED 10.36 -> 15.84 bps and the pair lost
    # about 0.055 USD. The mid and the tradeable spread can move in
    # opposite directions (venue bid-ask spreads change + entry fill
    # worse than signal), so the exit must check what the pair
    # actually earns.
    exit_spread_narrow_bps: float = 2.0
    # Exit confirmation (2026-12-14, CRCL glitch exit): a price-based
    # exit must satisfy its conditions on this many CONSECUTIVE
    # evaluate calls before it fires. Entry has the 1-minute mean;
    # the exit path read the instantaneous sample, so one stale-book
    # tick (sell_e ~9.34 with mid ~7) exited CRCL-3/4 into a 5-minute
    # unfilled maker + taker fallback. Cycles are ~3-4s, so 3 cycles
    # delay a genuine exit by ~10s. Timeout exits bypass confirmation
    # (time-based, must never be blocked by bad ticks).
    exit_confirm_cycles: int = 3
    # Short-only mode (2026-12-14, user-approved for bot #2): only open
    # SHORT tranches (basis above mean); LONG entry signals are skipped
    # with an explicit reason. Default off -- bot #1 stays two-sided.
    # Exits/stops are unaffected. Backtest 2026-12-13: SHORT reverted
    # 16/17, LONG 4/9 (small sample).
    short_only: bool = False
    # Arcus book freshness (2026-12-15 rate-limit fix): a stale book
    # (served from cache during a 429 backoff) or one older than this
    # never signals and is never recorded into the means; timeout
    # exits still fire. Normal shared-cache hits are <=5s old.
    max_arcus_book_age_sec: float = 6.0

    @property
    def round_trip_maker_bps(self) -> float:
        """Maker-route round trip: Arcus maker + Lighter TAKER hedge, x2
        (entry + exit). The hedge always takes, so the Lighter leg here
        is the taker fee, not the maker fee."""
        return 2 * (self.arcus_maker_bps + self.lighter_taker_bps)

    @property
    def round_trip_taker_bps(self) -> float:
        return 2 * (self.arcus_taker_bps + self.lighter_taker_bps)

    @property
    def maker_threshold_bps(self) -> float:
        """Maker entry threshold = target profit + maker round-trip cost
        + adverse selection. (Standard: 2.0 + 0 + 1.0 = 3.0; Plus:
        2.0 + 3.0 + 1.0 = 6.0.)"""
        return (self.target_profit_bps + self.round_trip_maker_bps
                + self.adverse_selection_bps)

    @property
    def taker_threshold_bps(self) -> float:
        """Taker entry threshold = target profit + taker cost (4.50)."""
        return self.target_profit_bps + self.round_trip_taker_bps


class SignalEngine:
    """One engine per asset: rolling mean + 1-minute mean + ladder logic.

    Ladder (2026-12-12): up to one tranche per level in
    ladder_levels_bps (3/5/7 bps). One signal per evaluate call, exits
    first. A tranche opens only when it is the lowest missing level
    (sequential ladder) and both the 1-min mean deviation and the
    tradeable basis clear its level. A tranche exits when its exit
    deviation falls back to entry level - ladder_exit_drop_bps:
    LONG uses (mean - sell_e), SHORT uses (buy_e - mean). Exits never
    wait on the 1-min mean (a stale mean must never block a close).
    Since 2026-12-13 an exit ALSO needs the spread to have narrowed
    by exit_spread_narrow_bps since the tranche opened (AMD-1: the
    deviation fell while the spread did not -- the mean rose to meet
    it). Since 2026-12-14 the spread is the TRADEABLE spread, not the
    mid (AMD-4: the mid narrowed 2.90 bps while the tradeable spread
    widened 10.36 -> 15.84). Entries are capped: no tranche opens when
    |deviation| exceeds entry_dev_cap_bps (7.0).
    Glitch guards (2026-12-14, CRCL exit): crossed-book samples
    (sell_e > mid or buy_e < mid) never signal and are never recorded;
    a price-based exit must hold for exit_confirm_cycles consecutive
    evaluate calls. Timeout exits bypass both guards.
    All open tranches on one asset share a direction: opening the
    opposite direction would net against the venue position and break
    per-pair reconciliation, so it is blocked (the open direction's
    exit normally fires first anyway -- the guard is defence in depth).
    """

    def __init__(self, asset: str, cfg: StrategyConfig | None = None) -> None:
        self.asset = asset
        self.cfg = cfg or StrategyConfig()
        self.window = RollingWindow(self.cfg.window_hours)
        self.one_min = OneMinuteMean(self.cfg.one_min_seconds)
        self.tranches: dict[int, TrancheState] = {}  # level number -> state
        # Consecutive evaluate calls each tranche's price-exit
        # conditions have held (see exit_confirm_cycles).
        self._exit_confirm: dict[int, int] = {}

    @property
    def position(self) -> int:
        """+1 LONG, -1 SHORT, 0 flat (all open tranches share a direction)."""
        if not self.tranches:
            return 0
        return 1 if next(iter(self.tranches.values())).direction == "LONG" else -1

    @property
    def entry_basis(self) -> float | None:
        if not self.tranches:
            return None
        return self.tranches[min(self.tranches)].entry_basis

    @property
    def opened_ts(self) -> float | None:
        if not self.tranches:
            return None
        return self.tranches[min(self.tranches)].opened_ts

    def _mean_before(self) -> float | None:
        return self.window.mean if self.window.ready else None

    def _exit_level(self, level_bps: float) -> float:
        return level_bps - self.cfg.ladder_exit_drop_bps

    def _spread_move_bps(self, tr: TrancheState, s: Sample) -> float:
        """How far the TRADEABLE spread has narrowed since this tranche
        opened: positive = narrowed (the profitable direction).
        A SHORT locks sell_e (sell Lighter / buy Arcus) and closes at
        buy_e; a LONG locks buy_e and closes at sell_e. Unknown entry
        tradeable spread -> 0.0 (no information)."""
        if tr.entry_trade_e is None:
            return 0.0
        return ((tr.entry_trade_e - s.buy_e) if tr.direction == "SHORT"
                else (s.sell_e - tr.entry_trade_e))

    def _spread_narrowed(self, tr: TrancheState, s: Sample) -> bool:
        """Exit spread rule: the tradeable spread narrowed by at least
        exit_spread_narrow_bps since entry. An unknown entry tradeable
        spread (legacy callers) passes -- it must never block an exit."""
        if tr.entry_trade_e is None:
            return True
        return self._spread_move_bps(tr, s) >= self.cfg.exit_spread_narrow_bps

    def _effective_level(self, level_bps: float) -> float:
        """A ladder level never opens below the maker cost threshold
        (Standard 3.0 = level 1, unchanged; if the tier ever flips to
        Plus the 6.0 threshold guards the lower levels instead)."""
        return max(level_bps, self.cfg.maker_threshold_bps)

    def evaluate(self, s: Sample) -> Signal:
        """Feed one new sample, return this tick's signal. The means are
        computed from samples BEFORE this tick; the tick is added afterwards.

        A crossed-book sample (sell_e > mid or buy_e < mid -- impossible
        for fresh consistent books) is a stale-book glitch: it never
        signals and is never recorded into the means. Timeout exits
        still fire on it (time-based; a stuck crossed feed must not
        trap a position past max hold)."""
        now = s.ts
        stale_book = (s.arcus_stale or (s.a_age is not None
                      and s.a_age > self.cfg.max_arcus_book_age_sec))
        if stale_book:
            # Same treatment as a crossed book: no price signal, not
            # recorded, timeout exits still fire. Pricing an entry or
            # exit maker off a stale Arcus book is how POST_ONLY_
            # WOULD_CROSS rejections happened on 2026-12-14/15.
            self._exit_confirm.clear()
            for level_no in sorted(self.tranches):
                tr = self.tranches[level_no]
                if now - tr.opened_ts >= self.cfg.max_hold_hours * 3600:
                    return Signal(self.asset, "EXIT", "-", 0.0, None,
                                  self.cfg.maker_threshold_bps,
                                  self._mean_before(),
                                  "timeout exit (stale Arcus book "
                                  "rejected for pricing)",
                                  tranche=level_no,
                                  exit_level_bps=tr.exit_level_bps)
            return Signal(self.asset, "NONE", "-", 0.0, None,
                          self.cfg.maker_threshold_bps,
                          self._mean_before(),
                          f"stale Arcus book rejected (age "
                          f"{s.a_age:.0f}s); no signal, not recorded"
                          if s.a_age is not None else
                          "stale Arcus book rejected; "
                          "no signal, not recorded")
        if is_crossed_book(s):
            # The confirmation run is broken: the exit condition was
            # not verified holding on this tick.
            self._exit_confirm.clear()
            for level_no in sorted(self.tranches):
                tr = self.tranches[level_no]
                if now - tr.opened_ts >= self.cfg.max_hold_hours * 3600:
                    return Signal(self.asset, "EXIT", "-", 0.0, None,
                                  self.cfg.maker_threshold_bps,
                                  self._mean_before(),
                                  "timeout exit (crossed-book sample "
                                  "rejected for pricing)",
                                  tranche=level_no,
                                  exit_level_bps=tr.exit_level_bps)
            return Signal(self.asset, "NONE", "-", 0.0, None,
                          self.cfg.maker_threshold_bps,
                          self._mean_before(),
                          f"crossed-book sample rejected (sell_e "
                          f"{s.sell_e:.2f}, mid {s.mid:.2f}, buy_e "
                          f"{s.buy_e:.2f}); no signal, not recorded")
        mean = self._mean_before()
        mean1m = self.one_min.mean
        if mean is None:
            self._add(s)
            return Signal(self.asset, "NONE", "-", 0.0, None,
                          self.cfg.maker_threshold_bps, None,
                          f"window not ready (coverage "
                          f"{self.window.coverage_minutes:.0f} min, need "
                          f"{self.cfg.min_window_minutes:.0f})")
        if (not self.tranches
                and (self.one_min.n < self.cfg.one_min_min_samples
                     or self.one_min.span_seconds < self.cfg.one_min_min_span_sec)):
            # ENTRY only: too few / too clustered samples for a trustworthy
            # 1-minute mean (just started, or a gap in the feed). The span
            # requirement is what makes this work on sparse recorded data
            # too: 3 samples 30s apart span a real minute, 3 samples in
            # 2s do not. Exits are NOT gated here: a stale 1-minute mean
            # must never block closing a position.
            self._add(s)
            return Signal(self.asset, "NONE", "-", 0.0, None,
                          self.cfg.maker_threshold_bps, mean,
                          f"1-min mean has {self.one_min.n} samples over "
                          f"{self.one_min.span_seconds:.0f}s, need "
                          f"{self.cfg.one_min_min_samples} over "
                          f"{self.cfg.one_min_min_span_sec:.0f}s")
        dev = (mean1m - mean) if mean1m is not None else 0.0
        thr_maker = self.cfg.maker_threshold_bps

        # --- exits first: one tranche per evaluate call, lowest level first.
        exit_blocked_reason: str | None = None
        for level_no in sorted(self.tranches):
            tr = self.tranches[level_no]
            timeout = (now - tr.opened_ts
                       >= self.cfg.max_hold_hours * 3600)
            dev_exit = ((s.buy_e - mean) if tr.direction == "SHORT"
                        else (mean - s.sell_e))
            narrowed = self._spread_narrowed(tr, s)
            price_exit = dev_exit <= tr.exit_level_bps and narrowed
            if price_exit:
                self._exit_confirm[level_no] = (
                    self._exit_confirm.get(level_no, 0) + 1)
            else:
                self._exit_confirm[level_no] = 0
            confirmed = (self._exit_confirm[level_no]
                         >= self.cfg.exit_confirm_cycles)
            if timeout or (price_exit and confirmed):
                self._add(s)
                if timeout:
                    reason = "timeout exit"
                elif tr.entry_trade_e is None:
                    reason = (f"tranche {level_no} exit deviation "
                              f"{dev_exit:.2f} <= {tr.exit_level_bps:.2f} "
                              f"(spread check skipped, no entry "
                              f"tradeable spread), confirmed "
                              f"{self._exit_confirm[level_no]}/"
                              f"{self.cfg.exit_confirm_cycles} cycles")
                else:
                    reason = (f"tranche {level_no} exit deviation "
                              f"{dev_exit:.2f} <= {tr.exit_level_bps:.2f}, "
                              f"spread narrowed "
                              f"{self._spread_move_bps(tr, s):.2f} bps, "
                              f"confirmed "
                              f"{self._exit_confirm[level_no]}/"
                              f"{self.cfg.exit_confirm_cycles} cycles")
                return Signal(self.asset, "EXIT", "-", dev, None,
                              thr_maker, mean, reason,
                              tranche=level_no,
                              exit_level_bps=tr.exit_level_bps)
            if price_exit:
                # Conditions hold but are not yet confirmed: a single
                # tick must never exit (CRCL glitch, 2026-12-14).
                exit_blocked_reason = (
                    f"tranche {level_no} exit conditions met, "
                    f"confirming {self._exit_confirm[level_no]}/"
                    f"{self.cfg.exit_confirm_cycles} cycles")
            elif dev_exit <= tr.exit_level_bps:
                # Deviation says exit, but the tradeable spread has not
                # narrowed (AMD-1: the mean rose to meet the spread;
                # AMD-4: the mid narrowed while the tradeable spread
                # widened). Do not exit on this tranche; remember why
                # for the log.
                exit_blocked_reason = (
                    f"tranche {level_no} exit deviation {dev_exit:.2f} "
                    f"<= {tr.exit_level_bps:.2f} but spread narrowed only "
                    f"{self._spread_move_bps(tr, s):.2f} bps "
                    f"(< {self.cfg.exit_spread_narrow_bps:.2f})")
        # --- entries: the lowest missing level only, one tranche per tick.
        direction = (next(iter(self.tranches.values())).direction
                     if self.tranches else None)
        for idx, level_bps in enumerate(self.cfg.ladder_levels_bps):
            level_no = idx + 1
            if level_no in self.tranches:
                continue
            # Entry cap (2026-12-13, AMD-1 lesson): tranche 1 must not
            # open on an extreme deviation -- a level shift, not a spike
            # (AMD-1 opened tranche 1 at 10.57). The cap is on tranche 1
            # only: the ladder is sequential, so blocking tranche 1
            # blocks everything while flat, and a blanket cap would make
            # tranche 3 (level 7.0) unreachable -- it needs dev >= 7.0
            # and <= 7.0 at once. Once a position is open, the ladder
            # adds follow the levels normally.
            if (level_no == 1
                    and abs(dev) > self.cfg.entry_dev_cap_bps):
                self._add(s)
                return Signal(self.asset, "NONE", "-", dev, None,
                              thr_maker, mean,
                              f"deviation {dev:+.2f} bps exceeds entry "
                              f"cap {self.cfg.entry_dev_cap_bps:.2f} bps "
                              f"(tranche 1)")
            eff = self._effective_level(level_bps)
            if direction in (None, "SHORT"):
                if dev >= eff and (s.sell_e - mean) >= eff:
                    self._add(s)
                    return Signal(self.asset, "SHORT", "maker", dev, s.sell_e,
                                  eff, mean,
                                  f"1-min deviation +{dev:.2f} bps, tradeable "
                                  f"sell_e deviation +{s.sell_e - mean:.2f} bps, "
                                  f"both >= tranche {level_no} level {eff:.2f}",
                                  tranche=level_no,
                                  exit_level_bps=self._exit_level(level_bps))
            if direction in (None, "LONG"):
                if -dev >= eff and (mean - s.buy_e) >= eff:
                    if self.cfg.short_only:
                        self._add(s)
                        return Signal(self.asset, "NONE", "-", dev, None,
                                      eff, mean,
                                      f"LONG entry skipped: short-only "
                                      f"mode (1-min deviation {dev:.2f} "
                                      f"bps, tradeable buy_e deviation "
                                      f"{mean - s.buy_e:.2f} bps, tranche "
                                      f"{level_no} level {eff:.2f})",
                                      tranche=level_no)
                    self._add(s)
                    return Signal(self.asset, "LONG", "maker", dev, s.buy_e,
                                  eff, mean,
                                  f"1-min deviation {dev:.2f} bps, tradeable "
                                  f"buy_e deviation {mean - s.buy_e:.2f} bps, "
                                  f"both >= tranche {level_no} level {eff:.2f}",
                                  tranche=level_no,
                                  exit_level_bps=self._exit_level(level_bps))
            break  # only the lowest missing level is considered per tick
        self._add(s)
        if exit_blocked_reason is not None:
            return Signal(self.asset, "NONE", "-", dev, None, thr_maker,
                          mean, exit_blocked_reason)
        lowest = next((i + 1 for i, lv in enumerate(self.cfg.ladder_levels_bps)
                       if i + 1 not in self.tranches), None)
        return Signal(self.asset, "NONE", "-", dev, None, thr_maker, mean,
                      f"deviation {dev:+.2f} bps, below maker threshold "
                      f"{self._effective_level(self.cfg.ladder_levels_bps[lowest - 1]):.2f} "
                      f"(tranche {lowest})"
                      if lowest is not None else
                      f"deviation {dev:+.2f} bps, all tranches open")

    def _add(self, s: Sample) -> None:
        self.window.add(s.ts, s.mid)
        self.one_min.add(s.ts, s.mid)

    def mark_open_tranche(self, level_no: int, direction: str,
                          entry_basis: float, ts: float,
                          entry_mid: float | None = None,
                          entry_trade_e: float | None = None) -> None:
        """Record an open tranche (called by the bot when a pair's maker
        leg fills and the pair becomes OPEN). entry_trade_e is the
        tradeable spread (bps) locked at the fill -- sell_e for SHORT,
        buy_e for LONG -- the spread the exit rule measures narrowing
        against. entry_mid is the mid basis at the fill, kept for
        diagnostics only. None = unknown (legacy callers); the spread
        check then passes so an exit is never blocked by missing data."""
        level_bps = self.cfg.ladder_levels_bps[level_no - 1]
        self._exit_confirm.pop(level_no, None)
        self.tranches[level_no] = TrancheState(
            direction=direction, level_bps=level_bps,
            exit_level_bps=self._exit_level(level_bps),
            entry_basis=entry_basis, opened_ts=ts, entry_mid=entry_mid,
            entry_trade_e=entry_trade_e)

    def mark_closed_tranche(self, level_no: int) -> None:
        self.tranches.pop(level_no, None)
        self._exit_confirm.pop(level_no, None)

    def mark_open(self, direction: str, entry_basis: float, ts: float,
                  entry_mid: float | None = None,
                  entry_trade_e: float | None = None) -> None:
        """Backwards-compatible single-position API: opens tranche 1."""
        self.mark_open_tranche(1, direction, entry_basis, ts, entry_mid,
                               entry_trade_e)

    def mark_closed(self) -> None:
        """Backwards-compatible single-position API: clears all tranches."""
        self.tranches.clear()
        self._exit_confirm.clear()
