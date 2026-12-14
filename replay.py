"""Replay recorded samples through the SAME strategy + pair lifecycle as
the live bot, with fills simulated against reconstructed prices.

Purpose: prove the full chain (signal -> maker order -> fill -> hedge sized
by the ACTUAL maker position -> reconcile -> exit -> settle) end to end on
real recorded data, and measure what the strategy would have earned at the
configured thresholds. This is not a decision-grade backtest: the sample
window is short and gapped (see the dry-run report), and replay fills use
reconstructed prices -- but the chain logic is identical to the live bot.

Two P&L numbers are recorded per pair:
  net_usd        -- from simulated fill prices (reconstructed VWAPs).
  net_usd_bps_math -- from tradeable-basis math (entry basis - exit basis
                      - fees), the same formula as basis.backtest().
A large gap between them means the price reconstruction is distorting the
result; a small gap cross-validates the executor against backtest.py.

Usage:
  python3 replay.py --db ../arcus-entropy-spread/basis_lighter_rh.db \
      --assets NVDA,SNDK,AMD --hours 48 --threshold-maker 3.0
  python3 replay.py --backtest-only   # same data through basis.backtest
      # for cross-check, per threshold
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import backtest_asset, load_samples_ro
from execution import DryRunExecutor, PairManager, SampleMarketView
from risk import RiskConfig, RiskManager
from state import TradeJournal
from strategy import SignalEngine, StrategyConfig

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parent / "arcus-entropy-spread" / "basis_lighter_rh.db"


def replay_asset(asset: str, samples, cfg: dict, journal: TradeJournal,
                 risk: RiskManager) -> dict:
    """Feed one asset's samples through engine + pair manager."""
    strat = StrategyConfig(
        window_hours=float(cfg.get("strategy", {}).get("window_hours", 4.0)),
        min_window_minutes=float(cfg.get("strategy", {}).get("min_window_minutes", 30.0)),
        one_min_seconds=float(cfg.get("strategy", {}).get("one_min_seconds", 60.0)),
        one_min_min_samples=int(cfg.get("strategy", {}).get("one_min_min_samples", 5)),
        target_profit_bps=float(cfg.get("strategy", {}).get("target_profit_bps", 2.0)),
        adverse_selection_bps=float(cfg.get("strategy", {}).get("adverse_selection_bps", 1.0)),
        max_hold_hours=float(cfg.get("strategy", {}).get("max_hold_hours", 24.0)))
    engine = SignalEngine(asset, strat)
    executor = DryRunExecutor()
    pairs = PairManager(executor, {
        "per_leg_notional_usd": float(cfg.get("per_leg_notional_usd", 20.0)),
        "maker_window_sec": float(cfg.get("execution", {}).get("maker_window_sec", 300)),
        "maker_reprice_sec": float(cfg.get("execution", {}).get("maker_reprice_sec", 60)),
        "max_maker_reprices": int(cfg.get("execution", {}).get("max_maker_reprices", 3)),
        "taker_slippage_bps": float(cfg.get("execution", {}).get("taker_slippage_bps", 2.0)),
        "fees": cfg.get("fees_bps", {}),
    }, risk=risk)
    maker_signals = taker_signals = 0
    last_status: dict[str, str] = {}
    for s in samples:
        view = SampleMarketView(s)
        signal = engine.evaluate(s)
        if signal.direction in ("SHORT", "LONG") and signal.route == "maker":
            maker_signals += 1
            open_pairs = pairs.open_pairs()
            allowed, _ = risk.can_open(
                asset=asset, now=s.ts, open_pairs=len(open_pairs),
                pairs_for_asset=sum(1 for p in open_pairs if p.asset == asset),
                notional_usd=float(cfg.get("per_leg_notional_usd", 20.0)))
            if allowed:
                pair = pairs.open_pair(asset, signal.direction, "maker",
                                       view, s.ts, signal.entry_basis_bps)
                if pair is not None:
                    journal.record_pair(pair, dry_run=True)
        elif signal.direction in ("SHORT", "LONG"):
            taker_signals += 1
        elif signal.direction == "EXIT":
            for pair in pairs.open_pairs():
                if pair.asset == asset and pair.status == "OPEN":
                    pairs.request_close(pair, view, s.ts, signal.reason)
                elif pair.asset == asset and pair.status == "OPENING_MAKER":
                    executor.cancel(pair.maker_order_id)
                    pair.status = "ABORTED"
                    pair.log("exit signal while maker resting; aborted")
        # Stop-loss on unrealised P&L.
        for pair in pairs.open_pairs():
            if pair.asset != asset or pair.status != "OPEN":
                continue
            unreal = pairs.unrealised_bps(pair, s)
            if unreal is None:
                continue
            unreal_usd = unreal * pair.qty * view.mid_price(asset) / 10_000
            breached, why = risk.check_pair_loss(unreal_usd)
            if breached:
                pairs.request_close(pair, view, s.ts, f"stop-loss: {why}")

        def _taker_ok(pair, _s=s) -> bool:
            mean = engine.window.mean
            mean1m = engine.one_min.mean
            if mean is None or mean1m is None:
                return False
            thr = engine.cfg.taker_threshold_bps
            dev = mean1m - mean
            if pair.direction == "SHORT":
                return dev >= thr and (_s.sell_e - mean) >= thr
            return -dev >= thr and (mean - _s.buy_e) >= thr

        pairs.on_tick(view, s.ts, _taker_ok)
        pairs.reconcile()
        pairs.rescue_orphans(view, s.ts)
        for pair in list(pairs.pairs.values()):
            if last_status.get(pair.pair_id) == pair.status:
                continue
            last_status[pair.pair_id] = pair.status
            journal.record_pair(pair, dry_run=True)
            # Independent P&L cross-check, from the RECORDED tradeable basis
            # only (no reconstructed prices): SHORT pays entry sell_e and
            # exits at buy_e; LONG the reverse. Compare with net_usd, which
            # comes from simulated fill prices.
            if pair.status == "CLOSED" and pair.net_usd_bps_math is None \
                    and pair.entry_basis_bps is not None:
                exit_basis = s.buy_e if pair.direction == "SHORT" else s.sell_e
                if pair.direction == "SHORT":
                    math_bps = pair.entry_basis_bps - exit_basis
                else:
                    math_bps = exit_basis - pair.entry_basis_bps
                entry_fee = (2.25 if pair.route == "taker" else 0.0)
                exit_fee = 2.25 if pair.exit_arcus_taker else 0.0
                math_bps -= entry_fee + exit_fee
                pair.net_usd_bps_math = (math_bps * pair.qty
                                         * view.mid_price(asset) / 10_000)
                journal.record_pair(pair, dry_run=True)
    closed = [p for p in pairs.pairs.values() if p.status == "CLOSED"]
    return {
        "asset": asset, "samples": len(samples),
        "maker_signals": maker_signals, "taker_signals": taker_signals,
        "pairs_opened": len(pairs.pairs),
        "closed": len(closed),
        "open_at_end": sum(1 for p in pairs.pairs.values()
                           if p.status in ("OPEN", "OPENING_MAKER", "CLOSING_MAKER")),
        "aborted": sum(1 for p in pairs.pairs.values() if p.status == "ABORTED"),
        "rescued": sum(1 for p in pairs.pairs.values() if p.status == "RESCUED"),
        "needs_review": sum(1 for p in pairs.pairs.values()
                            if p.status == "NEEDS_REVIEW"),
        "net_usd": sum(p.net_usd or 0 for p in closed),
        "net_usd_bps_math": sum(p.net_usd_bps_math or 0 for p in closed),
        "net_bps": sum(p.net_bps or 0 for p in closed),
        "avg_net_bps": (sum(p.net_bps or 0 for p in closed) / len(closed)
                        if closed else None),
        "win_rate": (sum(1 for p in closed if (p.net_usd or 0) > 0) / len(closed)
                     if closed else None),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay recorded samples through the bot")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--assets", default="NVDA,SNDK,AMD,SPY,AAPL,CRCL,QQQ")
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--journal", default=str(HERE / "replay.db"))
    ap.add_argument("--backtest-only", action="store_true",
                    help="same data through basis.backtest for cross-check")
    args = ap.parse_args(argv)

    with open(args.config) as f:
        cfg = json.load(f)
    assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()]
    since = time.time() - args.hours * 3600
    db_path = Path(args.db)
    results = []
    if args.backtest_only:
        from basis import ROUND_TRIP_TAKER_BPS
        for asset in assets:
            samples = load_samples_ro(db_path, asset, since)
            if not samples:
                print(f"{asset}: no samples in the window", file=sys.stderr)
                continue
            # Maker route costs ~0 in fees; the backtest charges the fee
            # explicitly, so run it with 0.0 (maker) and 4.50 (taker).
            for fee, label in ((0.0, "maker-0bps"), (ROUND_TRIP_TAKER_BPS, "taker-4.5bps")):
                res = backtest_asset(samples, window_hours=4.0,
                                     fee_bps_round_trip=fee, delay_sec=5.0)
                print(f"{asset} [{label}] samples={res['samples']} "
                      f"hours={res['hours']:.1f} mid_mean={res['mid_mean']:.2f} "
                      f"mid_sd={res['mid_sd']:.2f} cross_cost={res['cross_cost']:.2f}")
                for row in res["rows"]:
                    print(f"    thr {row['threshold']:>5.1f} bps: trades={row['trades']:>3} "
                          f"avg={row['avg_net_bps'] if row['avg_net_bps'] is None else round(row['avg_net_bps'], 2)} "
                          f"win={row['win_rate'] if row['win_rate'] is None else round(row['win_rate'], 2)} "
                          f"total={row['total_net_bps']:.1f} hold={row['avg_hold_min']}")
                best = res["best"]
                print(f"    best: {best}")
        return 0

    journal = TradeJournal(Path(args.journal))
    risk = RiskManager(RiskConfig(**cfg.get("risk", {})))
    for asset in assets:
        samples = load_samples_ro(db_path, asset, since)
        if not samples:
            print(f"{asset}: no samples in the window", file=sys.stderr)
            continue
        res = replay_asset(asset, samples, cfg, journal, risk)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
    print(json.dumps({"journal": journal.summary()}, ensure_ascii=False))
    journal.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
