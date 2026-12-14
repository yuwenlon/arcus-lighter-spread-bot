#!/usr/bin/env python3
"""Deterministic testnet rehearsal for the Arcus-Lighter RH spread bot.

Drives the LiveExecutor directly against BOTH testnets (no mainnet, ever):
  1. preflight (Arcus whitelist, Lighter auth + account, balances, minimums)
  2. Arcus maker: place at the touch -> verify it rests in open orders ->
     cancel -> verify it is gone (proves signing, placement, reads, cancel)
  3. Arcus taker: market buy a tiny qty -> verify position -> market close
     -> verify flat (proves market placement, position reads, close, P&L)
  4. Lighter taker: same round trip + get_order_fill_avg (proves the
     Lighter close fill price is recoverable for P&L accounting)
  5. a few Bot cycles in rehearsal mode (proves the full stack wires)

Usage: python3 rehearse_testnet.py --config config.testnet.json --confirm
Writes rehearsal_report.json next to this script. Exits 0 only when every
step passed. Requires --confirm so it never runs by accident.

The Lighter testnet key must exist first (config lighter.api_key_index /
key_path); until then step 1 reports the blocker and the script stops.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from books import Fetcher, resolve_arcus_symbols, resolve_lighter_ids, sample_once  # noqa: E402
from bot import build_live_executor, run_preflight  # noqa: E402
from execution import BUY, SELL  # noqa: E402

SYMBOL = "SOL"  # cheapest testnet perp on both venues (small notionals)
REPORT = Path(__file__).resolve().parent / "rehearsal_report.json"


def step(report, name, ok, detail=""):
    report.append({"step": name, "ok": bool(ok), "detail": str(detail)[:500]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.testnet.json")
    ap.add_argument("--confirm", action="store_true",
                    help="required: acknowledge this places testnet orders")
    args = ap.parse_args(argv)
    if not args.confirm:
        print("refusing: pass --confirm to place testnet orders", file=sys.stderr)
        return 2
    report: list[dict] = []
    config = json.loads(Path(args.config).read_text())
    arcus_url = (config.get("arcus", {}).get("base_url") or "")
    lighter_net = (config.get("lighter", {}).get("network") or "")
    if "testnet" not in arcus_url or lighter_net != "robinhood-testnet":
        print("refusing: config is not testnet-only", file=sys.stderr)
        return 2
    assets = list(config.get("assets") or [SYMBOL])
    if SYMBOL not in assets:
        assets = [SYMBOL]

    # 1. Preflight: keys, whitelist, auth, balances, minimums.
    sampling = config.get("sampling", {})
    fetcher = Fetcher(None, arcus_api=sampling.get("arcus_api_url") or None,
                      lighter_api=sampling.get("lighter_api_url") or None)
    blockers = run_preflight(config, fetcher, assets)
    if blockers:
        step(report, "preflight", False, "; ".join(blockers))
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return 2
    step(report, "preflight", True, "Arcus whitelist + Lighter auth OK")

    arcus_map = resolve_arcus_symbols(fetcher, assets)
    lighter_map = resolve_lighter_ids(fetcher, assets)
    ex = build_live_executor(config, arcus_map, lighter_map)
    try:
        ex.start()
    except Exception as exc:  # noqa: BLE001
        step(report, "executor.start", False, exc)
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return 2
    step(report, "executor.start", True, "positions + open orders synced, flat")

    from execution import BookMarketView  # noqa: E402

    # Live books for pricing (testnet, $500 notional VWAP).
    rows = sample_once(fetcher, arcus_map, lighter_map, assets, 500.0)
    if SYMBOL not in rows:
        step(report, "live books", False, "testnet book fetch failed / thin")
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return 1
    lb, ab = rows[SYMBOL]["lighter_book"], rows[SYMBOL]["arcus_book"]
    view = BookMarketView({SYMBOL: (lb, ab)})
    mid = (lb.best_bid + lb.best_ask) / 2 if lb.best_bid else 0.0
    qty = max(5.0 / mid * 1.5, 0.05) if mid else 0.05
    qty = round(qty, 2)
    now = time.time()

    # 2. Arcus maker place -> rests -> cancel -> gone.
    maker = ex.place_maker("arcus", SYMBOL, BUY, qty,
                           view.arcus_best_bid(SYMBOL), now)
    ok = maker.status in ("NEW", "FILLED")
    step(report, "arcus maker place", ok,
         f"{maker.order_id} {maker.status} qty={qty}")
    if not ok:
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        return 1
    if maker.status == "NEW":
        open_rows = ex._arcus.get_open_orders(f"{SYMBOL}-USD")
        seen = any(str(r.get("order_id")) == str(maker.order_id)
                   or str(r.get("clientId")) in str(maker.order_id)
                   for r in open_rows)
        step(report, "arcus maker rests in open orders", seen,
             f"{len(open_rows)} open")
        ex._arcus.cancel_order(f"{SYMBOL}-USD", str(maker.order_id))
        time.sleep(2)
        open_rows = ex._arcus.get_open_orders(f"{SYMBOL}-USD")
        gone = not any(str(r.get("order_id")) == str(maker.order_id)
                       for r in open_rows)
        step(report, "arcus maker cancel", gone, "cancelled")
    else:
        step(report, "arcus maker rests in open orders", True,
             "filled immediately at the touch (market crossed it)")
        step(report, "arcus maker cancel", True, "n/a, already filled")

    # 3. Arcus taker round trip.
    taker = ex.place_taker("arcus", SYMBOL, BUY, qty, view, time.time())
    step(report, "arcus taker buy", taker.status == "FILLED",
         f"{taker.order_id} avg={taker.avg_price}")
    if taker.status == "FILLED":
        pos = ex.get_position("arcus", SYMBOL)
        step(report, "arcus position after buy", abs(pos.qty - qty) < 1e-9,
             f"qty={pos.qty}")
        close = ex.market_close("arcus", SYMBOL, qty, view, time.time())
        step(report, "arcus market close", close.status == "FILLED",
             f"{close.order_id} avg={close.avg_price}")
        pos = ex.get_position("arcus", SYMBOL)
        step(report, "arcus flat after close", abs(pos.qty) < 1e-9,
             f"qty={pos.qty}")

    # 4. Lighter taker round trip + fill-price recovery.
    ltaker = ex.place_taker("lighter_rh", SYMBOL, BUY, qty, view, time.time())
    step(report, "lighter taker buy", ltaker.status == "FILLED",
         f"{ltaker.order_id} avg={ltaker.avg_price}")
    if ltaker.status == "FILLED":
        pos = ex.get_position("lighter_rh", SYMBOL)
        step(report, "lighter position after buy", abs(pos.qty - qty) < 1e-9,
             f"qty={pos.qty}")
        lclose = ex.market_close("lighter_rh", SYMBOL, qty, view, time.time())
        step(report, "lighter market close", lclose.status == "FILLED",
             f"{lclose.order_id} avg={lclose.avg_price}")
        pos = ex.get_position("lighter_rh", SYMBOL)
        step(report, "lighter flat after close", abs(pos.qty) < 1e-9,
             f"qty={pos.qty}")
        step(report, "lighter close fill price recovered",
             lclose.avg_price is not None,
             f"avg={lclose.avg_price}")

    # 5. A few full Bot cycles in rehearsal mode (no signal expected; the
    # point is the stack runs end to end without exceptions).
    from bot import Bot, parse_args  # noqa: E402
    bot_args = parse_args(["--config", args.config, "--live", "--rehearsal",
                           "--i-understand-live", "--cycles", "3",
                           "--interval", "10", "--no-proxy"])
    try:
        bot = Bot(config, assets, bot_args)
        for _ in range(3):
            bot.run_cycle()
        step(report, "bot cycles (3x)", True, "no exceptions")
    except Exception as exc:  # noqa: BLE001
        step(report, "bot cycles (3x)", False, exc)

    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    failed = [r for r in report if not r["ok"]]
    print(f"rehearsal: {len(report) - len(failed)}/{len(report)} steps passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
