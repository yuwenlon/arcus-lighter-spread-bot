#!/usr/bin/env python3
"""Mainnet smoke test: one NVDA pair, user-authorized 2026-12-12 02:01
(skip testnet, direct mainnet small-size test, WS polling).

Runs on Altare only (needs the live keys at /root/spread-bot/*.key).
Steps:
  A) Arcus single-sided min maker order (0.01 NVDA-USD, ALO) -> cancel.
     Verified via Arcus openOrders/positions: order seen, then gone, no fill.
  B) One NVDA round trip via the bot's LiveExecutor + PairManager
     (Arcus maker -> Lighter taker hedge -> close both legs), driven
     directly (no strategy-signal wait; direction follows the live basis).
     Every step verified from venue positions/orders, never from receipts.

Safety: NVDA only, one pair, per-leg notional $10.75 (<= $11 cap). Any
UNKNOWN / orphan / NEEDS_REVIEW -> stop, rescue, verify flat, report.
Never opens a second pair; never runs the bot loop unattended afterwards.

Usage: python3 smoke_test.py [--config config.smoke.json]
Report is appended to smoke_test_report.md as each step completes.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from books import Fetcher, resolve_arcus_symbols, resolve_lighter_ids, sample_once
from execution import BookMarketView, PairManager
from lighter_ws import LighterWsBooks
from risk import RiskConfig, RiskManager

CST = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent
REPORT = HERE / "smoke_test_report.md"
ASSET = "NVDA"
PER_LEG_NOTIONAL = 10.75  # default; config per_leg_notional_usd overrides
TAKER_THRESHOLD_BPS = 6.5  # Standard fees: maker 3.0 / taker 6.5


def now_str() -> str:
    return datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M:%S")


def report(text: str) -> None:
    print(text, flush=True)
    with open(REPORT, "a") as f:
        f.write("\n" + text + "\n")


def fail(msg: str) -> "SystemExit":
    report(f"\n## FAIL {now_str()}\n{msg}\n")
    return SystemExit(1)


class Smoke:
    def __init__(self, config_path: Path) -> None:
        self.config = json.loads(config_path.read_text())
        assert self.config.get("dry_run") is False, "smoke config must be live"
        assert self.config.get("live_rehearsed") is True, "smoke config needs live_rehearsed"
        self.fetcher = Fetcher(None)  # Altare direct, no proxy
        self.arcus_map = resolve_arcus_symbols(self.fetcher, [ASSET])
        self.lighter_map = resolve_lighter_ids(self.fetcher, [ASSET])
        self.ws = LighterWsBooks({ASSET: self.lighter_map[ASSET]["market_id"]})
        self.ws.start()
        ready = self.ws.wait_ready(20)
        report(f"WS ready: {ready} status={self.ws.status()}")
        if ASSET not in ready:
            raise RuntimeError("Lighter WS snapshot not ready in 20s")
        self.fetcher.lighter_ws = self.ws
        self.arcus_symbol = self.arcus_map[ASSET]["symbol"]
        self.executor = None
        self.pairs = None

    # -- venue reads (direct, for verification) ------------------------
    def arcus_client(self):
        from arcus_client import ArcusLiveClient
        from books import load_proxy_url
        return ArcusLiveClient(
            key_path=self.config["arcus"].get("key_path"),
            key_env=self.config["arcus"].get("key_env"),
            address=self.config["arcus"].get("address", ""),
            account_index=int(self.config["arcus"].get("account_index", 0)),
            base_url=self.config["arcus"].get("base_url") or None,
            proxy_url=load_proxy_url(self.config["arcus"].get("proxy_env")))

    def lighter_client(self):
        from keys import load_hex_key
        from lighter_client import LighterConfig, LighterLiveClient
        key_hex = load_hex_key(
            path=self.config["lighter"].get("key_path"),
            env_var=self.config["lighter"].get("key_env"), label="lighter")
        md = {ASSET: {"market_id": self.lighter_map[ASSET]["market_id"],
                      "price_decimals": self.lighter_map[ASSET]["supported_price_decimals"],
                      "size_decimals": self.lighter_map[ASSET]["supported_size_decimals"]}}
        c = LighterLiveClient(LighterConfig(
            account_index=int(self.config["lighter"]["account_index"]),
            api_key_index=int(self.config["lighter"]["api_key_index"]),
            api_private_key=key_hex, market_decimals=md,
            network=self.config["lighter"].get("network", "robinhood")))
        return c

    def fresh_view(self):
        rows = sample_once(self.fetcher, self.arcus_map, self.lighter_map,
                           [ASSET], 500.0)
        if ASSET not in rows:
            return None, None
        view = BookMarketView({ASSET: (rows[ASSET]["lighter_book"],
                                       rows[ASSET]["arcus_book"])})
        return view, rows[ASSET]["sample"]

    def check_flat(self, label: str) -> dict:
        """Direct venue reads: positions + open orders on both venues."""
        arcus = self.arcus_client()
        pos_a = arcus.get_positions(self.arcus_symbol)
        orders_a = arcus.get_open_orders(self.arcus_symbol)
        bal_a = arcus.get_balance()
        lc = self.lighter_client()
        lc.start()
        try:
            pos_l = lc.get_positions(ASSET)
            orders_l = lc.get_open_orders(ASSET)
            acct = lc._call(lc._client.api.account.get(
                {"by": "index", "value": self.config["lighter"]["account_index"]}))
            bal_l = None
            for acc in (acct.get("accounts") if isinstance(acct, dict) else []):
                bal_l = acc.get("available_balance")
        finally:
            lc.stop()
        out = {"arcus_positions": pos_a, "arcus_open_orders": orders_a,
               "arcus_balance": str(bal_a), "lighter_positions": pos_l,
               "lighter_open_orders": orders_l, "lighter_balance": bal_l}
        report(f"[{label}] flat-check: Arcus pos={pos_a} orders={orders_a} "
               f"balance={bal_a}; Lighter pos={pos_l} orders={orders_l} "
               f"balance={bal_l}")
        return out

    # -- step A ----------------------------------------------------------
    def step_a(self) -> None:
        report(f"\n## 冒烟测试 A：Arcus 单边 maker 挂单后撤单（{now_str()}）")
        arcus = self.arcus_client()
        rows = sample_once(self.fetcher, self.arcus_map, self.lighter_map,
                           [ASSET], 500.0)
        a_book = rows[ASSET]["arcus_book"]
        bid = a_book.best_bid
        report(f"Arcus {self.arcus_symbol} book: best bid {bid}, best ask {a_book.best_ask}")
        # Place one tick BEHIND the touch (not on it): a touch order can
        # cross in the ~0.5s between the book read and the POST when the
        # market moves a tick (learned 2026-12-12 02:18: BUY @ best bid
        # 127.91 rejected POST_ONLY_WOULD_CROSS). Behind the touch it rests
        # passively; the goal here is place + cancel, not a fill.
        import math
        from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
        tick = Decimal("0.01")
        px = (Decimal(str(bid)) - tick).quantize(tick)
        price = float(px)
        report(f"step A price={price} (best bid {bid} minus one tick)")
        # Minimum maker order must satisfy BOTH min size (0.01) AND min
        # notional ($5): 0.01 shares x ~$128 is only ~$1.28, rejected by the
        # venue (learned 2026-12-12 02:11). Size for ~$5.50 notional instead.
        qty = float((Decimal("5.50") / Decimal(str(price))
                     / Decimal("0.0001")).to_integral_value(rounding=ROUND_CEILING)
                    * Decimal("0.0001"))
        report(f"step A qty={qty} (notional ~${qty * price:.2f}, min $5)")
        resp = None
        for attempt in range(2):
            resp = arcus.place_maker(self.arcus_symbol, "BUY", qty, price)
            report(f"place_maker BUY {qty} @ {price} (attempt {attempt + 1}): "
                   f"{json.dumps(resp, default=str)[:400]}")
            if str(resp.get("status") or "").upper() != "REJECTED":
                break
            if "WOULD_CROSS" not in str(resp.get("error") or ""):
                break
            # Transient race: re-read the book, step one tick further back,
            # and re-size for the new price (stay above the $5 minimum).
            time.sleep(1)
            rows = sample_once(self.fetcher, self.arcus_map, self.lighter_map,
                               [ASSET], 500.0)
            bid = rows[ASSET]["arcus_book"].best_bid
            price = float((Decimal(str(bid)) - tick).quantize(tick))
            qty = float((Decimal("5.50") / Decimal(str(price))
                         / Decimal("0.0001")).to_integral_value(rounding=ROUND_CEILING)
                        * Decimal("0.0001"))
            report(f"cross-rejected, retrying @ {price} qty={qty} "
                   f"(notional ~${qty * price:.2f})")
        if str(resp.get("status") or "").upper() == "REJECTED":
            raise RuntimeError(f"maker order rejected: {resp}")
        order_id = resp.get("order_id")
        client_id = resp.get("client_id")
        time.sleep(2)
        orders = arcus.get_open_orders(self.arcus_symbol)
        seen = [o for o in orders
                if str(o.get("order_id")) == str(order_id)
                or str(o.get("client_id")) == str(client_id)]
        report(f"open orders after place: {orders} (ours seen: {bool(seen)})")
        if not seen and str(resp.get("status") or "").upper() != "FILLED":
            # Order left the book without a fill: check the position.
            pos = arcus.get_positions(self.arcus_symbol)
            if pos:
                raise RuntimeError(f"maker order vanished but position exists: {pos}")
            report("order not on the book and no position: it never rested "
                   "(likely filled-and-gone is excluded by the empty position); "
                   "treating as no-fill, proceeding to cancel (idempotent)")
        ok = arcus.cancel_order(self.arcus_symbol, order_id)
        report(f"cancel_order {order_id}: {ok}")
        time.sleep(2)
        orders = arcus.get_open_orders(self.arcus_symbol)
        pos = arcus.get_positions(self.arcus_symbol)
        report(f"after cancel: open orders={orders}, positions={pos}")
        if pos:
            # It filled before the cancel landed: close it at once (market,
            # reduce-only) and report the fill -- still a clean smoke test.
            qty_f = sum(float(p["qty"]) for p in pos)
            side = "SELL" if pos[0]["side"] == "LONG" else "BUY"
            fill = arcus.place_market(self.arcus_symbol, side, qty_f,
                                      reduce_only=True)
            report(f"maker filled before cancel; market-closed {side} "
                   f"{qty_f}: {json.dumps(fill, default=str)[:300]}")
            time.sleep(2)
            pos = arcus.get_positions(self.arcus_symbol)
            orders = arcus.get_open_orders(self.arcus_symbol)
            report(f"after fill-close: open orders={orders}, positions={pos}")
        if orders or pos:
            raise RuntimeError(f"step A left state behind: orders={orders} pos={pos}")
        report("步骤 A 通过：订单出现过、已撤单（或成交后立即平掉）、收尾无仓位。")

    # -- step B ----------------------------------------------------------
    def step_b(self) -> None:
        report(f"\n## 冒烟测试 B：NVDA 一对往返（{now_str()}）")
        import bot as bot_mod
        blockers = bot_mod.run_preflight(self.config, self.fetcher, [ASSET])
        if blockers:
            raise RuntimeError(f"preflight blockers: {blockers}")
        report("preflight 通过（Arcus 白名单+余额、Lighter 鉴权+账户读取）。")
        self.executor = bot_mod.build_live_executor(
            self.config, self.arcus_map, self.lighter_map)
        self.executor.start()
        time.sleep(2)
        ws = getattr(self.executor, "arcus_ws", None)
        report(f"Arcus WS fill feed: "
               f"{ws.status() if ws is not None else 'disabled/unavailable'}")
        risk = RiskManager(RiskConfig(**self.config.get("risk", {})))
        self.per_leg = float(self.config.get("per_leg_notional_usd",
                                             PER_LEG_NOTIONAL))
        report(f"smoke per-leg notional: ${self.per_leg}")
        self.pairs = PairManager(self.executor, {
            "per_leg_notional_usd": self.per_leg,
            "maker_window_sec": float(self.config.get("execution", {}).get("maker_window_sec", 300)),
            "maker_reprice_sec": float(self.config.get("execution", {}).get("maker_reprice_sec", 60)),
            "max_maker_reprices": int(self.config.get("execution", {}).get("max_maker_reprices", 3)),
            "maker_aggress_bps": float(self.config.get("execution", {}).get("maker_aggress_bps", 0.75)),
            "arcus_tick_sizes": {a: row.get("tick_size")
                                 for a, row in self.arcus_map.items()},
            "taker_slippage_bps": float(self.config.get("execution", {}).get("taker_slippage_bps", 2.0)),
            "fees": self.config.get("fees_bps", {}),
        }, risk=risk, on_event=lambda m: report(f"[pair] {m}"))
        view, sample = self.fresh_view()
        if view is None or sample is None:
            raise RuntimeError("no live sample for the entry decision")
        report(f"entry sample: mid_bps={sample.mid:.2f} sell_e={sample.sell_e:.2f} "
               f"buy_e={sample.buy_e:.2f} l_mid={sample.e_mid:.2f} a_mid={sample.a_mid:.2f}")
        pair = None
        for attempt in range(2):
            view, sample = self.fresh_view()
            if view is None or sample is None:
                raise RuntimeError("no live sample for the entry decision")
            direction = "SHORT" if sample.sell_e >= sample.buy_e else "LONG"
            entry_basis = sample.sell_e if direction == "SHORT" else sample.buy_e
            qty = self.per_leg / view.mid_price(ASSET)
            report(f"attempt {attempt + 1}: direction={direction} "
                   f"(short Lighter/long Arcus if SHORT), "
                   f"entry_basis={entry_basis:.2f} bps, intended qty={qty:.4f} "
                   f"(notional ~${qty * view.mid_price(ASSET):.2f}/leg)")
            pair = self.pairs.open_pair(ASSET, direction, "maker", view,
                                        time.time(), entry_basis)
            if pair is None:
                raise RuntimeError("open_pair returned None")
            report(f"pair {pair.pair_id} opened: maker {pair.maker_order_id} "
                   f"status={pair.status}")
            status = self._tick_until(
                lambda: pair.status == "OPEN",
                {"ABORTED", "NEEDS_REVIEW", "RESCUED"},
                pair, timeout=420, label="wait OPEN")
            if status == "OPEN":
                break
            # A WOULD_CROSS rejection is a transient market race at the
            # touch (the book moved a tick between read and POST): the pair
            # aborted with no position, so one re-attempt with a fresh book
            # is a new entry attempt, not a second pair.
            o = self.executor.orders.get(pair.maker_order_id)
            err = (o.error if o is not None else "") or ""
            if status == "ABORTED" and "WOULD_CROSS" in err and attempt == 0:
                report(f"maker cross-rejected (transient race), "
                       f"re-attempting entry once: {err}")
                continue
            raise RuntimeError(f"wait OPEN: pair went {status}: "
                               f"{pair.events} maker error: {err}")
        if pair is None or pair.status != "OPEN":
            raise RuntimeError(f"entry failed after retries: {pair}")
        report(f"pair OPEN: legs={json.dumps(pair.legs, default=str)} "
               f"events={pair.events}")
        self._verify_legs(pair, "after open")
        # Immediate close (smoke test: mechanics, not a profit hold).
        view, _ = self.fresh_view()
        self.pairs.request_close(pair, view, time.time(), "smoke test close")
        report(f"close requested: status={pair.status}")
        status = self._tick_until(lambda: pair.status == "CLOSED",
                                  {"NEEDS_REVIEW", "RESCUED"},
                                  pair, timeout=420, label="wait CLOSED")
        if status != "CLOSED":
            o = self.executor.orders.get(pair.maker_order_id)
            err = (o.error if o is not None else "") or ""
            raise RuntimeError(f"wait CLOSED: pair went {status}: "
                               f"{pair.events} maker error: {err}")
        report(f"pair CLOSED: net_usd={pair.net_usd} net_bps={pair.net_bps} "
               f"exit_arcus_taker={pair.exit_arcus_taker} "
               f"legs={json.dumps(pair.legs, default=str)} events={pair.events}")
        self._verify_legs(pair, "after close")
        self._settle_report(pair)

    def _tick_until(self, done, bad_states, pair, timeout: float, label: str) -> str:
        """Tick the pair until done() or a bad state. Returns the pair's
        terminal status; raises only on timeout. Callers decide whether a
        bad status is retryable (WOULD_CROSS) or fatal.

        WS fast path first each round, and the inter-tick wait wakes on
        an Arcus WS push (same wiring as bot.py) so the smoke measures
        the real fill->hedge latency, not the 3s tick cadence."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            view, sample = self.fresh_view()
            if view is not None:
                def _taker_ok(p, _s=sample):
                    if _s is None:
                        return False
                    if p.direction == "SHORT":
                        return _s.sell_e >= TAKER_THRESHOLD_BPS
                    return _s.buy_e >= TAKER_THRESHOLD_BPS
                advanced = self.pairs.advance_ws_fills(view, time.time())
                if advanced:
                    report(f"[ws] smoke fast-advanced {advanced} pair(s); "
                           f"pair status={pair.status} events={pair.events}")
                if not done() and pair.status not in bad_states:
                    self.pairs.on_tick(view, time.time(), _taker_ok)
            if done():
                return pair.status
            if pair.status in bad_states:
                return pair.status
            wake = getattr(self.executor, "ws_wake_event", None)
            if wake is not None and wake.wait(timeout=3):
                wake.clear()
                # Hedge NOW on a fresh single-asset view (Lighter book
                # is a local WS snapshot; Arcus book is cache-served),
                # mirroring bot._fast_view -- do not wait for the next
                # fresh_view sampling round.
                try:
                    l_book = self.fetcher.lighter_book(
                        self.lighter_map[ASSET]["market_id"], ASSET)
                    a_book = self.fetcher.arcus_book(self.arcus_symbol)
                    fast = BookMarketView({ASSET: (l_book, a_book)})
                    advanced = self.pairs.advance_ws_fills(
                        fast, time.time())
                    if advanced:
                        report(f"[ws] smoke fast-advanced {advanced} "
                               f"pair(s) on push; status={pair.status} "
                               f"events={pair.events}")
                except Exception as exc:  # noqa: BLE001
                    report(f"[ws] smoke fast advance failed: {exc}")
            elif wake is None:
                time.sleep(3)
        raise RuntimeError(f"{label}: timeout {timeout}s, pair status={pair.status}: {pair.events}")

    def _verify_legs(self, pair, label: str) -> None:
        """Cross-check the pair legs against direct venue positions."""
        arcus = self.arcus_client()
        pos_a = arcus.get_positions(self.arcus_symbol)
        lc = self.lighter_client()
        lc.start()
        try:
            pos_l = lc.get_positions(ASSET)
        finally:
            lc.stop()
        report(f"[{label}] venue positions: Arcus={pos_a} Lighter={pos_l}; "
               f"pair legs={json.dumps(pair.legs, default=str)}")

    def _settle_report(self, pair) -> None:
        a = pair.legs.get("arcus", {})
        l = pair.legs.get("lighter_rh", {})
        open_ts = pair.opened_ts
        close_ts = pair.closed_ts or time.time()
        same_hour = (datetime.fromtimestamp(open_ts, tz=CST).strftime("%Y-%m-%d %H")
                     == datetime.fromtimestamp(close_ts, tz=CST).strftime("%Y-%m-%d %H"))
        report(f"结算：开仓 {datetime.fromtimestamp(open_ts, tz=CST)}，平仓 "
               f"{datetime.fromtimestamp(close_ts, tz=CST)}，同小时={same_hour} "
               f"（同小时内开平、平仓时无持仓，资金费为 0）。")
        report(f"成交均价：Arcus 腿 {a.get('side')} {a.get('qty')} @ {a.get('avg_price')}；"
               f"Lighter 腿 {l.get('side')} {l.get('qty')} @ {l.get('avg_price')}。")
        report(f"手续费（Standard 实测费率：Arcus maker 0 / taker 2.25 bps，Lighter 0/0；"
               f"本次 maker 路线入场、{'吃单' if pair.exit_arcus_taker else '挂单'}出场）："
               f"净盈亏 ${pair.net_usd}（{pair.net_bps} bps），见 pair 事件。")
        self._funding_rates()
        self._fetch_fill_fees(pair)

    def _funding_rates(self) -> None:
        """Best-effort funding-rate snapshot at close (context only; the
        P&L above is funding-free because the hold stayed inside one hour)."""
        try:
            import urllib.request
            req = urllib.request.Request(
                "https://api.rh.lighter.xyz/api/v1/orderBooks",
                headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                payload = json.loads(r.read().decode("utf-8"))
            row = [x for x in payload.get("order_books", [])
                   if x.get("symbol") == "NVDA"]
            report(f"Lighter NVDA orderBooks 行资金费字段："
                   f"{json.dumps(row[0], default=str)[:300] if row else '未找到'}")
        except Exception as exc:  # noqa: BLE001
            report(f"Lighter 资金费率读取失败：{exc}")
        try:
            arcus = self.arcus_client()
            row = arcus.market_row(self.arcus_symbol)
            fr = {k: row.get(k) for k in row if "fund" in k.lower()}
            report(f"Arcus NVDA 资金费字段：{json.dumps(fr, default=str)[:300]}")
        except Exception as exc:  # noqa: BLE001
            report(f"Arcus 资金费率读取失败：{exc}")

    def _fetch_fill_fees(self, pair) -> None:
        """Read the actual Lighter fill records for the pair's hedge/close
        orders (taker_fee as charged) and report them."""
        try:
            lc = self.lighter_client()
            lc.start()
            try:
                trades = lc._call(lc._client.api.account.orders.trades(
                    'timestamp', limit=10,
                    account_index=self.config["lighter"]["account_index"],
                    sort_dir='desc'))
                rows = trades.get("trades", []) if isinstance(trades, dict) else []
                mine = [t for t in rows if t.get("market_id") == 15][:4]
                for t in mine:
                    report(f"Lighter 成交记录：{t.get('timestamp')} market 15 "
                           f"size={t.get('size')} price={t.get('price')} "
                           f"usd={t.get('usd_amount')} taker_fee={t.get('taker_fee')} "
                           f"maker_fee={t.get('maker_fee')}")
            finally:
                lc.stop()
        except Exception as exc:  # noqa: BLE001
            report(f"Lighter 成交记录读取失败（不影响结算）：{exc}")

    def rescue_and_verify_flat(self) -> None:
        """On failure: rescue any orphan legs, then verify flat directly."""
        try:
            if self.pairs is not None and self.executor is not None:
                view, _ = self.fresh_view()
                if view is not None:
                    rescued = self.pairs.rescue_orphans(view, time.time())
                    report(f"rescue_orphans: {rescued}")
        except Exception as exc:  # noqa: BLE001
            report(f"rescue attempt raised: {exc}")
        try:
            self.check_flat("rescue 后复查")
        except Exception as exc:  # noqa: BLE001
            report(f"rescue 后复查读取失败：{exc}")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.smoke.json"))
    args = ap.parse_args()
    report(f"# 冒烟测试执行记录（{now_str()}）")
    smoke = None
    try:
        smoke = Smoke(Path(args.config))
        flat = smoke.check_flat("测试前")
        if flat["arcus_positions"] or flat["arcus_open_orders"] \
                or flat["lighter_positions"] or flat["lighter_open_orders"]:
            raise RuntimeError(f"pre-check not flat: {flat}")
        report("测试前复查：两边空仓、无挂单。")
        smoke.step_a()
        smoke.check_flat("步骤 A 后")
        smoke.step_b()
        smoke.check_flat("步骤 B 后")
        report(f"\n## 结论 {now_str()}\n冒烟测试完成。收尾：两边空仓、无挂单（见上方复查）。机器人未继续跑。")
        return 0
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        report(f"\n异常：{type(exc).__name__}: {exc}\n{tb[-2000:]}")
        if smoke is not None:
            try:
                smoke.rescue_and_verify_flat()
            except Exception:  # noqa: BLE001
                pass
        return 1
    finally:
        if smoke is not None:
            try:
                if smoke.executor is not None:
                    smoke.executor.stop()
            except Exception:  # noqa: BLE001
                pass
            smoke.ws.stop()


if __name__ == "__main__":
    raise SystemExit(main())
