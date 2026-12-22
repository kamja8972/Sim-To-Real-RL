"""Multi-asset runner (engine_spec E14, v1.3): N instruments, one shared account.

Mirrors EpisodeRunner (engine.py) bar-for-bar. Contract: N=1 multi results are
byte-identical to single-asset mode (enforced by tests/test_multi_asset.py).
Loop order (E14.3): data -> vol_switch draw -> fills (asset index order) ->
policy vector -> quantize/order (asset index order) -> risk (shared margin) ->
metrics (account level).
"""
from __future__ import annotations

import math

from qtresearch.rng import SplitMix64, derive_episode_seed
from qtresearch.engine_ref.engine import (
    Order, EpisodeResult, DAY_NS, _scenario_draws,
    trunc_toward_zero, round_half_away_pos,
)


class MultiAssetRunner:
    """N instruments traded in one account: shared cash/margin (E14)."""

    def __init__(self, bars_list: list[dict], inst_list: list[dict], sim, rand,
                 base_seed: int, episode_id: int):
        self.bars_list = bars_list
        self.inst_list = inst_list
        self.sim = sim
        self.rand_raw = rand
        self.n_assets = len(bars_list)
        if self.n_assets == 0:
            raise ValueError("E14: instruments list is empty")
        self.ts = bars_list[0]["ts"]
        self.op = [b["open"] for b in bars_list]
        self.cl = [b["close"] for b in bars_list]
        self.vlm = [b["volume"] for b in bars_list]
        self.n = len(self.ts)
        for b in bars_list[1:]:
            if b["ts"] != self.ts:
                raise ValueError("E14.1: instrument ts grids must be identical")
        if self.n >= 2:
            self.bar_dur = min(self.ts[i] - self.ts[i - 1] for i in range(1, self.n))
        else:
            self.bar_dur = 60 * 10 ** 9

        rng = SplitMix64(derive_episode_seed(base_seed, episode_id))
        self._rng = rng
        scen = _scenario_draws(rand, rng)
        self.fee_mult = float(scen.get("fee_mult", 1.0))
        self.slip_ticks = float(scen.get("slip_ticks", sim.slippage_ticks))
        self.noise_std = float(scen.get("noise_std", sim.slippage_noise_std))
        self.impact_lambda = float(scen.get("impact_lambda", sim.impact_lambda))
        self.gap_prob = float(scen.get("gap_prob", sim.gap_prob))
        self.gap_max_ticks = int(scen.get("gap_max_ticks", sim.gap_max_ticks))
        self.vol_values = scen.get("vol_values")
        self.vol_switch_prob = scen.get("vol_switch_prob", 0.0)
        self.vol_mult = scen.get("vol_mult", 1.0)

        self.cash = sim.initial_cash_minor
        self.positions = [0] * self.n_assets
        self.peak = sim.initial_cash_minor
        self.equity_day_start = sim.initial_cash_minor
        self.cur_day = self.ts[0] // DAY_NS
        self.flat_for_day = False
        self.max_dd_bp = 0.0
        self.dd_now_bp = 0.0
        self.orders: list[Order] = []
        self.pending_ids: list[list[int]] = [[] for _ in range(self.n_assets)]
        self.trades: list[dict] = []
        self.equity_curve: list[tuple[int, int]] = []
        self.next_order_id = 1
        self.terminated_reason: str | None = None
        self.order_type = getattr(sim, "order_type", "market")
        self.limit_offset = int(getattr(sim, "limit_offset_ticks", 0))
        self.participation_rate = float(getattr(sim, "participation_rate", 1.0))
        self.n_rejected = 0
        self.n_clamped = 0
        self.bar_returns: list[float] = []
        self.prev_equity = sim.initial_cash_minor
        self.t = -1
        self.last_fee = 0
        self.last_dq_exec = 0

    # ---- helpers ----
    def vpl(self, i: int, px_tick: int) -> int:
        inst = self.inst_list[i]
        return px_tick * inst["tick_size"] * inst["lot_size"] * inst["contract_size"]

    def equity_at(self, closes: list[int]) -> int:
        eq = self.cash
        for i in range(self.n_assets):
            eq += self.positions[i] * self.vpl(i, closes[i])
        return eq

    def _order_by_id(self, oid: int) -> Order | None:
        for o in self.orders:
            if o.order_id == oid:
                return o
        return None

    @property
    def done(self) -> bool:
        return self.terminated_reason is not None or self.t >= self.n - 1

    # ---- E14.3-2/3 fills: vol_switch once per bar, then fills in asset order ----
    def _fills_phase(self) -> None:
        if self.vol_values is not None:
            u = self._rng.next_f64()
            if u < self.vol_switch_prob:
                idx = self._rng.choice_index(len(self.vol_values))
                self.vol_mult = self.vol_values[idx]
        for i in range(self.n_assets):
            self._fills_phase_asset(i)

    def _fills_phase_asset(self, i: int) -> None:
        still_open: list[int] = []
        op_i, cl_i, vlm_i = self.op[i], self.cl[i], self.vlm[i]
        lo_i = self.bars_list[i]["low"]
        hi_i = self.bars_list[i]["high"]
        inst = self.inst_list[i]
        tick_size = inst["tick_size"]; lot_size = inst["lot_size"]
        contract = inst["contract_size"]; fee_rate_bps = inst["fee_rate_bps"]
        for pid in list(self.pending_ids[i]):
            p = self._order_by_id(pid)
            if p is None or p.status != "pending":
                continue
            if not p.draws_done:
                rand = self.rand_raw
                if rand is not None and "latency_ns" in rand:
                    d = rand["latency_ns"]
                    p.latency_ns = self._rng.uniform_int(int(d["low"]), int(d["high"]))
                else:
                    p.latency_ns = self.sim.latency_ns
                if self.order_type == "market":
                    gu = self._rng.next_f64()
                    if gu < self.gap_prob and self.gap_max_ticks > 0:
                        p.gap_ticks = self._rng.uniform_int(1, self.gap_max_ticks)
                    p.slip_noise_z = self._rng.next_gauss()
                p.draws_done = True
            ts_fill = p.ts_send + p.latency_ns
            j = p.send_bar + 1
            while j < self.n and self.ts[j] < ts_fill:
                j += 1
            if j >= self.n:
                p.status = "cancelled"; p.reason = "beyond_data"
                continue
            remaining = p.qty_requested - p.qty_filled
            scan_start = max(j, getattr(p, "_last_scan_bar", j))
            sgn = 1 if p.side == "buy" else -1
            for k in range(scan_start, self.t + 1):
                if self.order_type == "limit":
                    limit_px = (p.px_requested - self.limit_offset if p.side == "buy"
                                else p.px_requested + self.limit_offset)
                    ok = (vlm_i is not None and
                          ((p.side == "buy" and lo_i[k] <= limit_px) or
                           (p.side == "sell" and hi_i[k] >= limit_px)))
                    if not ok:
                        continue
                    fill_px = limit_px
                else:
                    base = op_i[k]
                    if self.sim.fill_model == "L0":
                        slip_raw = self.slip_ticks + p.gap_ticks + p.slip_noise_z * self.noise_std * self.vol_mult
                        slip_fill = max(0, round_half_away_pos(slip_raw))
                    elif self.sim.fill_model == "L1":
                        lo = max(0, p.send_bar - 19)
                        adv = sum(vlm_i[lo:p.send_bar + 1]) / (p.send_bar + 1 - lo)
                        imp = self.impact_lambda * (p.qty_requested / adv) if adv > 0 else 0.0
                        slip_raw = self.slip_ticks + p.gap_ticks + imp + p.slip_noise_z * self.noise_std * self.vol_mult
                        slip_fill = max(0, round_half_away_pos(slip_raw))
                    else:
                        raise NotImplementedError("E14: L2 exec model not supported in multi mode (v1.3)")
                    fill_px = base + sgn * slip_fill
                cap = int(math.floor(self.participation_rate * vlm_i[k] + 1e-9))
                fill_qty = min(remaining, cap)
                if fill_qty <= 0:
                    continue
                p.qty_filled += fill_qty
                p.px_filled = fill_px
                p.ts_fill = self.ts[k] + self.bar_dur - 1 if self.order_type == "limit" else (p.ts_send + p.latency_ns)
                unit_minor = fill_px * tick_size * lot_size * contract
                notional = unit_minor * fill_qty
                fee = round_half_away_pos(fee_rate_bps * self.fee_mult * notional / 10000.0)
                p.fee += fee
                self.cash -= sgn * notional
                self.cash -= fee
                self.positions[i] += sgn * fill_qty
                self.last_fee = fee
                self.last_dq_exec = sgn * fill_qty
                self.trades.append({
                    "instrument_id": inst["instrument_id"],
                    "order_id": p.order_id, "ts_send": p.ts_send,
                    "ts_fill": p.ts_fill, "side": p.side,
                    "qty_requested": fill_qty, "qty_filled": fill_qty,
                    "px_requested": p.px_requested, "px_filled": fill_px,
                    "fee": fee, "liquidity": "taker",
                })
                remaining -= fill_qty
                if remaining <= 0:
                    break
            if p.qty_filled >= p.qty_requested:
                p.status = "filled"
            else:
                p._last_scan_bar = self.t + 1
                still_open.append(pid)
        self.pending_ids[i] = still_open

    # ---- E14.3-4/5/6: vector action -> per-asset orders with shared margin ----
    def _apply_action(self, a_vec: list[float]) -> None:
        sim = self.sim
        closes = [self.cl[i][self.t] for i in range(self.n_assets)]
        ts_send = self.ts[self.t] + self.bar_dur - 1
        committed = list(self.positions)  # final targets for assets already processed this bar

        for i in range(self.n_assets):
            a = float(a_vec[i]) if i < len(a_vec) else 0.0
            close_i = closes[i]
            vpl_t = self.vpl(i, close_i)
            inst = self.inst_list[i]
            order_created: Order | None = None
            q_star = 0
            if self.flat_for_day:
                if self.positions[i] != 0:
                    side = "sell" if self.positions[i] > 0 else "buy"
                    order_created = Order(self.next_order_id, ts_send, self.t, side,
                                          abs(self.positions[i]), close_i)
                    order_created.inst_id = inst["instrument_id"]
                    order_created.intended_q_star = 0
                    self.next_order_id += 1
            else:
                if vpl_t > 0:
                    q_star = trunc_toward_zero((a * sim.v_max_minor) / vpl_t)
                dq = q_star - self.positions[i]
                keep = any(
                    (o := self._order_by_id(pid)) is not None and o.status == "pending"
                    and o.intended_q_star == q_star
                    for pid in self.pending_ids[i])
                if dq != 0 and not keep:
                    side = "buy" if dq > 0 else "sell"
                    order_created = Order(self.next_order_id, ts_send, self.t, side,
                                          abs(dq), close_i)
                    order_created.inst_id = inst["instrument_id"]
                    order_created.intended_q_star = q_star
                    self.next_order_id += 1

            if order_created is not None:
                for pid in list(self.pending_ids[i]):
                    pend = self._order_by_id(pid)
                    if pend is not None and pend.status == "pending" and pend.intended_q_star != q_star:
                        pend.status = "cancelled"
                        pend.reason = "replaced"
                self.pending_ids[i] = [pid for pid in self.pending_ids[i]
                                       if (o := self._order_by_id(pid)) is not None
                                       and o.status == "pending"]

            if order_created is not None:
                o = order_created
                eq_t = self.equity_at(closes)
                if eq_t <= 0:
                    o.status = "risk_rejected"
                    o.reason = "rejected_no_equity"
                    self.n_rejected += 1
                else:
                    dq = (1 if o.side == "buy" else -1) * o.qty_requested
                    q_target = self.positions[i] + dq
                    # E14.3-6 shared-margin leverage: committed targets for j<i,
                    # positions for j>i, this asset target inside the total.
                    other = sum(abs(committed[j] * self.vpl(j, closes[j]))
                                for j in range(self.n_assets) if j != i)
                    budget = sim.max_leverage * eq_t - other
                    max_abs = trunc_toward_zero(budget / vpl_t) if vpl_t > 0 else 0
                    if sim.max_position_lots > 0:
                        max_abs = min(max_abs, sim.max_position_lots)
                    if abs(q_target) > max_abs:
                        q_target = max_abs if q_target >= 0 else -max_abs
                        dq = q_target - self.positions[i]
                        o.qty_requested = abs(dq)
                        if dq != 0:
                            o.side = "buy" if dq > 0 else "sell"
                        o.reason = "risk_clamped"
                        self.n_clamped += 1
                    if o.side == "buy" and o.qty_requested > 0:
                        reserved = 0
                        for j in range(self.n_assets):
                            for pid in self.pending_ids[j]:
                                pend = self._order_by_id(pid)
                                if pend is not None and pend.status == "pending" and pend.side == "buy":
                                    reserved += pend.qty_requested * self.vpl(j, pend.px_requested)
                        available = self.cash - reserved
                        affordable = trunc_toward_zero(available / vpl_t) if vpl_t > 0 else 0
                        if o.qty_requested > affordable:
                            o.qty_requested = max(0, affordable)
                            o.reason = "cash_clamped"
                            self.n_clamped += 1
                    if o.qty_requested == 0:
                        o.status = "risk_rejected"
                        if not o.reason:
                            o.reason = "zero_after_clamp"
                        self.n_rejected += 1
                    if o.status != "risk_rejected":
                        o.status = "pending"
                self.orders.append(o)
                if o.status == "pending":
                    self.pending_ids[i].append(o.order_id)
                    dq_signed = (1 if o.side == "buy" else -1) * o.qty_requested
                    committed[i] = self.positions[i] + dq_signed
                else:
                    committed[i] = self.positions[i]
            else:
                committed[i] = self.positions[i]

    # ---- E14.3-7 metrics & termination (account level) ----
    def _metrics_phase(self) -> None:
        sim = self.sim
        closes = [self.cl[i][self.t] for i in range(self.n_assets)]
        eq_now = self.equity_at(closes)
        self.equity_curve.append((self.ts[self.t], eq_now))
        if self.prev_equity > 0:
            self.bar_returns.append((eq_now - self.prev_equity) / self.prev_equity)
        else:
            self.bar_returns.append(0.0)
        self.prev_equity = eq_now
        if eq_now > self.peak:
            self.peak = eq_now
        if self.peak > 0:
            self.dd_now_bp = (self.peak - eq_now) / self.peak * 10000.0
            if self.dd_now_bp > self.max_dd_bp:
                self.max_dd_bp = self.dd_now_bp

        day = self.ts[self.t] // DAY_NS
        if day != self.cur_day:
            self.cur_day = day
            self.flat_for_day = False
            self.equity_day_start = eq_now
        elif self.t == 0:
            self.equity_day_start = eq_now

        if self.cash < 0:
            self.terminated_reason = "bankruptcy"
        elif sim.max_drawdown_bp > 0 and self.peak > 0 and \
                eq_now < self.peak * (1.0 - sim.max_drawdown_bp / 10000.0):
            self.terminated_reason = "max_drawdown"
        elif sim.daily_loss_limit_minor > 0 and \
                (eq_now - self.equity_day_start) < -sim.daily_loss_limit_minor:
            self.flat_for_day = True

    def build_obs(self) -> dict:
        t = self.t
        closes = [float(self.cl[i][t]) for i in range(self.n_assets)]
        return {
            "t": float(t),
            "cash": self.cash,
            "equity": self.equity_at([self.cl[i][t] for i in range(self.n_assets)]),
            "initial_cash": self.sim.initial_cash_minor,
            "dd_now_bp": self.dd_now_bp,
            "flat_for_day": self.flat_for_day,
            "positions": list(self.positions),
            "closes": closes,
            "volumes": [float(self.vlm[i][t]) for i in range(self.n_assets)],
        }

    def begin_bar(self) -> dict:
        if self.done:
            raise RuntimeError("episode finished")
        self.t += 1
        self.last_fee = 0
        self.last_dq_exec = 0
        self._fills_phase()
        return self.build_obs()

    def end_bar(self, a_vec: list[float] | None = None) -> dict:
        if self.terminated_reason is None:
            self._apply_action([0.0] * self.n_assets if a_vec is None else a_vec)
        self._metrics_phase()
        return {"fee": self.last_fee, "dq_exec": self.last_dq_exec}

    def step(self, a_vec: list[float] | None = None) -> dict:
        obs = self.begin_bar()
        info = self.end_bar(a_vec)
        info["obs"] = obs
        return info

    def result(self) -> EpisodeResult:
        for ids in self.pending_ids:
            for pid in ids:
                p = self._order_by_id(pid)
                if p is not None and p.status == "pending":
                    p.status = "cancelled"
                    p.reason = "episode_end"
        final_equity = self.equity_curve[-1][1] if self.equity_curve else self.sim.initial_cash_minor
        pnl = final_equity - self.sim.initial_cash_minor
        ret_bp = pnl / self.sim.initial_cash_minor * 10000.0
        mean_r = sum(self.bar_returns) / len(self.bar_returns) if self.bar_returns else 0.0
        if len(self.bar_returns) > 1:
            var = sum((r - mean_r) ** 2 for r in self.bar_returns) / (len(self.bar_returns) - 1)
            std_r = math.sqrt(var)
        else:
            std_r = 0.0
        sharpe = (mean_r / std_r * math.sqrt(self.sim.bars_per_year)) if std_r > 0 else 0.0
        lats = sorted(o.ts_fill - o.ts_send for o in self.orders if o.status == "filled")
        reason = self.terminated_reason or ("end_of_data" if self.t >= self.n - 1 else "incomplete")

        def _pct(vals: list[int], q: float) -> float:
            if not vals:
                return 0.0
            p = (len(vals) - 1) * q
            lo = int(math.floor(p)); hi = int(math.ceil(p))
            if lo == hi:
                return float(vals[lo])
            return vals[lo] + (vals[hi] - vals[lo]) * (p - lo)

        summary = {
            "pnl_minor": pnl,
            "return_bp": ret_bp,
            "max_drawdown_bp": self.max_dd_bp,
            "n_trades": len(self.trades),
            "turnover_lots": sum(tr["qty_filled"] for tr in self.trades),
            "fees_minor": sum(tr["fee"] for tr in self.trades),
            "survived": reason == "end_of_data",
            "terminated_reason": reason,
            "sharpe_est": sharpe,
            "latency_p50_ns": _pct(lats, 0.50),
            "latency_p95_ns": _pct(lats, 0.95),
            "seed": getattr(self.sim, "episode_seed_used", 0) or 0,
            "episode_id": getattr(self.sim, "episode_id_used", 0) or 0,
            "n_bars": len(self.equity_curve),
            "n_orders": len(self.orders),
            "n_rejected": self.n_rejected,
            "n_risk_clamped": self.n_clamped,
        }
        trades_out = [dict(tr) for tr in self.trades]
        orders_out = [{
            "instrument_id": o.inst_id if hasattr(o, "inst_id") else 0,
            "order_id": o.order_id, "ts_send": o.ts_send, "side": o.side,
            "qty_requested": o.qty_requested, "px_requested": o.px_requested,
            "status": o.status, "reason": o.reason,
        } for o in self.orders]
        return EpisodeResult(summary=summary, trades=trades_out, orders=orders_out,
                             equity=self.equity_curve)


def run_episode_multi(bars_list: list[dict], inst_list: list[dict], sim, rand,
                      policy, base_seed: int, episode_id: int) -> EpisodeResult:
    """E14 wrapper: drive MultiAssetRunner with a vector policy (parity ground truth)."""
    sim.episode_seed_used = base_seed
    sim.episode_id_used = episode_id
    r = MultiAssetRunner(bars_list, inst_list, sim, rand, base_seed, episode_id)
    n = r.n_assets
    while not r.done:
        obs = r.begin_bar()
        a_vec = policy(obs) if policy is not None else [0.0] * n
        r.end_bar(a_vec)
    return r.result()
