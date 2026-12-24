"""Reference trading engine implementing engine_spec §E (parity ground truth).

Deterministic. Integer fixed-point ledger. RNG consumption order per §E8.
Loop order (E3): data -> fills -> obs -> policy -> quantize/order -> risk -> metrics.

Architecture: `EpisodeRunner` is an explicit state machine (one engine bar per step);
`run_episode` is a thin wrapper that feeds it with a policy. The gymnasium env (M2)
drives the SAME runner, so training and evaluation share one verified implementation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from qtresearch.rng import SplitMix64, derive_episode_seed, TWO_POW_M53

_EXEC_SESSIONS: dict[str, object] = {}


def _get_exec_session(path: str):
    """Lazily load (and cache) an ONNX execution model session."""
    import os
    import onnxruntime as ort
    p = path
    if os.path.isdir(p):
        p = os.path.join(p, "exec_model.onnx")
    key = os.path.abspath(p)
    if key not in _EXEC_SESSIONS:
        _EXEC_SESSIONS[key] = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
    return _EXEC_SESSIONS[key]

DAY_NS = 86_400_000_000_000


def trunc_toward_zero(x: float) -> int:
    return int(x)


def round_half_away_pos(x: float) -> int:
    return int(math.floor(x + 0.5))


def value_per_lot(px_tick: int, inst: dict) -> int:
    return px_tick * inst["tick_size"] * inst["lot_size"] * inst["contract_size"]


@dataclass
class Order:
    order_id: int
    ts_send: int
    send_bar: int
    side: str
    qty_requested: int
    px_requested: int
    status: str = "pending"   # pending|filled|cancelled|risk_rejected
    reason: str = ""
    ts_fill: int = 0
    qty_filled: int = 0
    px_filled: int = 0
    fee: int = 0
    intended_q_star: int = 0
    _last_scan_bar: int = 0
    latency_ns: int = 0
    gap_ticks: int = 0
    slip_noise_z: float = 0.0
    draws_done: bool = False


@dataclass
class EpisodeResult:
    summary: dict
    trades: list[dict] = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)
    equity: list[tuple[int, int]] = field(default_factory=list)


def _scenario_draws(rand: dict | None, rng: SplitMix64) -> dict:
    sc: dict = {}
    if not rand:
        return sc
    if "fee_multiplier" in rand:
        d = rand["fee_multiplier"]; sc["fee_mult"] = rng.uniform(d["low"], d["high"])
    if "slippage_ticks" in rand:
        d = rand["slippage_ticks"]; sc["slip_ticks"] = float(rng.uniform_int(int(d["low"]), int(d["high"])))
    if "slippage_noise_std" in rand:
        d = rand["slippage_noise_std"]; sc["noise_std"] = rng.uniform(d["low"], d["high"])
    if "impact_lambda" in rand:
        d = rand["impact_lambda"]; sc["impact_lambda"] = rng.uniform(d["low"], d["high"])
    if "gap_prob" in rand:
        d = rand["gap_prob"]; sc["gap_prob"] = rng.uniform(d["low"], d["high"])
    if "gap_max_ticks" in rand:
        d = rand["gap_max_ticks"]; sc["gap_max_ticks"] = int(rng.uniform_int(int(d["low"]), int(d["high"])))
    if "vol_regime_mult" in rand:
        d = rand["vol_regime_mult"]
        idx = rng.choice_index(len(d["values"]))
        sc["vol_values"] = [float(v) for v in d["values"]]
        sc["vol_switch_prob"] = float(d["switch_prob"])
        sc["vol_mult"] = sc["vol_values"][idx]
    return sc


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    p = (len(sorted_vals) - 1) * q
    lo = int(math.floor(p)); hi = int(math.ceil(p))
    if lo == hi:
        return float(sorted_vals[lo])
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (p - lo)


def _vol_switch_draw(r) -> None:
    """§E8: exactly one uniform per bar before any order draws (vol switch)."""
    if r.vol_values is not None:
        u = r._rng.next_f64()
        if u < r.vol_switch_prob:
            idx = r._rng.choice_index(len(r.vol_values))
            r.vol_mult = r.vol_values[idx]


def _fill_one_order(r, p: Order, i: int | None) -> bool:
    """§E4 fill scan for one pending order at bar r.t — shared single/multi.

    i=None → single mode (r.position, r.inst, r.op/vlm/bars); i int → multi
    mode (r.positions[i], r.inst_list[i], r.op[i]/r.vlm[i]/bars_list[i]).
    Consumes the §E8 per-order draws (latency, gap, noise) on first scan and
    appends fill events to r.trades. Returns True if still open after this bar.
    """
    if i is None:
        op_i, vlm_i = r.op, r.vlm
        lo_i, hi_i = r.bars["low"], r.bars["high"]
        inst = r.inst
        tick_size, lot_size = r.tick_size, r.lot_size
        contract, fee_rate_bps = r.contract, r.fee_rate_bps
    else:
        op_i, vlm_i = r.op[i], r.vlm[i]
        lo_i, hi_i = r.bars_list[i]["low"], r.bars_list[i]["high"]
        inst = r.inst_list[i]
        tick_size = inst["tick_size"]; lot_size = inst["lot_size"]
        contract = inst["contract_size"]; fee_rate_bps = inst["fee_rate_bps"]

    if not p.draws_done:
        rand = r.rand_raw
        if rand is not None and "latency_ns" in rand:
            d = rand["latency_ns"]
            p.latency_ns = r._rng.uniform_int(int(d["low"]), int(d["high"]))
        else:
            p.latency_ns = r.sim.latency_ns
        if r.order_type == "market":
            gu = r._rng.next_f64()
            if gu < r.gap_prob and r.gap_max_ticks > 0:
                p.gap_ticks = r._rng.uniform_int(1, r.gap_max_ticks)
            p.slip_noise_z = r._rng.next_gauss()
        p.draws_done = True
    ts_fill = p.ts_send + p.latency_ns
    j = p.send_bar + 1
    while j < r.n and r.ts[j] < ts_fill:
        j += 1
    if j >= r.n:
        p.status = "cancelled"; p.reason = "beyond_data"
        return False
    # ---- fill scan from bar max(j, first unfilled bar) to current bar t ----
    remaining = p.qty_requested - p.qty_filled
    scan_start = max(j, getattr(p, "_last_scan_bar", j))
    sgn = 1 if p.side == "buy" else -1
    for k in range(scan_start, r.t + 1):
        if r.order_type == "limit":
            limit_px = (p.px_requested - r.limit_offset if p.side == "buy"
                        else p.px_requested + r.limit_offset)
            ok = (vlm_i is not None and
                  ((p.side == "buy" and lo_i[k] <= limit_px) or
                   (p.side == "sell" and hi_i[k] >= limit_px)))
            if not ok:
                continue
            fill_px = limit_px
        else:
            base = op_i[k]
            if r.sim.fill_model == "L0":
                slip_raw = r.slip_ticks + p.gap_ticks + p.slip_noise_z * r.noise_std * r.vol_mult
                slip_fill = max(0, round_half_away_pos(slip_raw))
            elif r.sim.fill_model == "L1":
                lo = max(0, p.send_bar - 19)
                adv = sum(vlm_i[lo:p.send_bar + 1]) / (p.send_bar + 1 - lo)
                imp = r.impact_lambda * (p.qty_requested / adv) if adv > 0 else 0.0
                slip_raw = r.slip_ticks + p.gap_ticks + imp + p.slip_noise_z * r.noise_std * r.vol_mult
                slip_fill = max(0, round_half_away_pos(slip_raw))
            else:
                if i is not None:
                    raise NotImplementedError("E14: L2 exec model not supported in multi mode (v1.3)")
                slip_fill = r._l2_slip(p)
            fill_px = base + sgn * slip_fill
        cap = int(math.floor(r.participation_rate * vlm_i[k] + 1e-9))
        fill_qty = min(remaining, cap)
        if fill_qty <= 0:
            continue
        p.qty_filled += fill_qty
        p.px_filled = fill_px
        p.ts_fill = r.ts[k] + r.bar_dur - 1 if r.order_type == "limit" else (p.ts_send + p.latency_ns)
        unit_minor = fill_px * tick_size * lot_size * contract
        notional = unit_minor * fill_qty
        fee = round_half_away_pos(fee_rate_bps * r.fee_mult * notional / 10000.0)
        p.fee += fee
        r.cash -= sgn * notional
        r.cash -= fee
        if i is None:
            r.position += sgn * fill_qty
        else:
            r.positions[i] += sgn * fill_qty
        r.last_fee = fee
        r.last_dq_exec = sgn * fill_qty
        row = {
            "order_id": p.order_id, "ts_send": p.ts_send,
            "ts_fill": p.ts_fill,  # per-event value (assigned above); same formula as order ts_fill
            "side": p.side, "qty_requested": fill_qty,
            "qty_filled": fill_qty, "px_requested": p.px_requested,
            "px_filled": fill_px, "fee": fee, "liquidity": "taker",
        }
        if i is not None:
            row = {"instrument_id": inst["instrument_id"], **row}
        r.trades.append(row)
        remaining -= fill_qty
        if remaining <= 0:
            break
    if p.qty_filled >= p.qty_requested:
        p.status = "filled"
        return False
    p._last_scan_bar = r.t + 1
    return True



class EpisodeRunner:
    """Explicit state machine over engine_spec §E. One call to step() == one engine bar.

    step(a): advance to the next bar -> fills -> metrics -> apply action a (order+risk)
             -> build obs. Action a was chosen from the PREVIOUS step's obs (standard RL).
    """

    def __init__(self, bars: dict[str, list], inst: dict, sim, rand: dict | None,
                 base_seed: int, episode_id: int):
        self.bars = bars
        self.inst = inst
        self.sim = sim
        self.rand_raw = rand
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

        self.ts = bars["ts"]; self.op = bars["open"]; self.cl = bars["close"]
        self.vlm = bars["volume"]
        self.n = len(self.ts)
        if self.n >= 2:
            self.bar_dur = min(self.ts[i] - self.ts[i - 1] for i in range(1, self.n))
        else:
            self.bar_dur = 60 * 10**9

        self.cash = sim.initial_cash_minor
        self.position = 0
        self.peak = sim.initial_cash_minor
        self.equity_day_start = sim.initial_cash_minor
        self.cur_day = self.ts[0] // DAY_NS
        self.flat_for_day = False
        self.max_dd_bp = 0.0
        self.dd_now_bp = 0.0
        self.tick_size = inst["tick_size"]; self.lot_size = inst["lot_size"]
        self.contract = inst["contract_size"]; self.fee_rate_bps = inst["fee_rate_bps"]
        self.orders: list[Order] = []
        self.pending_ids: list[int] = []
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
        self.t = -1            # engine bar index (advanced at the start of step())
        self._prev_action_for_pen = 0.0
        self.last_fee = 0
        self.last_dq_exec = 0
        self._adv_done_initial = False

    # ---- helpers ----
    def equity_at(self, px_tick: int) -> int:
        return self.cash + self.position * (px_tick * self.tick_size * self.lot_size * self.contract)

    def _order_by_id(self, oid: int) -> Order | None:
        for o in self.orders:
            if o.order_id == oid:
                return o
        return None

    @property
    def done(self) -> bool:
        return self.terminated_reason is not None or self.t >= self.n - 1

    # ---- E3.2 fills at current bar (v1.2: queue, limit orders, partial fills) ----
    def _fills_phase(self) -> None:
        _vol_switch_draw(self)
        still_open: list[int] = []
        for pid in list(self.pending_ids):
            p = self._order_by_id(pid)
            if p is None or p.status != "pending":
                continue
            if _fill_one_order(self, p, None):
                still_open.append(pid)
        self.pending_ids = still_open


    # ---- E3.3 observation ----
    def _l2_slip(self, p) -> int:
        """E5-L2: features -> ONNX -> max(0, floor(pred + 0.5))"""
        import numpy as np
        from qtresearch.execmodel.model import features_at_fill
        sess = _get_exec_session(self.sim.exec_model_path)
        j = self.t
        feats = features_at_fill(self.bars, j, p.qty_requested, self.inst,
                                 self.vol_mult, self.slip_ticks)
        x = np.array(feats, dtype=np.float32).reshape(1, -1)
        pred = float(sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)[0])
        return max(0, round_half_away_pos(pred))

    def build_obs(self) -> dict:
        t = self.t
        return {
            "close_tick": float(self.cl[t]),
            "t": float(t),
            "position": self.position,
            "cash": self.cash,
            "equity": self.equity_at(self.cl[t]),
            "initial_cash": self.sim.initial_cash_minor,
            "dd_now_bp": self.dd_now_bp,
            "flat_for_day": self.flat_for_day,
            "volume": float(self.vlm[t]),
        }

        # ---- E3.5/6 action application (v1.2: multi-pending queue) ----
    def _apply_action(self, a: float) -> None:
        sim = self.sim
        close_t = self.cl[self.t]
        vpl_t = close_t * self.tick_size * self.lot_size * self.contract
        ts_send = self.ts[self.t] + self.bar_dur - 1

        order_created: Order | None = None
        q_star = 0
        if self.flat_for_day:
            if self.position != 0:
                side = "sell" if self.position > 0 else "buy"
                order_created = Order(self.next_order_id, ts_send, self.t, side,
                                      abs(self.position), close_t)
                order_created.intended_q_star = 0
                self.next_order_id += 1
        else:
            if vpl_t > 0:
                q_star = trunc_toward_zero((a * sim.v_max_minor) / vpl_t)
            dq = q_star - self.position
            keep = any(
                (o := self._order_by_id(pid)) is not None and o.status == "pending"
                and o.intended_q_star == q_star
                for pid in self.pending_ids)
            if dq != 0 and not keep:
                side = "buy" if dq > 0 else "sell"
                order_created = Order(self.next_order_id, ts_send, self.t, side,
                                      abs(dq), close_t)
                order_created.intended_q_star = q_star
                self.next_order_id += 1

        if order_created is not None:
            for pid in list(self.pending_ids):
                pend = self._order_by_id(pid)
                if pend is not None and pend.status == "pending" and pend.intended_q_star != q_star:
                    pend.status = "cancelled"
                    pend.reason = "replaced"
            self.pending_ids = [pid for pid in self.pending_ids
                                if (o := self._order_by_id(pid)) is not None
                                and o.status == "pending"]

        if order_created is not None:
            o = order_created
            eq_t = self.equity_at(close_t)
            if eq_t <= 0:
                o.status = "risk_rejected"
                o.reason = "rejected_no_equity"
                self.n_rejected += 1
            else:
                dq = (1 if o.side == "buy" else -1) * o.qty_requested
                q_target = self.position + dq
                max_abs = trunc_toward_zero((sim.max_leverage * eq_t) / vpl_t) if vpl_t > 0 else 0
                if sim.max_position_lots > 0:
                    max_abs = min(max_abs, sim.max_position_lots)
                if abs(q_target) > max_abs:
                    q_target = max_abs if q_target >= 0 else -max_abs
                    dq = q_target - self.position
                    o.qty_requested = abs(dq)
                    if dq != 0:
                        o.side = "buy" if dq > 0 else "sell"
                    o.reason = "risk_clamped"
                    self.n_clamped += 1
                if o.side == "buy" and o.qty_requested > 0:
                    reserved = 0
                    for pid in self.pending_ids:
                        pend = self._order_by_id(pid)
                        if pend is not None and pend.status == "pending" and pend.side == "buy":
                            reserved += pend.qty_requested * value_per_lot(pend.px_requested, self.inst)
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
                self.pending_ids.append(o.order_id)

# ---- E3.7 metrics & termination ----
    def _metrics_phase(self) -> None:
        sim = self.sim
        close_t = self.cl[self.t]
        eq_now = self.equity_at(close_t)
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

    def begin_bar(self) -> dict:
        """Phase 1 of engine bar t: advance t, run fills (E3.2), return obs (E3.3)."""
        if self.done:
            raise RuntimeError("episode finished")
        self.t += 1
        self.last_fee = 0
        self.last_dq_exec = 0
        self._fills_phase()
        return self.build_obs()

    def end_bar(self, a: float | None = None) -> dict:
        """Phase 2 of engine bar t: apply action a (E3.5/6), metrics & termination (E3.7)."""
        if self.terminated_reason is None:
            self._apply_action(0.0 if a is None else float(a))
        self._metrics_phase()
        return {"fee": self.last_fee, "dq_exec": self.last_dq_exec}

    def step(self, a: float | None = None) -> dict:
        """Convenience: full engine bar (begin+end). `a` applies to THIS bar."""
        obs = self.begin_bar()
        info = self.end_bar(a)
        info["obs"] = obs
        return info

    def dump_bar_state(self) -> dict:
        """Per-bar state for cross-language debugging (F1)."""
        return {
            "bar": self.t,
            "rng_state": self._rng.state,
            "position": self.position,
            "cash": self.cash,
            "equity": self.equity_at(self.cl[self.t]) if self.t >= 0 else self.sim.initial_cash_minor,
            "n_orders": len(self.orders),
            "n_trades": len(self.trades),
            "pending_ids": list(self.pending_ids),
            "terminated": self.terminated_reason,
        }

    def result(self) -> EpisodeResult:
        for pid in self.pending_ids:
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
            "latency_p50_ns": _percentile(lats, 0.50),
            "latency_p95_ns": _percentile(lats, 0.95),
            "seed": getattr(self.sim, "episode_seed_used", 0) or 0,
            "episode_id": getattr(self.sim, "episode_id_used", 0) or 0,
            "n_bars": len(self.equity_curve),
            "n_orders": len(self.orders),
            "n_rejected": self.n_rejected,
            "n_risk_clamped": self.n_clamped,
        }
        # E13/D2 parity: trades are per fill-event records (partial fills
        # included), identical to engine-core trades.push(Trade{..}) per fill.
        trades_out = [dict(tr) for tr in self.trades]
        orders_out = [{
            "order_id": o.order_id, "ts_send": o.ts_send, "side": o.side,
            "qty_requested": o.qty_requested, "px_requested": o.px_requested,
            "status": o.status, "reason": o.reason,
        } for o in self.orders]
        return EpisodeResult(summary=summary, trades=trades_out, orders=orders_out,
                             equity=self.equity_curve)




def run_episode(bars: dict[str, list], inst: dict, sim, rand: dict | None,
                policy, base_seed: int, episode_id: int) -> EpisodeResult:
    """Thin wrapper: drive EpisodeRunner with a policy (parity ground truth).

    Per engine_spec E3 within a bar: fills -> obs -> policy -> order -> metrics.
    The policy's action from obs_t creates the order at bar t (fills at t+1).
    """
    sim.episode_seed_used = base_seed
    sim.episode_id_used = episode_id
    r = EpisodeRunner(bars, inst, sim, rand, base_seed, episode_id)
    while not r.done:
        obs = r.begin_bar()
        a = policy(obs) if policy is not None else 0.0
        # E10 hook: composite switching uses dd at the CURRENT bar; the mode set here
        # applies to the NEXT act() call (mirrors engine-core engine.rs exactly).
        if policy is not None and hasattr(policy, "set_mode"):
            policy.set_mode("risk_off" if r.dd_now_bp > sim.switch_dd_bp else "base")
        r.end_bar(a)
    return r.result()

