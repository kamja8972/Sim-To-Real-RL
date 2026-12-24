//! Reference trading engine (engine_spec §E) — parity ground truth for the Python engine.
//! Loop order (§E3): data -> fills -> obs -> policy -> quantize/order -> risk -> metrics.

use crate::rng::{derive_episode_seed, SplitMix64};
use crate::types::{Instrument, Randomization, SimConfig};

mod math;
mod obs;
mod policy;
mod records;
mod scenario;

pub use math::{value_per_lot, DAY_NS, round_half_away_pos, trunc_toward_zero};
pub(crate) use math::percentile;
pub use obs::{features_at_fill, Obs};
pub use policy::{DummyChase, DummySine, NoPolicy, Policy};
pub use records::{EpisodeResult, Order, Summary, Trade};
pub use scenario::Scenario;
pub(crate) use scenario::scenario_draws;

/// Runs a full episode by driving [`Scenario`]/state machine per §E3 with `policy`.
///
/// `l2` must be provided when `sim.exec.fill_model == "L2"`: it receives the 8
/// E5-L2 features and returns the raw slippage prediction in ticks (f32 semantics).
#[allow(clippy::too_many_arguments)]
pub fn run_episode(
    bars: &crate::types::Bars,
    inst: &Instrument,
    sim: &SimConfig,
    rand: &Option<Randomization>,
    policy: &mut dyn Policy,
    base_seed: u64,
    episode_id: i64,
    l2: Option<&mut dyn FnMut(&[f32; 8]) -> f32>,
) -> EpisodeResult {
    let mut rng = SplitMix64::new(derive_episode_seed(base_seed, episode_id as u64));
    let mut l2 = l2;
    let scen = scenario_draws(rand, &mut rng);

    let fee_mult = scen.fee_mult;
    let slip_ticks = if scen.slip_ticks.is_nan() { sim.exec.slippage_ticks } else { scen.slip_ticks };
    let noise_std = if scen.noise_std.is_nan() { sim.exec.slippage_noise_std } else { scen.noise_std };
    let impact_lambda = if scen.impact_lambda.is_nan() { sim.exec.impact_lambda } else { scen.impact_lambda };
    let gap_prob = if scen.gap_prob.is_nan() { sim.exec.gap_prob } else { scen.gap_prob };
    let gap_max_ticks = if scen.gap_max_ticks < 0 { sim.exec.gap_max_ticks } else { scen.gap_max_ticks };
    let vol_values = scen.vol_values;
    let vol_switch_prob = scen.vol_switch_prob;
    let mut vol_mult = scen.vol_mult;

    let ts = &bars.ts;
    let op = &bars.open;
    let cl = &bars.close;
    let vol = &bars.volume;
    let n = ts.len();
    let bar_dur = if n >= 2 {
        (1..n).map(|i| ts[i] - ts[i - 1]).min().unwrap()
    } else {
        60 * 1_000_000_000
    };

    let tick_size = inst.tick_size;
    let lot_size = inst.lot_size;
    let contract = inst.contract_size;
    let fee_rate_bps = inst.fee_rate_bps as f64;

    let mut cash = sim.initial_cash_minor;
    let mut position: i64 = 0;
    let mut peak = sim.initial_cash_minor;
    let mut equity_day_start = sim.initial_cash_minor;
    let mut cur_day = ts[0].div_euclid(DAY_NS);
    let mut flat_for_day = false;
    let mut max_dd_bp: f64 = 0.0;
    let mut dd_now_bp: f64 = 0.0;
    let v_max = sim.risk.v_max_minor;
    let max_pos_lots = sim.risk.max_position_lots;
    let max_lev = sim.risk.max_leverage;
    let dd_limit_bp = sim.risk.max_drawdown_bp;
    let daily_loss_limit = sim.risk.daily_loss_limit_minor;
    let fill_model = sim.exec.fill_model.clone();
    let order_type_str = sim.exec.order_type.clone();
    let limit_offset = sim.exec.limit_offset_ticks;
    let rate = sim.exec.participation_rate;

    let mut orders: Vec<Order> = Vec::new();
    let mut pending_ids: Vec<i64> = Vec::new();
    let mut trades: Vec<Trade> = Vec::new();
    let mut equity_curve: Vec<(i64, i64)> = Vec::new();
    let mut next_order_id: i64 = 1;
    let mut terminated_reason = "end_of_data".to_string();
    let mut n_rejected: usize = 0;
    let mut n_clamped: usize = 0;
    let mut bar_returns: Vec<f64> = Vec::new();
    let mut prev_equity = sim.initial_cash_minor;

    let equity_at = |px: i64, c: i64, pos: i64| -> i64 { c + pos * (px * tick_size * lot_size * contract) };

    for t in 0..n {
        let close_t = cl[t];
        let vpl_t = close_t * tick_size * lot_size * contract;
        let ts_send = ts[t] + bar_dur - 1;

        // --- E3.2: fills at current bar (v1.2: queue, limit orders, partial fills) ---
        // EXACT 1:1 port of Python EpisodeRunner._fills_phase.
        // RNG consumption order is the parity contract — do NOT reorder.

        // vol_switch draw (§E8 per-bar, before any order draws)
        if vol_values.is_some() {
            let u = rng.next_f64();  // §E8: exactly ONE uniform per bar (parity w/ engine.py)
            if u < vol_switch_prob {
                let idx = rng.choice_index(vol_values.as_ref().unwrap().len());
                vol_mult = vol_values.as_ref().unwrap()[idx];
            }
        }

        // E13.3: multi-pending FIFO queue
        let mut still_open: Vec<i64> = Vec::new();
        let ids_snapshot: Vec<i64> = pending_ids.clone();
        for &pid in &ids_snapshot {
            let idx = match orders.iter().position(|o| o.order_id == pid) {
                Some(i) => i,
                None => continue,
            };
            if orders[idx].status != "pending" {
                continue;
            }

            // draws (§E8 per-order): latency -> [market: gap_check, gap_size?, gauss]
            if !orders[idx].draws_done {
                if let Some(rand) = rand {
                    if let Some(s) = &rand.scenarios {
                        if let Some(d) = s.get("latency_ns") {
                            orders[idx].latency_ns = rng.uniform_int(
                                d.low.unwrap() as i64, d.high.unwrap() as i64);
                        }
                    }
                }
                // else: latency_ns = sim.latency_ns (already set at creation)
                if order_type_str == "market" {
                    let gu = rng.next_f64();
                    if gu < gap_prob && gap_max_ticks > 0 {
                        orders[idx].gap_ticks = rng.uniform_int(1, gap_max_ticks);
                    }
                    orders[idx].slip_noise_z = rng.next_gauss();
                }
                orders[idx].draws_done = true;
            }

            let ts_fill = orders[idx].ts_send + orders[idx].latency_ns;
            let mut j = orders[idx].send_bar + 1;
            while j < n && ts[j] < ts_fill {
                j += 1;
            }
            if j >= n {
                orders[idx].status = "cancelled".to_string();
                orders[idx].reason = "beyond_data".to_string();
                continue;
            }

            // fill scan from max(j, last_scan_bar) to current bar t (inclusive)
            let remaining = orders[idx].qty_requested - orders[idx].qty_filled;
            let scan_start = orders[idx].last_scan_bar.max(j);
            let sgn: i64 = if orders[idx].side == "buy" { 1 } else { -1 };
            for k in scan_start..=t {
                if k >= n { break; }
                let fill_px: i64;
                if order_type_str == "limit" {
                    let limit_px = if orders[idx].side == "buy" {
                        orders[idx].px_requested - limit_offset
                    } else {
                        orders[idx].px_requested + limit_offset
                    };
                    let ok = if orders[idx].side == "buy" {
                        bars.low[k] <= limit_px
                    } else {
                        bars.high[k] >= limit_px
                    };
                    if !ok { continue; }
                    fill_px = limit_px;
                } else {
                    let base = op[k];
                    let slip_fill = match fill_model.as_str() {
                        "L0" => {
                            let slip_raw = slip_ticks
                                + orders[idx].gap_ticks as f64
                                + orders[idx].slip_noise_z * noise_std * vol_mult;
                            (slip_raw + 0.5).floor().max(0.0) as i64
                        }
                        "L1" => {
                            let lo = orders[idx].send_bar.saturating_sub(19);
                            let cnt = (orders[idx].send_bar + 1 - lo) as f64;
                            let sum_v: i64 = vol[lo..orders[idx].send_bar + 1].iter().sum();
                            let adv = sum_v as f64 / cnt;
                            let imp = if adv > 0.0 {
                                impact_lambda * (orders[idx].qty_requested as f64 / adv)
                            } else { 0.0 };
                            let slip_raw = slip_ticks
                                + orders[idx].gap_ticks as f64 + imp
                                + orders[idx].slip_noise_z * noise_std * vol_mult;
                            (slip_raw + 0.5).floor().max(0.0) as i64
                        }
                        "L2" => {
                            let feats = features_at_fill(bars, k, orders[idx].qty_requested,
                                                         inst, vol_mult, slip_ticks);
                            let pred = (l2.as_mut()
                                .expect("L2 requires exec model closure"))(&feats);
                            (pred + 0.5).floor().max(0.0) as i64
                        }
                        _ => panic!("unknown fill model"),
                    };
                    fill_px = base + sgn * slip_fill;
                }
                let cap = (rate * vol[k] as f64 + 1e-9).floor() as i64;
                let fill_qty = remaining.min(cap);
                if fill_qty <= 0 { continue; }

                orders[idx].qty_filled += fill_qty;
                orders[idx].px_filled = fill_px;
                orders[idx].ts_fill = if order_type_str == "limit" {
                    ts[k] + bar_dur - 1
                } else {
                    ts_fill
                };
                let unit_minor = fill_px * tick_size * lot_size * contract;
                let notional = unit_minor * fill_qty;
                let fee = round_half_away_pos(
                    fee_rate_bps * fee_mult * notional as f64 / 10000.0);
                orders[idx].fee += fee;
                cash -= sgn * notional;
                cash -= fee;
                position += sgn * fill_qty;
                trades.push(Trade {
                    order_id: orders[idx].order_id,
                    ts_send: orders[idx].ts_send,
                    ts_fill: orders[idx].ts_fill,
                    side: orders[idx].side.clone(),
                    qty_requested: fill_qty,
                    qty_filled: fill_qty,
                    px_requested: orders[idx].px_requested,
                    px_filled: orders[idx].px_filled,
                    fee,
                    liquidity: "taker".to_string(),
                });
            }

            if orders[idx].qty_filled >= orders[idx].qty_requested {
                orders[idx].status = "filled".to_string();
            } else {
                orders[idx].last_scan_bar = t + 1;
                still_open.push(pid);
            }
        }
        pending_ids = still_open;

        // --- E3.3/4: observation + policy ---
        let mut a = 0.0f64;
        if !matches!(sim.policy.kind.as_str(), "none") {
            let obs = Obs {
                close_tick: close_t as f64,
                t: t as f64,
                position,
                cash,
                equity: equity_at(close_t, cash, position),
                initial_cash: sim.initial_cash_minor,
                dd_now_bp,
                flat_for_day,
                volume: vol[t] as f64,
            };
            a = policy.act(&obs);
            let mode = if dd_now_bp > sim.policy.switch_dd_bp as f64 { "risk_off" } else { "base" };
            policy.set_mode(mode);
        }

        // --- E3.5/6: action application + risk layer (v1.2 multi-pending queue) ---
        // EXACT 1:1 port of Python EpisodeRunner._apply_action.

        // E3.5: quantization / forced flatten / order creation
        let mut order_created: Option<Order> = None;
        let mut q_star: i64 = 0;
        if flat_for_day {
            if position != 0 {
                let side = if position > 0 { "sell" } else { "buy" }.to_string();
                let mut o = Order {
                    order_id: next_order_id,
                    ts_send,
                    send_bar: t,
                    side,
                    qty_requested: position.abs(),
                    px_requested: close_t,
                    status: "pending".to_string(),
                    reason: String::new(),
                    ts_fill: 0,
                    qty_filled: 0,
                    px_filled: 0,
                    fee: 0,
                    intended_q_star: 0,
                    last_scan_bar: 0,
                    latency_ns: 0,
                    gap_ticks: 0,
                    slip_noise_z: 0.0,
                    draws_done: false,
                };
                next_order_id += 1;
                o.intended_q_star = 0;
                order_created = Some(o);
            }
        } else {
            if vpl_t > 0 {
                q_star = trunc_toward_zero((a * v_max as f64) / vpl_t as f64);
            }
            let dq = q_star - position;
            // keep_pending: any pending order with same intended target (§E3-5)
            let keep_pending = pending_ids.iter().any(|&pid| {
                orders.iter().find(|o| o.order_id == pid)
                    .map(|p| p.status == "pending" && p.intended_q_star == q_star)
                    .unwrap_or(false)
            });
            if dq != 0 && !keep_pending {
                let side = if dq > 0 { "buy" } else { "sell" }.to_string();
                let o = Order {
                    order_id: next_order_id,
                    ts_send,
                    send_bar: t,
                    side,
                    qty_requested: dq.abs(),
                    px_requested: close_t,
                    status: "pending".to_string(),
                    reason: String::new(),
                    ts_fill: 0,
                    qty_filled: 0,
                    px_filled: 0,
                    fee: 0,
                    intended_q_star: q_star,
                    last_scan_bar: 0,
                    latency_ns: 0,
                    gap_ticks: 0,
                    slip_noise_z: 0.0,
                    draws_done: false,
                };
                next_order_id += 1;
                order_created = Some(o);
            }
        }

        // E3.5 replace rule: cancel pending orders with different intended target
        if order_created.is_some() {
            for &pid in pending_ids.clone().iter() {
                if let Some(p) = orders.iter_mut().find(|o| o.order_id == pid) {
                    if p.status == "pending" && p.intended_q_star != q_star {
                        p.status = "cancelled".to_string();
                        p.reason = "replaced".to_string();
                    }
                }
            }
            pending_ids.retain(|&pid| {
                orders.iter().find(|o| o.order_id == pid)
                    .map(|p| p.status == "pending").unwrap_or(false)
            });
        }

        // E3.6: risk layer (post-fill ledger) — mirrors Python exactly
        if let Some(mut o) = order_created {
            let eq_t = equity_at(close_t, cash, position);
            if eq_t <= 0 {
                o.status = "risk_rejected".to_string();
                o.reason = "rejected_no_equity".to_string();
                n_rejected += 1;
            } else {
                let mut dq = if o.side == "buy" { o.qty_requested } else { -o.qty_requested };
                let mut q_target = if o.side == "buy" { position + dq } else { position - o.qty_requested };
                let mut max_abs = if vpl_t > 0 {
                    trunc_toward_zero((max_lev * eq_t as f64) / vpl_t as f64)
                } else { 0 };
                if max_pos_lots > 0 {
                    max_abs = max_abs.min(max_pos_lots);
                }
                if q_target.abs() > max_abs {
                    q_target = if q_target >= 0 { max_abs } else { -max_abs };
                    dq = q_target - position;
                    o.qty_requested = dq.abs();
                    if dq != 0 {
                        o.side = if dq > 0 { "buy" } else { "sell" }.to_string();
                    }
                    o.reason = "risk_clamped".to_string();
                    n_clamped += 1;
                }
                // cash sufficiency (no margin loans in v1)
                if o.side == "buy" && o.qty_requested > 0 {
                    let reserved: i64 = pending_ids.iter()
                        .filter_map(|&pid| orders.iter().find(|ord| ord.order_id == pid))
                        .filter(|p| p.status == "pending" && p.side == "buy")
                        .map(|p| p.qty_requested * value_per_lot(p.px_requested, inst))
                        .sum();
                    let available = cash - reserved;
                    let affordable = if vpl_t > 0 {
                        trunc_toward_zero(available as f64 / vpl_t as f64)
                    } else { 0 };
                    if o.qty_requested > affordable {
                        o.qty_requested = affordable.max(0);
                        o.reason = "cash_clamped".to_string();
                        n_clamped += 1;
                    }
                }
                if o.qty_requested == 0 {
                    o.status = "risk_rejected".to_string();
                    if o.reason.is_empty() {
                        o.reason = "zero_after_clamp".to_string();
                    }
                    n_rejected += 1;
                }
                if o.status != "risk_rejected" {
                    o.status = "pending".to_string();
                }
            }
            if o.status == "pending" {
                pending_ids.push(o.order_id);
            }
            orders.push(o);
        }

        // --- E3.7: metrics & termination ---
        let eq_now = equity_at(close_t, cash, position);
        equity_curve.push((ts[t], eq_now));
        if prev_equity > 0 {
            bar_returns.push((eq_now - prev_equity) as f64 / prev_equity as f64);
        } else {
            bar_returns.push(0.0);
        }
        prev_equity = eq_now;
        if eq_now > peak {
            peak = eq_now;
        }
        if peak > 0 {
            dd_now_bp = (peak - eq_now) as f64 / peak as f64 * 10000.0;
            if dd_now_bp > max_dd_bp {
                max_dd_bp = dd_now_bp;
            }
        }

        let day = ts[t].div_euclid(DAY_NS);
        if day != cur_day {
            cur_day = day;
            flat_for_day = false;
            equity_day_start = eq_now;
        } else if t == 0 {
            equity_day_start = eq_now;
        }

        if cash < 0 {
            terminated_reason = "bankruptcy".to_string();
            break;
        }
        if dd_limit_bp > 0 && peak > 0 && (eq_now as f64) < peak as f64 * (1.0 - dd_limit_bp as f64 / 10000.0) {
            terminated_reason = "max_drawdown".to_string();
            break;
        }
        if daily_loss_limit > 0 && (eq_now - equity_day_start) < -daily_loss_limit {
            flat_for_day = true;
        }
    }

    for &pid in &pending_ids {
        if let Some(p) = orders.iter_mut().find(|o| o.order_id == pid) {
            if p.status == "pending" {
                p.status = "cancelled".to_string();
                p.reason = "episode_end".to_string();
            }
        }
    }

    let final_equity = equity_curve.last().map(|e| e.1).unwrap_or(sim.initial_cash_minor);
    let pnl = final_equity - sim.initial_cash_minor;
    let ret_bp = pnl as f64 / sim.initial_cash_minor as f64 * 10000.0;
    let mean_r = if !bar_returns.is_empty() { bar_returns.iter().sum::<f64>() / bar_returns.len() as f64 } else { 0.0 };
    let std_r = if bar_returns.len() > 1 {
        let var = bar_returns.iter().map(|r| (r - mean_r) * (r - mean_r)).sum::<f64>()
            / (bar_returns.len() - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    let sharpe = if std_r > 0.0 { mean_r / std_r * (sim.bars_per_year as f64).sqrt() } else { 0.0 };

    let mut lats: Vec<i64> = orders.iter().filter(|o| o.status == "filled")
        .map(|o| o.ts_fill - o.ts_send).collect();
    lats.sort_unstable();

    let summary = Summary {
        pnl_minor: pnl,
        return_bp: ret_bp,
        max_drawdown_bp: max_dd_bp,
        n_trades: trades.len(),
        turnover_lots: trades.iter().map(|t| t.qty_filled).sum(),
        fees_minor: trades.iter().map(|t| t.fee).sum(),
        survived: terminated_reason == "end_of_data",
        terminated_reason,
        sharpe_est: sharpe,
        latency_p50_ns: percentile(&lats, 0.50),
        latency_p95_ns: percentile(&lats, 0.95),
        seed: base_seed,
        episode_id,
        n_bars: equity_curve.len(),
        n_orders: orders.len(),
        n_rejected,
        n_risk_clamped: n_clamped,
    };

    EpisodeResult { summary, trades, orders, equity: equity_curve }
}
