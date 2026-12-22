//! Multi-asset engine (engine_spec E14, v1.3): N instruments, one shared account.
//!
//! Mirrors `engine.rs` bar-for-bar. Contract: a 1-asset multi run is identical to
//! single-asset mode. Loop order (E14.3): data -> vol_switch draw -> fills in
//! asset index order -> policy vector -> quantize/order in asset index order ->
//! risk with shared margin -> account-level metrics. RNG draws are consumed in
//! (bar, asset index, FIFO) order.

use crate::engine::{
    round_half_away_pos, scenario_draws, trunc_toward_zero, value_per_lot,
    Order, Summary, Trade,
};
use crate::rng::{derive_episode_seed, SplitMix64};
use crate::types::{Instrument, Randomization, SimConfig};

const DAY_NS: i64 = 86_400_000_000_000;

/// Multi-asset fill row (E14.4): instrument_id precedes the E11 trade fields.
#[derive(Debug, Clone)]
pub struct MultiTrade {
    /// Instrument the fill belongs to.
    pub instrument_id: i32,
    /// E11 trade record.
    pub trade: Trade,
}

/// Multi-asset order row (E14.4): instrument_id precedes the E11 order fields.
#[derive(Debug, Clone)]
pub struct MultiOrder {
    /// Instrument the order belongs to.
    pub instrument_id: i32,
    /// E11 order record.
    pub order: Order,
}

/// Full multi-asset episode output (E14.4).
pub struct MultiEpisodeResult {
    /// Account-level metrics (E7 schema, sums across assets).
    pub summary: Summary,
    /// Fill records with instrument tag.
    pub trades: Vec<MultiTrade>,
    /// Order records with instrument tag.
    pub orders: Vec<MultiOrder>,
    /// (bar ts, account equity) per processed bar.
    pub equity: Vec<(i64, i64)>,
}

/// Observation passed to multi policies (E14.3-4).
pub struct MultiObs {
    /// Current bar index as f64.
    pub t: f64,
    /// Shared cash balance (minor units).
    pub cash: i64,
    /// Account equity: cash + sum(position_i x vpl_i(close_i)).
    pub equity: i64,
    /// Current drawdown from running peak (bp).
    pub dd_now_bp: f64,
    /// Whether the account-wide daily-loss flatten flag is active.
    pub flat_for_day: bool,
    /// Per-asset positions (lots, signed).
    pub positions: Vec<i64>,
    /// Per-asset bar closes (ticks as f64).
    pub closes: Vec<f64>,
    /// Per-asset bar volumes (lots as f64).
    pub volumes: Vec<f64>,
}

/// Vector policy interface: one action per asset per bar (E14.3-4).
pub trait MultiPolicy {
    /// Returns one continuous action in [-1, 1] per asset.
    fn act(&mut self, obs: &MultiObs) -> Vec<f64>;
}

/// Null multi policy: zero action for every asset.
pub struct NoPolicyMulti;
impl MultiPolicy for NoPolicyMulti {
    fn act(&mut self, _obs: &MultiObs) -> Vec<f64> {
        Vec::new()
    }
}

/// Deterministic multi-asset sine (E14.3-4):
/// a_i = amplitude * sin(2*pi*t/period + i*pi/N).
pub struct DummySineMulti {
    /// Sine period in bars.
    pub period: i64,
    /// Sine amplitude.
    pub amplitude: f64,
    /// Number of assets.
    pub n: usize,
    /// Internal bar counter (incremented per act call).
    pub t: i64,
}
impl MultiPolicy for DummySineMulti {
    fn act(&mut self, _obs: &MultiObs) -> Vec<f64> {
        let t = self.t as f64;
        self.t += 1;
        (0..self.n)
            .map(|i| {
                let a = self.amplitude
                    * (2.0 * std::f64::consts::PI * t / self.period as f64
                        + i as f64 * std::f64::consts::PI / self.n as f64)
                        .sin();
                a.clamp(-1.0, 1.0)
            })
            .collect()
    }
}

/// Linear-interpolation percentile over a sorted list (E7).
fn percentile(sorted: &[i64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let p = ((sorted.len() - 1) as f64) * q;
    let lo = p.floor() as usize;
    let hi = p.ceil() as usize;
    if lo == hi {
        return sorted[lo] as f64;
    }
    sorted[lo] as f64 + ((sorted[hi] - sorted[lo]) as f64) * (p - lo as f64)
}

/// Runs a full multi-asset episode per E14 with a vector `policy`.
pub fn run_episode_multi(
    bars_list: &[crate::types::Bars],
    insts: &[Instrument],
    sim: &SimConfig,
    rand: &Option<Randomization>,
    policy: &mut dyn MultiPolicy,
    base_seed: u64,
    episode_id: i64,
) -> MultiEpisodeResult {
    let n_assets = bars_list.len();
    assert!(n_assets > 0, "E14: instruments list is empty");
    assert_eq!(insts.len(), n_assets, "E14: insts length mismatch");
    // E14.1 invariant: identical ts grids.
    for b in bars_list {
        assert_eq!(b.ts.len(), bars_list[0].ts.len(), "E14.1: bar count mismatch");
        for (k, &v) in b.ts.iter().enumerate() {
            assert_eq!(v, bars_list[0].ts[k], "E14.1: ts grids must be identical");
        }
    }
    let ts = &bars_list[0].ts;
    let n = ts.len();
    let bar_dur = if n >= 2 {
        (1..n).map(|i| ts[i] - ts[i - 1]).min().unwrap()
    } else {
        60 * 1_000_000_000
    };

    let mut rng = SplitMix64::new(derive_episode_seed(base_seed, episode_id as u64));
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

    let v_max = sim.risk.v_max_minor;
    let max_pos_lots = sim.risk.max_position_lots;
    let max_lev = sim.risk.max_leverage;
    let dd_limit_bp = sim.risk.max_drawdown_bp;
    let daily_loss_limit = sim.risk.daily_loss_limit_minor;
    let fill_model = sim.exec.fill_model.clone();
    let order_type_str = sim.exec.order_type.clone();
    let limit_offset = sim.exec.limit_offset_ticks;
    let rate = sim.exec.participation_rate;

    let mut cash = sim.initial_cash_minor;
    let mut positions: Vec<i64> = vec![0; n_assets];
    let mut peak = sim.initial_cash_minor;
    let mut equity_day_start = sim.initial_cash_minor;
    let mut cur_day = ts[0].div_euclid(DAY_NS);
    let mut flat_for_day = false;
    let mut max_dd_bp: f64 = 0.0;
    let mut dd_now_bp: f64 = 0.0;
    let mut orders: Vec<Order> = Vec::new();
    let mut order_asset: Vec<usize> = Vec::new(); // orders[k] belongs to asset order_asset[k]
    let mut pending_ids: Vec<Vec<i64>> = vec![Vec::new(); n_assets];
    let mut trades: Vec<Trade> = Vec::new();
    let mut trade_inst: Vec<i32> = Vec::new();
    let mut equity_curve: Vec<(i64, i64)> = Vec::new();
    let mut next_order_id: i64 = 1;
    let mut terminated_reason = "end_of_data".to_string();
    let mut n_rejected: usize = 0;
    let mut n_clamped: usize = 0;
    let mut bar_returns: Vec<f64> = Vec::new();
    let mut prev_equity = sim.initial_cash_minor;

    for t in 0..n {
        let closes: Vec<i64> = (0..n_assets).map(|i| bars_list[i].close[t]).collect();

        // E14.3-2: vol_switch draw, once per bar, before any fills.
        if let Some(values) = &vol_values {
            let u = rng.next_f64();
            if u < vol_switch_prob {
                let idx = rng.choice_index(values.len());
                vol_mult = values[idx];
            }
        }

        // E14.3-3: fills in asset index order (E3-2/E5/E13 per asset).
        for i in 0..n_assets {
            let inst = &insts[i];
            let bars_i = &bars_list[i];
            let op_i = &bars_i.open;
            let lo_i = &bars_i.low;
            let hi_i = &bars_i.high;
            let vlm_i = &bars_i.volume;
            let tick_size = inst.tick_size;
            let lot_size = inst.lot_size;
            let contract = inst.contract_size;
            let fee_rate_bps = inst.fee_rate_bps as f64;
            let mut still_open: Vec<i64> = Vec::new();
            let ids_snapshot = pending_ids[i].clone();
            for pid in ids_snapshot {
                let idx = match orders.iter().position(|o| o.order_id == pid) {
                    Some(k) => k,
                    None => continue,
                };
                if orders[idx].status != "pending" { continue; }
                if !orders[idx].draws_done {
                    if let Some(rand) = rand {
                        if let Some(s) = &rand.scenarios {
                            if let Some(d) = s.get("latency_ns") {
                                orders[idx].latency_ns = rng.uniform_int(
                                    d.low.unwrap() as i64, d.high.unwrap() as i64);
                            }
                        }
                    }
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
                while j < n && ts[j] < ts_fill { j += 1; }
                if j >= n {
                    orders[idx].status = "cancelled".to_string();
                    orders[idx].reason = "beyond_data".to_string();
                    continue;
                }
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
                            lo_i[k] <= limit_px
                        } else {
                            hi_i[k] >= limit_px
                        };
                        if !ok { continue; }
                        fill_px = limit_px;
                    } else {
                        let base = op_i[k];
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
                                let sum_v: i64 = vlm_i[lo..orders[idx].send_bar + 1].iter().sum();
                                let adv = sum_v as f64 / cnt;
                                let imp = if adv > 0.0 {
                                    impact_lambda * (orders[idx].qty_requested as f64 / adv)
                                } else { 0.0 };
                                let slip_raw = slip_ticks
                                    + orders[idx].gap_ticks as f64 + imp
                                    + orders[idx].slip_noise_z * noise_std * vol_mult;
                                (slip_raw + 0.5).floor().max(0.0) as i64
                            }
                            _ => panic!("E14: L2 exec model not supported in multi mode (v1.3)"),
                        };
                        fill_px = base + sgn * slip_fill;
                    }
                    let cap = (rate * vlm_i[k] as f64 + 1e-9).floor() as i64;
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
                    let fee = round_half_away_pos(fee_rate_bps * fee_mult * notional as f64 / 10000.0);
                    orders[idx].fee += fee;
                    cash -= sgn * notional;
                    cash -= fee;
                    positions[i] += sgn * fill_qty;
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
                    trade_inst.push(inst.instrument_id);
                }
                if orders[idx].qty_filled >= orders[idx].qty_requested {
                    orders[idx].status = "filled".to_string();
                } else {
                    orders[idx].last_scan_bar = t + 1;
                    still_open.push(pid);
                }
            }
            pending_ids[i] = still_open;
        }

        // E14.3-4: vector policy.
        let eq_mark = cash + (0..n_assets)
            .map(|i| positions[i] * value_per_lot(closes[i], &insts[i]))
            .sum::<i64>();
        let a_vec: Vec<f64> = {
            let obs = MultiObs {
                t: t as f64,
                cash,
                equity: eq_mark,
                dd_now_bp,
                flat_for_day,
                positions: positions.clone(),
                closes: closes.iter().map(|&c| c as f64).collect(),
                volumes: (0..n_assets).map(|i| bars_list[i].volume[t] as f64).collect(),
            };
            let mut v = policy.act(&obs);
            v.resize(n_assets, 0.0);
            v
        };

        // E14.3-5/6: quantize + order per asset with shared-margin risk.
        let mut committed: Vec<i64> = positions.clone();
        let ts_send = ts[t] + bar_dur - 1;
        for i in 0..n_assets {
            let inst = &insts[i];
            let close_i = closes[i];
            let vpl_t = value_per_lot(close_i, inst);
            let a = a_vec[i];
            let mut order_created: Option<Order> = None;
            let mut q_star: i64 = 0;
            if flat_for_day {
                if positions[i] != 0 {
                    let side = if positions[i] > 0 { "sell" } else { "buy" }.to_string();
                    let o = Order {
                        order_id: next_order_id,
                        ts_send,
                        send_bar: t,
                        side,
                        qty_requested: positions[i].abs(),
                        px_requested: close_i,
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
                    order_created = Some(o);
                }
            } else {
                if vpl_t > 0 {
                    q_star = trunc_toward_zero((a * v_max as f64) / vpl_t as f64);
                }
                let dq = q_star - positions[i];
                let keep_pending = pending_ids[i].iter().any(|&pid| {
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
                        px_requested: close_i,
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

            if order_created.is_some() {
                for &pid in pending_ids[i].clone().iter() {
                    if let Some(p) = orders.iter_mut().find(|o| o.order_id == pid) {
                        if p.status == "pending" && p.intended_q_star != q_star {
                            p.status = "cancelled".to_string();
                            p.reason = "replaced".to_string();
                        }
                    }
                }
                pending_ids[i].retain(|&pid| {
                    orders.iter().find(|o| o.order_id == pid)
                        .map(|p| p.status == "pending").unwrap_or(false)
                });
            }

            if let Some(mut o) = order_created {
                let eq_t = cash + (0..n_assets)
                    .map(|j| positions[j] * value_per_lot(closes[j], &insts[j]))
                    .sum::<i64>();
                if eq_t <= 0 {
                    o.status = "risk_rejected".to_string();
                    o.reason = "rejected_no_equity".to_string();
                    n_rejected += 1;
                } else {
                    let mut dq = if o.side == "buy" { o.qty_requested } else { -o.qty_requested };
                    let mut q_target = positions[i] + dq;
                    // E14.3-6 shared-margin leverage (account-level).
                    let other: i64 = (0..n_assets)
                        .filter(|&j| j != i)
                        .map(|j| (committed[j] * value_per_lot(closes[j], &insts[j])).abs())
                        .sum();
                    let budget = max_lev * eq_t as f64 - other as f64;
                    let mut max_abs = if vpl_t > 0 {
                        trunc_toward_zero(budget / vpl_t as f64)
                    } else { 0 };
                    if max_pos_lots > 0 {
                        max_abs = max_abs.min(max_pos_lots);
                    }
                    if q_target.abs() > max_abs {
                        q_target = if q_target >= 0 { max_abs } else { -max_abs };
                        dq = q_target - positions[i];
                        o.qty_requested = dq.abs();
                        if dq != 0 {
                            o.side = if dq > 0 { "buy" } else { "sell" }.to_string();
                        }
                        o.reason = "risk_clamped".to_string();
                        n_clamped += 1;
                    }
                    if o.side == "buy" && o.qty_requested > 0 {
                        let reserved: i64 = (0..n_assets)
                            .flat_map(|j| pending_ids[j].iter().copied())
                            .filter_map(|pid| orders.iter().find(|ord| ord.order_id == pid))
                            .filter(|p| p.status == "pending" && p.side == "buy")
                            .map(|p| {
                                let j = order_asset[orders.iter()
                                    .position(|ord| ord.order_id == p.order_id).unwrap_or(0)];
                                p.qty_requested * value_per_lot(p.px_requested, &insts[j])
                            })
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
                    pending_ids[i].push(o.order_id);
                    let dq_signed = if o.side == "buy" { o.qty_requested } else { -o.qty_requested };
                    committed[i] = positions[i] + dq_signed;
                } else {
                    committed[i] = positions[i];
                }
                order_asset.push(i);
                orders.push(o);
            } else {
                committed[i] = positions[i];
            }
        }

        // E14.3-7: account-level metrics & termination.
        let eq_now = cash + (0..n_assets)
            .map(|i| positions[i] * value_per_lot(closes[i], &insts[i]))
            .sum::<i64>();
        equity_curve.push((ts[t], eq_now));
        if prev_equity > 0 {
            bar_returns.push((eq_now - prev_equity) as f64 / prev_equity as f64);
        } else {
            bar_returns.push(0.0);
        }
        prev_equity = eq_now;
        if eq_now > peak { peak = eq_now; }
        if peak > 0 {
            dd_now_bp = (peak - eq_now) as f64 / peak as f64 * 10000.0;
            if dd_now_bp > max_dd_bp { max_dd_bp = dd_now_bp; }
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
        if dd_limit_bp > 0 && peak > 0
            && (eq_now as f64) < peak as f64 * (1.0 - dd_limit_bp as f64 / 10000.0) {
            terminated_reason = "max_drawdown".to_string();
            break;
        }
        if daily_loss_limit > 0 && (eq_now - equity_day_start) < -daily_loss_limit {
            flat_for_day = true;
        }
    }

    for ids in pending_ids.iter() {
        for &pid in ids {
            if let Some(p) = orders.iter_mut().find(|o| o.order_id == pid) {
                if p.status == "pending" {
                    p.status = "cancelled".to_string();
                    p.reason = "episode_end".to_string();
                }
            }
        }
    }

    let final_equity = equity_curve.last().map(|e| e.1).unwrap_or(sim.initial_cash_minor);
    let pnl = final_equity - sim.initial_cash_minor;
    let ret_bp = pnl as f64 / sim.initial_cash_minor as f64 * 10000.0;
    let mean_r = if !bar_returns.is_empty() {
        bar_returns.iter().sum::<f64>() / bar_returns.len() as f64
    } else { 0.0 };
    let std_r = if bar_returns.len() > 1 {
        let var = bar_returns.iter().map(|r| (r - mean_r) * (r - mean_r)).sum::<f64>()
            / (bar_returns.len() - 1) as f64;
        var.sqrt()
    } else { 0.0 };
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

    let trades_m: Vec<MultiTrade> = trades.into_iter().zip(trade_inst.into_iter())
        .map(|(trade, instrument_id)| MultiTrade { instrument_id, trade })
        .collect();
    let orders_m: Vec<MultiOrder> = orders.into_iter().zip(order_asset.into_iter())
        .map(|(order, ai)| MultiOrder { instrument_id: insts[ai].instrument_id, order })
        .collect();

    MultiEpisodeResult { summary, trades: trades_m, orders: orders_m, equity: equity_curve }
}
