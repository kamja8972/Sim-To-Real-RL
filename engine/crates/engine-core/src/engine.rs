//! Reference trading engine (engine_spec §E) — parity ground truth for the Python engine.
//! Loop order (§E3): data -> fills -> obs -> policy -> quantize/order -> risk -> metrics.

use crate::rng::{derive_episode_seed, SplitMix64};
use crate::types::{Instrument, Randomization, SimConfig};

/// Nanoseconds per UTC day (day-boundary detection for daily-loss rules).
pub const DAY_NS: i64 = 86_400_000_000_000;

#[inline]
/// Float-to-integer truncation toward zero (matches Python `int()`) — §E4.
pub fn trunc_toward_zero(x: f64) -> i64 {
    // Rust float->int cast truncates toward zero, same as Python int().
    x as i64
}

#[inline]
/// Rounds a non-negative float half-away-from-zero — §E2/E5 rounding rule.
pub fn round_half_away_pos(x: f64) -> i64 {
    (x + 0.5).floor() as i64
}

#[inline]
/// Notional value of one lot at `px_tick` (minor units) — §E2 conversion.
pub fn value_per_lot(px_tick: i64, inst: &Instrument) -> i64 {
    px_tick * inst.tick_size * inst.lot_size * inst.contract_size
}

/// One order record with final status and RNG draw results (§E11 orders.csv row).
#[derive(Debug, Clone)]
pub struct Order {
    /// Monotonic order id (1-based, per episode).
    pub order_id: i64,
    /// Send timestamp: send-bar start + bar_duration - 1.
    pub ts_send: i64,
    /// Index of the bar that created the order.
    pub send_bar: usize,
    /// "buy" | "sell".
    pub side: String,
    /// Requested quantity (lots).
    pub qty_requested: i64,
    /// Send-bar close price (ticks) — recorded as requested price.
    pub px_requested: i64,
    /// pending | filled | cancelled | risk_rejected.
    pub status: String,
    /// Machine reason: replaced | risk_clamped | cash_clamped | zero_after_clamp | beyond_data | episode_end | "".
    pub reason: String,
    /// Fill timestamp (ts_send + latency).
    pub ts_fill: i64,
    /// Filled quantity (lots; v1 = qty_requested).
    pub qty_filled: i64,
    /// Fill price (ticks).
    pub px_filled: i64,
    /// Commission charged (minor units).
    pub fee: i64,
    /// Intended target position when the order was created (keep-pending rule).
    pub intended_q_star: i64,
    /// Next bar index to scan for fills (partial fills, D2).
    pub last_scan_bar: usize,
    /// Drawn latency (nanoseconds).
    pub latency_ns: i64,
    /// Drawn adverse gap (ticks; 0 when not triggered).
    pub gap_ticks: i64,
    /// Drawn standard-normal slippage noise.
    pub slip_noise_z: f64,
    /// Whether the one-time per-order RNG draws have been consumed (§E8).
    pub draws_done: bool,
}

/// One executed fill (§E11 trades.csv row).
#[derive(Debug, Clone)]
pub struct Trade {
    /// Originating order id.
    pub order_id: i64,
    /// Order send timestamp.
    pub ts_send: i64,
    /// Fill timestamp.
    pub ts_fill: i64,
    /// "buy" | "sell".
    pub side: String,
    /// Requested quantity (lots).
    pub qty_requested: i64,
    /// Filled quantity (lots).
    pub qty_filled: i64,
    /// Requested price (send-bar close, ticks).
    pub px_requested: i64,
    /// Fill price (ticks).
    pub px_filled: i64,
    /// Commission (minor units).
    pub fee: i64,
    /// Liquidity flag (v1: always "taker").
    pub liquidity: String,
}

/// Episode-level metrics (§E7/E9) — serialized to summary.json.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Summary {
    /// Final equity minus initial cash (minor units).
    pub pnl_minor: i64,
    /// PnL as basis points of initial cash.
    pub return_bp: f64,
    /// Max peak-to-trough drawdown (bp).
    pub max_drawdown_bp: f64,
    /// Number of fills.
    pub n_trades: usize,
    /// Sum of |qty_filled| (lots).
    pub turnover_lots: i64,
    /// Sum of fees (minor units).
    pub fees_minor: i64,
    /// True iff terminated_reason == "end_of_data".
    pub survived: bool,
    /// end_of_data | bankruptcy | max_drawdown.
    pub terminated_reason: String,
    /// Annualized Sharpe estimate over per-bar equity returns.
    pub sharpe_est: f64,
    /// Median order latency (ns).
    pub latency_p50_ns: f64,
    /// 95th percentile order latency (ns).
    pub latency_p95_ns: f64,
    /// Base seed used for this episode.
    pub seed: u64,
    /// Episode id.
    pub episode_id: i64,
    /// Number of bars processed (equity marks).
    pub n_bars: usize,
    /// Total order records (including rejected/cancelled).
    pub n_orders: usize,
    /// Orders rejected by the risk layer.
    pub n_rejected: usize,
    /// Orders clamped by risk/cash rules.
    pub n_risk_clamped: usize,
}

/// Full episode output: summary, trades, orders, and the per-bar equity curve.
pub struct EpisodeResult {
    /// Episode-level metrics (§E7).
    pub summary: Summary,
    /// Fill records (§E11 trades.csv order).
    pub trades: Vec<Trade>,
    /// Order records with final status (§E11 orders.csv order).
    pub orders: Vec<Order>,
    /// (bar ts, marked equity) per processed bar.
    pub equity: Vec<(i64, i64)>,
}

/// Observation passed to policies (§E3.3).
/// E5-L2 feature vector (8, f32 after f64 computation). Order is part of the spec.
pub fn features_at_fill(bars: &crate::types::Bars, fill_bar: usize, qty: i64,
                        _inst: &Instrument, vol_mult: f64, slip_ticks: f64) -> [f32; 8] {
    let c = &bars.close;
    let v = &bars.volume;
    let t = fill_bar;
    let lo20 = t.saturating_sub(20);
    let cnt20 = (t + 1 - lo20) as f64;
    let adv = v[lo20..=t].iter().sum::<i64>() as f64 / cnt20;
    let qty_over_adv = if adv > 0.0 { qty as f64 / adv } else { 0.0 };

    let ret = |k: usize| -> f64 {
        if k > t { return 0.0; }
        let prev = c[t - k];
        if prev <= 0 || c[t] <= 0 { 0.0 } else { (c[t] as f64 / prev as f64).ln() }
    };
    let vmean = |k: usize| -> f64 {
        let lo = t.saturating_sub(k - 1);
        let cnt = (t + 1 - lo) as f64;
        v[lo..=t].iter().sum::<i64>() as f64 / cnt
    };
    let v5 = vmean(5);
    let v20 = vmean(20);
    let vratio = if v20 > 0.0 { v5 / v20 } else { 0.0 };
    let bb = 0i64; // bars store bid/ask; use provided columns via Bars? handled by caller fields
    let _ = bb;
    let spread_bp = if bars.best_ask.len() > t && bars.best_bid.len() > t {
        let ask = bars.best_ask[t]; let bid = bars.best_bid[t];
        if c[t] > 0 && ask > bid { (ask - bid) as f64 / c[t] as f64 * 10000.0 } else { 0.0 }
    } else { 0.0 };
    [
        (qty_over_adv) as f32,
        (qty as f64 + 1.0).ln() as f32,
        ret(5) as f32,
        ret(20) as f32,
        vratio as f32,
        spread_bp as f32,
        vol_mult as f32,
        slip_ticks as f32,
    ]
}

/// Observation passed to policies (§E3.3) — mirrors Python build_obs fields.
pub struct Obs {
    /// Current bar close (ticks as f64).
    pub close_tick: f64,
    /// Current bar index as f64.
    pub t: f64,
    /// Current position (lots, signed).
    pub position: i64,
    /// Cash balance (minor units).
    pub cash: i64,
    /// Marked equity: cash + position x value_per_lot(close).
    pub equity: i64,
    /// Episode initial cash.
    pub initial_cash: i64,
    /// Current drawdown from running peak (bp).
    pub dd_now_bp: f64,
    /// Whether the daily-loss flatten flag is active.
    pub flat_for_day: bool,
    /// Current bar volume (lots as f64).
    pub volume: f64,
}

/// Policy interface: one action per bar from the current observation.
pub trait Policy {
    /// Returns the continuous action in [-1, 1] for this bar.
    fn act(&mut self, obs: &Obs) -> f64;

    /// Composite-policy hook (§E10); default is a no-op.
    fn set_mode(&mut self, _mode: &str) {}
}

/// Null policy: always action 0 (baseline runs).
pub struct NoPolicy;
impl Policy for NoPolicy {
    fn act(&mut self, _obs: &Obs) -> f64 {
        0.0
    }
}

/// Deterministic sine policy (parity workhorse): a = amp * sin(2*pi*t/period).
pub struct DummySine {
    /// Sine period in bars.
    pub period: i64,
    /// Sine amplitude.
    pub amplitude: f64,
    /// Internal bar counter.
    pub t: i64,
}
impl Policy for DummySine {
    fn act(&mut self, _obs: &Obs) -> f64 {
        let a = self.amplitude * (2.0 * std::f64::consts::PI * self.t as f64 / self.period as f64).sin();
        self.t += 1;
        a.clamp(-1.0, 1.0)
    }
}

/// Price-reversion dummy: a = tanh((ref - close) / (0.01 * ref)).
pub struct DummyChase {
    /// Reference (anchor) price.
    pub ref_price: f64,
}
impl Policy for DummyChase {
    fn act(&mut self, obs: &Obs) -> f64 {
        ((self.ref_price - obs.close_tick) / (0.01 * self.ref_price)).tanh().clamp(-1.0, 1.0)
    }
}

/// Scenario parameters resolved from randomization draws (§E9).
pub struct Scenario {
    /// Fee multiplier applied to instrument fee_rate_bps.
    pub fee_mult: f64,
    /// Base slippage in ticks (NaN = use sim default).
    pub slip_ticks: f64,
    /// Slippage noise std (NaN = use sim default).
    pub noise_std: f64,
    /// Linear impact lambda (NaN = use sim default).
    pub impact_lambda: f64,
    /// Per-order gap probability (NaN = use sim default).
    pub gap_prob: f64,
    /// Gap size upper bound in ticks (-1 = use sim default).
    pub gap_max_ticks: i64,
    /// Volatility regime values (None = no randomization).
    pub vol_values: Option<Vec<f64>>,
    /// Per-bar regime switch probability.
    pub vol_switch_prob: f64,
    /// Current volatility multiplier.
    pub vol_mult: f64,
}

/// Episode-start scenario draws in the FIXED order of §E8.
fn scenario_draws(rand: &Option<Randomization>, rng: &mut SplitMix64) -> Scenario {
    let mut sc = Scenario {
        fee_mult: 1.0,
        slip_ticks: f64::NAN, // resolved by caller against sim defaults
        noise_std: f64::NAN,
        impact_lambda: f64::NAN,
        gap_prob: f64::NAN,
        gap_max_ticks: -1,
        vol_values: None,
        vol_switch_prob: 0.0,
        vol_mult: 1.0,
    };
    if let Some(rand) = rand {
        if let Some(s) = &rand.scenarios {
            if let Some(d) = s.get("fee_multiplier") {
                sc.fee_mult = rng.uniform(d.low.unwrap(), d.high.unwrap());
            }
            if let Some(d) = s.get("slippage_ticks") {
                sc.slip_ticks = rng.uniform_int(d.low.unwrap() as i64, d.high.unwrap() as i64) as f64;
            }
            if let Some(d) = s.get("slippage_noise_std") {
                sc.noise_std = rng.uniform(d.low.unwrap(), d.high.unwrap());
            }
            if let Some(d) = s.get("impact_lambda") {
                sc.impact_lambda = rng.uniform(d.low.unwrap(), d.high.unwrap());
            }
            if let Some(d) = s.get("gap_prob") {
                sc.gap_prob = rng.uniform(d.low.unwrap(), d.high.unwrap());
            }
            if let Some(d) = s.get("gap_max_ticks") {
                sc.gap_max_ticks = rng.uniform_int(d.low.unwrap() as i64, d.high.unwrap() as i64);
            }
            if let Some(d) = s.get("vol_regime_mult") {
                let values = d.values.clone().unwrap();
                let idx = rng.choice_index(values.len());
                sc.vol_values = Some(values);
                sc.vol_switch_prob = d.switch_prob.unwrap();
                sc.vol_mult = sc.vol_values.as_ref().unwrap()[idx];
            }
        }
    }
    sc
}

/// Linear-interpolation percentile over a sorted list (§E7).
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
    let mut last_fee: i64 = 0;
    let mut last_dq_exec: i64 = 0;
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
            let u = rng.next_f64();
            let u = rng.next_f64();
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
                last_fee = fee;
                last_dq_exec = sgn * fill_qty;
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
                let mut o = Order {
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
