//! Policy observation and fill-time features (§E3.3/E5-L2).

use crate::types::Instrument;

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
