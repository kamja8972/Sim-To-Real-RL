//! Math and unit-conversion helpers shared by the engine modules (§E2/E4/E7).

use crate::types::Instrument;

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

/// Linear-interpolation percentile over a sorted list (§E7).
pub(crate) fn percentile(sorted: &[i64], q: f64) -> f64 {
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
