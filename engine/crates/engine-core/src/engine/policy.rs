//! Policy interface and deterministic dummy policies (§E3/E5).

use super::obs::Obs;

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
