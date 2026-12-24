//! Randomization scenario resolution (§E8/E9).

use crate::rng::SplitMix64;
use crate::types::Randomization;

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
pub(crate) fn scenario_draws(rand: &Option<Randomization>, rng: &mut SplitMix64) -> Scenario {
    let mut sc = Scenario {
        fee_mult: 1.0,
        slip_ticks: f64::NAN,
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
