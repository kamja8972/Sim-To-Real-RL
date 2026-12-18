//! engine-mc: parallel Monte Carlo episode runner (rayon) + aggregation.
#![deny(missing_docs)]

use engine_core::engine::{run_episode, Policy};
use engine_core::types::{Bars, Instrument, SimConfig};

/// Builds a policy for one episode. `bars` is shared; ONNX policies own feature state.
/// # Panics
/// Panics on unsupported policy kinds or ONNX load failures.
pub fn build_policy(sim: &SimConfig, first_close: i64,
                    bars: std::sync::Arc<engine_core::types::Bars>, tick_mul: i64,
                    model_repo: &std::path::Path) -> Box<dyn Policy + Send> {
    use engine_core::engine::{DummyChase, DummySine, NoPolicy};
    match sim.policy.kind.as_str() {
        "none" => Box::new(NoPolicy),
        "dummy_sine" => {
            let (period, amplitude) = match &sim.policy.params {
                Some(toml::Value::Table(t)) => (
                    t.get("period").and_then(|v| v.as_integer()).unwrap_or(200),
                    t.get("amplitude").and_then(|v| v.as_float()).unwrap_or(0.6),
                ),
                _ => (200, 0.6),
            };
            Box::new(DummySine { period, amplitude, t: 0 })
        }
        "dummy_chase" => Box::new(DummyChase { ref_price: first_close as f64 }),
        "onnx" => {
            let p = resolve_abs(model_repo, &sim.policy.path);
            Box::new(engine_ort::OnnxPolicy::load(&p, bars, tick_mul, sim.initial_cash_minor)
                .expect("onnx policy load"))
        }
        "composite" => {
            let base = engine_ort::OnnxPolicy::load(&resolve_abs(model_repo, &sim.policy.path),
                bars.clone(), tick_mul, sim.initial_cash_minor).expect("base policy");
            let ro = engine_ort::OnnxPolicy::load(&resolve_abs(model_repo, &sim.policy.path_risk_off),
                bars, tick_mul, sim.initial_cash_minor).expect("risk_off policy");
            Box::new(engine_ort::Composite { base, risk_off: ro, mode: "base".to_string() })
        }
        other => panic!("policy type {} not supported in mc", other),
    }
}

fn resolve_abs(repo: &std::path::Path, p: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(p);
    if path.is_absolute() { path.to_path_buf() } else { repo.join(p) }
}

/// Runs episodes [base_seed, base_seed + n_episodes) x episode ids 0..n_episodes.
/// Runs `n_episodes` independent episodes in parallel and returns their summaries.
pub fn run_monte_carlo(
    bars: &Bars,
    inst: &Instrument,
    sim: &SimConfig,
    rand: &Option<engine_core::types::Randomization>,
    base_seed: u64,
    n_episodes: usize,
    model_repo: &std::path::Path,
) -> Vec<engine_core::engine::Summary> {
    use rayon::prelude::*;
    let first_close = bars.close[0];
    let tick_mul = inst.tick_size * inst.lot_size * inst.contract_size;
    let bars_arc: std::sync::Arc<Bars> = std::sync::Arc::new(Bars {
        ts: bars.ts.clone(), open: bars.open.clone(), high: bars.high.clone(),
        low: bars.low.clone(), close: bars.close.clone(), volume: bars.volume.clone(),
        best_bid: bars.best_bid.clone(), best_ask: bars.best_ask.clone(),
        bid_size: bars.bid_size.clone(), ask_size: bars.ask_size.clone(),
    });
    (0..n_episodes as u64)
        .into_par_iter()
        .map(|ep| {
            let mut policy = build_policy(sim, first_close, bars_arc.clone(), tick_mul, model_repo);
            let res = run_episode(&bars_arc, inst, sim, rand, policy.as_mut(),
                                  base_seed, ep as i64, None);
            res.summary
        })
        .collect()
}

/// Aggregated Monte Carlo statistics across episode summaries.
#[derive(serde::Serialize)]
pub struct McReport {
    /// Number of episodes aggregated.
    pub n_episodes: usize,
    /// Fraction of episodes that ended normally (survived).
    pub survival_rate: f64,
    /// Arithmetic mean of per-episode returns (bp).
    pub mean_return_bp: f64,
    /// Median per-episode return (bp).
    pub median_return_bp: f64,
    /// 5th percentile of returns (bp).
    pub p05_return_bp: f64,
    /// 95th percentile of returns (bp).
    pub p95_return_bp: f64,
    /// Mean of per-episode max drawdowns (bp).
    pub mean_max_dd_bp: f64,
    /// 95th percentile of max drawdowns (bp).
    pub p95_max_dd_bp: f64,
    /// Mean of per-episode Sharpe estimates.
    pub mean_sharpe: f64,
    /// Count of episodes terminated by bankruptcy.
    pub bankruptcies: usize,
    /// Count of episodes terminated by max drawdown.
    pub dd_terminations: usize,
    /// Mean number of fills per episode.
    pub mean_trades: f64,
    /// Sum of fees across all episodes (minor units).
    pub total_fees_minor: i64,
}

/// Linear-interpolation percentile of a vector (copied from engine spec E7).
fn percentile_f64(mut v: Vec<f64>, q: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = ((v.len() - 1) as f64) * q;
    let lo = p.floor() as usize;
    let hi = p.ceil() as usize;
    if lo == hi { return v[lo]; }
    v[lo] + (v[hi] - v[lo]) * (p - lo as f64)
}

/// Aggregates episode summaries into an [`McReport`].
pub fn aggregate(summaries: &[engine_core::engine::Summary]) -> McReport {
    let n = summaries.len();
    let rets: Vec<f64> = summaries.iter().map(|s| s.return_bp).collect();
    let dds: Vec<f64> = summaries.iter().map(|s| s.max_drawdown_bp).collect();
    let sharpes: Vec<f64> = summaries.iter().map(|s| s.sharpe_est).collect();
    McReport {
        n_episodes: n,
        survival_rate: summaries.iter().filter(|s| s.survived).count() as f64 / n as f64,
        mean_return_bp: rets.iter().sum::<f64>() / n as f64,
        median_return_bp: percentile_f64(rets.clone(), 0.5),
        p05_return_bp: percentile_f64(rets.clone(), 0.05),
        p95_return_bp: percentile_f64(rets.clone(), 0.95),
        mean_max_dd_bp: dds.iter().sum::<f64>() / n as f64,
        p95_max_dd_bp: percentile_f64(dds, 0.95),
        mean_sharpe: sharpes.iter().sum::<f64>() / n as f64,
        bankruptcies: summaries.iter().filter(|s| s.terminated_reason == "bankruptcy").count(),
        dd_terminations: summaries.iter().filter(|s| s.terminated_reason == "max_drawdown").count(),
        mean_trades: summaries.iter().map(|s| s.n_trades as f64).sum::<f64>() / n as f64,
        total_fees_minor: summaries.iter().map(|s| s.fees_minor).sum(),
    }
}

/// Renders an [`McReport`] as a markdown report.
pub fn report_markdown(rep: &McReport) -> String {
    format!(
        "# Monte Carlo Report\n\n\
        - episodes: {}\n\
        - survival rate: {:.4}\n\
        - mean return: {:.2} bp\n\
        - median return: {:.2} bp (p05 {:.2} / p95 {:.2})\n\
        - mean max drawdown: {:.2} bp (p95 {:.2})\n\
        - mean sharpe: {:.3}\n\
        - bankruptcies: {} | dd terminations: {}\n\
        - mean trades/episode: {:.1}\n\
        - total fees: {} minor\n",
        rep.n_episodes, rep.survival_rate, rep.mean_return_bp, rep.median_return_bp,
        rep.p05_return_bp, rep.p95_return_bp, rep.mean_max_dd_bp, rep.p95_max_dd_bp,
        rep.mean_sharpe, rep.bankruptcies, rep.dd_terminations, rep.mean_trades,
        rep.total_fees_minor)
}
