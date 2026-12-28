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

/// Writes episode summaries as Parquet (D8: column names == Summary field names).
pub fn write_summaries_parquet(
    path: &std::path::Path,
    summaries: &[engine_core::engine::Summary],
) -> Result<(), String> {
    use arrow::array::{
        BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array,
    };
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    let schema = Schema::new(vec![
        Field::new("pnl_minor", DataType::Int64, false),
        Field::new("return_bp", DataType::Float64, false),
        Field::new("max_drawdown_bp", DataType::Float64, false),
        Field::new("n_trades", DataType::Int64, false),
        Field::new("turnover_lots", DataType::Int64, false),
        Field::new("fees_minor", DataType::Int64, false),
        Field::new("survived", DataType::Boolean, false),
        Field::new("terminated_reason", DataType::Utf8, false),
        Field::new("sharpe_est", DataType::Float64, false),
        Field::new("latency_p50_ns", DataType::Float64, false),
        Field::new("latency_p95_ns", DataType::Float64, false),
        Field::new("seed", DataType::UInt64, false),
        Field::new("episode_id", DataType::Int64, false),
        Field::new("n_bars", DataType::Int64, false),
        Field::new("n_orders", DataType::Int64, false),
        Field::new("n_rejected", DataType::Int64, false),
        Field::new("n_risk_clamped", DataType::Int64, false),
    ]);
    let arrays: Vec<Arc<dyn arrow::array::Array>> = vec![
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.pnl_minor))),
        Arc::new(Float64Array::from_iter_values(summaries.iter().map(|s| s.return_bp))),
        Arc::new(Float64Array::from_iter_values(summaries.iter().map(|s| s.max_drawdown_bp))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.n_trades as i64))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.turnover_lots))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.fees_minor))),
        Arc::new(BooleanArray::from_iter(summaries.iter().map(|s| Some(s.survived)))),
        Arc::new(StringArray::from_iter_values(
            summaries.iter().map(|s| s.terminated_reason.as_str()),
        )),
        Arc::new(Float64Array::from_iter_values(summaries.iter().map(|s| s.sharpe_est))),
        Arc::new(Float64Array::from_iter_values(summaries.iter().map(|s| s.latency_p50_ns))),
        Arc::new(Float64Array::from_iter_values(summaries.iter().map(|s| s.latency_p95_ns))),
        Arc::new(UInt64Array::from_iter_values(summaries.iter().map(|s| s.seed))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.episode_id))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.n_bars as i64))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.n_orders as i64))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.n_rejected as i64))),
        Arc::new(Int64Array::from_iter_values(summaries.iter().map(|s| s.n_risk_clamped as i64))),
    ];
    let batch = arrow::record_batch::RecordBatch::try_new(Arc::new(schema), arrays)
        .map_err(|e| e.to_string())?;
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    use parquet::arrow::ArrowWriter;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None)
        .map_err(|e| e.to_string())?;
    writer.write(&batch).map_err(|e| e.to_string())?;
    writer.close().map_err(|e| e.to_string())?;
    Ok(())
}

/// Reads episode summaries back from Parquet (for the report subcommand).
pub fn read_summaries_parquet(path: &std::path::Path) -> Result<Vec<engine_core::engine::Summary>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| e.to_string())?
        .build()
        .map_err(|e| e.to_string())?;
    use std::sync::Arc;
    use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array};
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|e| e.to_string())?;
        let g_i64 = |name: &str| -> i64 {
            batch.column_by_name(name).unwrap()
                .as_any().downcast_ref::<Int64Array>().unwrap().value(0)
        };
        let n = batch.num_rows();
        let col = |name: &str| -> &Arc<dyn Array> {
            batch.column_by_name(name).unwrap()
        };
        let pnl = col("pnl_minor").as_any().downcast_ref::<Int64Array>().unwrap();
        let ret = col("return_bp").as_any().downcast_ref::<Float64Array>().unwrap();
        let dd = col("max_drawdown_bp").as_any().downcast_ref::<Float64Array>().unwrap();
        let ntr = col("n_trades").as_any().downcast_ref::<Int64Array>().unwrap();
        let to = col("turnover_lots").as_any().downcast_ref::<Int64Array>().unwrap();
        let fees = col("fees_minor").as_any().downcast_ref::<Int64Array>().unwrap();
        let surv = col("survived").as_any().downcast_ref::<BooleanArray>().unwrap();
        let term = col("terminated_reason").as_any().downcast_ref::<StringArray>().unwrap();
        let sh = col("sharpe_est").as_any().downcast_ref::<Float64Array>().unwrap();
        let l50 = col("latency_p50_ns").as_any().downcast_ref::<Float64Array>().unwrap();
        let l95 = col("latency_p95_ns").as_any().downcast_ref::<Float64Array>().unwrap();
        let seed = col("seed").as_any().downcast_ref::<UInt64Array>().unwrap();
        let eid = col("episode_id").as_any().downcast_ref::<Int64Array>().unwrap();
        let nb = col("n_bars").as_any().downcast_ref::<Int64Array>().unwrap();
        let no = col("n_orders").as_any().downcast_ref::<Int64Array>().unwrap();
        let nrej = col("n_rejected").as_any().downcast_ref::<Int64Array>().unwrap();
        let ncl = col("n_risk_clamped").as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..n {
            out.push(engine_core::engine::Summary {
                pnl_minor: pnl.value(i),
                return_bp: ret.value(i),
                max_drawdown_bp: dd.value(i),
                n_trades: ntr.value(i) as usize,
                turnover_lots: to.value(i),
                fees_minor: fees.value(i),
                survived: surv.value(i),
                terminated_reason: term.value(i).to_string(),
                sharpe_est: sh.value(i),
                latency_p50_ns: l50.value(i),
                latency_p95_ns: l95.value(i),
                seed: seed.value(i),
                episode_id: eid.value(i),
                n_bars: nb.value(i) as usize,
                n_orders: no.value(i) as usize,
                n_rejected: nrej.value(i) as usize,
                n_risk_clamped: ncl.value(i) as usize,
            });
        }
        let _ = g_i64("pnl_minor");
    }
    Ok(out)
}

// ---- E14: multi-asset Monte Carlo with per-asset breakdown ----

/// Per-asset breakdown for one multi-asset episode (E14).
#[derive(Debug, Clone, serde::Serialize)]
pub struct MultiAssetStats {
    /// Instrument id.
    pub instrument_id: i32,
    /// Fill count for this asset.
    pub trades: usize,
    /// Sum of |qty_filled| (lots).
    pub turnover_lots: i64,
    /// Sum of fees (minor units).
    pub fees_minor: i64,
    /// Sell notional minus buy notional (realized cash flow, minor units).
    pub net_flow: i64,
}

/// Per-episode multi MC output: account summary + per-asset breakdown.
#[derive(Debug, serde::Serialize)]
pub struct MultiEpisodeOut {
    /// Account-level summary (E7 schema, sums across assets).
    #[serde(flatten)]
    pub summary: engine_core::engine::Summary,
    /// Per-asset breakdown.
    pub assets: Vec<MultiAssetStats>,
}

/// Builds the multi policy for one episode (E14 v1.3: none | dummy_sine_multi).
///
/// # Panics
/// Panics on unsupported policy kinds.
pub fn make_multi_policy(sim: &SimConfig, bars_list: &[Bars],
                         insts: &[Instrument], model_repo: &std::path::Path)
    -> Box<dyn engine_core::engine_multi::MultiPolicy> {
    use engine_core::engine_multi::{DummySineMulti, NoPolicyMulti};
    match sim.policy.kind.as_str() {
        "none" => Box::new(NoPolicyMulti),
        "dummy_sine_multi" => {
            let (period, amplitude) = match &sim.policy.params {
                Some(toml::Value::Table(t)) => (
                    t.get("period").and_then(|v| v.as_integer()).unwrap_or(200),
                    t.get("amplitude").and_then(|v| v.as_float()).unwrap_or(0.6)),
                _ => (200, 0.6),
            };
            Box::new(DummySineMulti { period, amplitude, n: bars_list.len(), t: 0 })
        }
        "hrl-multi" => {
            // E16: one shared router routes every asset (batched (N,7) inference).
            let p = std::path::Path::new(&sim.policy.path);
            let path = if p.is_absolute() { p.to_path_buf() } else { model_repo.join(p) };
            let tick_muls: Vec<i64> = insts.iter()
                .map(|i| i.tick_size * i.lot_size * i.contract_size).collect();
            Box::new(engine_ort::hrl_multi::MultiHrlPolicy::load(
                &path, bars_list.to_vec(), tick_muls, sim.initial_cash_minor)
                .expect("failed to load hrl-multi router"))
        }
        other => panic!("policy type {} not supported in multi MC (E14 v1.3)", other),
    }
}

/// Runs the multi-asset Monte Carlo (E14): rayon parallel shared-account
/// episodes, collecting per-asset breakdowns.
pub fn run_monte_carlo_multi(
    bars_list: &[Bars],
    insts: &[Instrument],
    sim: &SimConfig,
    rand: &Option<engine_core::types::Randomization>,
    base_seed: u64,
    n_episodes: usize,
    model_repo: &std::path::Path,
) -> Vec<MultiEpisodeOut> {
    use rayon::prelude::*;
    (0..n_episodes as u64)
        .into_par_iter()
        .map(|ep| {
            let mut policy = make_multi_policy(sim, bars_list, insts, model_repo);
            let res = engine_core::engine_multi::run_episode_multi(
                bars_list, insts, sim, rand, policy.as_mut(), base_seed, ep as i64);
            let mut by_asset: std::collections::BTreeMap<i32, MultiAssetStats> =
                std::collections::BTreeMap::new();
            for mt in &res.trades {
                let s = by_asset.entry(mt.instrument_id).or_insert(MultiAssetStats {
                    instrument_id: mt.instrument_id, trades: 0, turnover_lots: 0,
                    fees_minor: 0, net_flow: 0,
                });
                s.trades += 1;
                s.turnover_lots += mt.trade.qty_filled;
                s.fees_minor += mt.trade.fee;
                let sgn: i64 = if mt.trade.side == "sell" { 1 } else { -1 };
                s.net_flow += sgn * mt.trade.px_filled * mt.trade.qty_filled;
            }
            MultiEpisodeOut { summary: res.summary, assets: by_asset.into_values().collect() }
        })
        .collect()
}

/// Per-asset totals aggregated across episodes (ordered by `inst_ids`).
#[derive(Debug, serde::Serialize)]
pub struct MultiAssetAgg {
    /// Instrument id.
    pub instrument_id: i32,
    /// Total fills across episodes.
    pub trades_total: usize,
    /// Mean fills per episode.
    pub mean_trades: f64,
    /// Total turnover (lots).
    pub turnover_total: i64,
    /// Total fees (minor units).
    pub fees_total: i64,
    /// Total net cash flow (sell minus buy notional, minor units).
    pub net_flow_total: i64,
}

/// Aggregates per-asset breakdowns across episodes (ordered by `inst_ids`).
pub fn aggregate_assets(eps: &[MultiEpisodeOut], inst_ids: &[i32]) -> Vec<MultiAssetAgg> {
    let n = eps.len().max(1) as f64;
    let mut out: Vec<MultiAssetAgg> = Vec::new();
    for id in inst_ids {
        let mut trades = 0usize;
        let mut turnover = 0i64;
        let mut fees = 0i64;
        let mut net = 0i64;
        for o in eps {
            for a in &o.assets {
                if a.instrument_id == *id {
                    trades += a.trades;
                    turnover += a.turnover_lots;
                    fees += a.fees_minor;
                    net += a.net_flow;
                }
            }
        }
        out.push(MultiAssetAgg {
            instrument_id: *id,
            trades_total: trades,
            mean_trades: trades as f64 / n,
            turnover_total: turnover,
            fees_total: fees,
            net_flow_total: net,
        });
    }
    out
}

/// Renders the multi MC report: base account stats + per-asset breakdown table.
pub fn report_markdown_multi(rep: &McReport, assets: &[MultiAssetAgg]) -> String {
    let mut s = report_markdown(rep);
    s.push_str("\n## Per-asset breakdown (E14)\n\n");
    s.push_str("| instrument | trades (total) | trades/episode | turnover (lots) | fees (minor) | net flow (minor) |\n|---|---|---|---|---|---|\n");
    for a in assets {
        s.push_str(&format!("| {} | {} | {:.1} | {} | {} | {} |\n",
            a.instrument_id, a.trades_total, a.mean_trades, a.turnover_total,
            a.fees_total, a.net_flow_total));
    }
    s
}
