//! qt-engine CLI: simulate | parity | report

use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "qt-engine", version, about = "Rust quant simulation & verification engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a single episode (or seed range) and write outputs.
    Simulate {
        #[arg(long)] config: PathBuf,
        #[arg(long)] randomization: Option<PathBuf>,
        #[arg(long, default_value = "42")] seed: u64,
        #[arg(long, default_value = "0")] episode: i64,
        #[arg(long)] out: PathBuf,
    },
    /// Run golden parity cases (T2).
    Parity {
        /// Specific case dirs; default: repo specs/parity/*
        #[arg(long)] cases: Vec<PathBuf>,
    },
    /// Run an exported ONNX policy over an observation matrix (T3 parity).
    EvalPolicy {
        #[arg(long)] model_dir: PathBuf,
        /// obs JSON: {"rows": T, "dim": D, "data": [...]}
        #[arg(long)] obs: PathBuf,
        #[arg(long)] out: PathBuf,
    },
    /// Run a Monte Carlo batch and write report.
    Mc {
        #[arg(long)] config: PathBuf,
        #[arg(long)] randomization: Option<PathBuf>,
        #[arg(long, default_value = "42")] seed: u64,
        #[arg(long, default_value = "1000")] episodes: usize,
        #[arg(long)] out_dir: PathBuf,
    },
}

fn resolve_data_dir(sim: &engine_core::types::SimConfig, config_path: &PathBuf) -> PathBuf {
    let p = std::path::Path::new(&sim.data_dir);
    if p.is_absolute() { p.to_path_buf() } else {
        // repo root = 2 levels above config dir (configs/../..)
        config_path.ancestors().nth(2).unwrap().join(&sim.data_dir)
    }
}

fn load_case_inputs(config: &PathBuf, randomization: &Option<PathBuf>)
    -> Result<(engine_core::types::Bars, engine_core::types::Instrument,
               engine_core::types::SimConfig, Option<engine_core::types::Randomization>), String>
{
    let sim = engine_io::config::load_sim_config(config)?;
    let rand = match randomization {
        Some(p) => engine_io::config::load_randomization(p)?,
        None => engine_io::config::load_randomization(&config.with_file_name("randomization.toml"))?,
    };
    let data_dir = resolve_data_dir(&sim, config);
    let bars = engine_io::load::load_bars(&data_dir, sim.instrument_id)?;
    let instruments = engine_io::load::load_instruments(&data_dir)?;
    let inst = instruments.into_iter().find(|i| i.instrument_id == sim.instrument_id)
        .ok_or("instrument not found")?;
    Ok((bars, inst, sim, rand))
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Simulate { config, randomization, seed, episode, out } => {
            let (bars, inst, sim, rand) = load_case_inputs(&config, &randomization)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            let tick_mul = inst.tick_size * inst.lot_size * inst.contract_size;
            let bars_arc = std::sync::Arc::new(engine_core::types::Bars {
                ts: bars.ts.clone(), open: bars.open.clone(), high: bars.high.clone(),
                low: bars.low.clone(), close: bars.close.clone(), volume: bars.volume.clone(),
                best_bid: bars.best_bid.clone(), best_ask: bars.best_ask.clone(),
                bid_size: bars.bid_size.clone(), ask_size: bars.ask_size.clone(),
            });
            let model_repo = config.ancestors().nth(2).unwrap().to_path_buf();
            let mut policy = engine_mc::build_policy(&sim, bars.close[0], bars_arc.clone(),
                                                     tick_mul, &model_repo);
            let res = engine_core::engine::run_episode(&bars_arc, &inst, &sim, &rand,
                                                       policy.as_mut(), seed, episode, None);
            std::fs::create_dir_all(&out).unwrap();
            engine_io::output::write_trades_csv(&out.join("trades.csv"), &res).unwrap();
            engine_io::output::write_orders_csv(&out.join("orders.csv"), &res).unwrap();
            engine_io::output::write_summary_json(&out.join("summary.json"), &res).unwrap();
            engine_io::output::write_equity_csv(&out.join("equity.csv"), &res).unwrap();
            println!("episode {} done: pnl={} term={}", episode, res.summary.pnl_minor,
                     res.summary.terminated_reason);
        }
        Cmd::Parity { cases } => {
            let dirs: Vec<PathBuf> = if cases.is_empty() {
                // repo root from cwd
                let cwd = std::env::current_dir().unwrap();
                let root = cwd.ancestors().find(|a| a.join("specs").join("parity").is_dir())
                    .unwrap_or(cwd.as_path()).to_path_buf();
                let parity_dir = root.join("specs").join("parity");
                let mut v: Vec<PathBuf> = std::fs::read_dir(&parity_dir).unwrap()
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.is_dir() && p.join("sim.toml").exists())
                    .collect();
                v.sort();
                v
            } else { cases };
            let mut failed = 0;
            for c in &dirs {
                match engine_io::golden::run_parity_case(c) {
                    Ok(rep) => print!("{}", rep),
                    Err(msg) => { eprint!("{}", msg); failed += 1; }
                }
            }
            if failed > 0 {
                eprintln!("{} case(s) FAILED", failed);
                std::process::exit(1);
            }
            println!("all parity cases passed");
        }
        Cmd::EvalPolicy { model_dir, obs, out } => {
            let mut sess = engine_ort::OnnxSession::load(&model_dir)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            let txt = std::fs::read_to_string(&obs).unwrap();
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let rows = v["rows"].as_u64().unwrap() as usize;
            let dim = v["dim"].as_u64().unwrap() as usize;
            let data: Vec<f32> = v["data"].as_array().unwrap()
                .iter().map(|x| x.as_f64().unwrap() as f32).collect();
            let actions = sess.infer_batch(&data, rows, dim)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            let out_json = serde_json::json!({ "rows": actions.len(), "data": actions });
            std::fs::write(&out, serde_json::to_string_pretty(&out_json).unwrap()).unwrap();
            println!("wrote {} actions to {:?}", actions.len(), out);
        }
        Cmd::Mc { config, randomization, seed, episodes, out_dir } => {
            let (bars, inst, sim, rand) = load_case_inputs(&config, &randomization)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            let t0 = std::time::Instant::now();
            let model_repo = config.ancestors().nth(2).unwrap().to_path_buf();
            let summaries = engine_mc::run_monte_carlo(&bars, &inst, &sim, &rand, seed,
                                                       episodes, &model_repo);
            let elapsed = t0.elapsed();
            let report = engine_mc::aggregate(&summaries);
            std::fs::create_dir_all(&out_dir).unwrap();
            std::fs::write(out_dir.join("report.md"), engine_mc::report_markdown(&report)).unwrap();
            let json = serde_json::to_string_pretty(&summaries).unwrap();
            std::fs::write(out_dir.join("episodes.json"), json).unwrap();
            println!("{}", engine_mc::report_markdown(&report));
            println!("elapsed: {:.2}s ({} episodes, {:.0} eps/s)",
                     elapsed.as_secs_f64(), episodes, episodes as f64 / elapsed.as_secs_f64());
        }
    }
}
