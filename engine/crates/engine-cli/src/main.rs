//! qt-engine CLI: simulate | parity | eval-policy | portfolio | report | mc.
//! Documentation is enforced crate-wide (`deny(missing_docs)`), matching the
//! engine-core/engine-io/engine-ort/engine-mc library crates.
#![deny(missing_docs)]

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
    /// D3: run multiple single-asset sleeves and aggregate a portfolio report.
    Portfolio {
        #[arg(long)] plan: PathBuf,
        #[arg(long)] out_dir: PathBuf,
    },
    /// Aggregate an episodes.parquet into a markdown report (D9).
    Report {
        #[arg(long)] episodes: PathBuf,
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


/// D3 portfolio plan: [[sleeve]] entries with config/policy/seed/episodes/weight.
#[derive(serde::Deserialize)]
struct PortfolioPlan {
    sleeve: Vec<Sleeve>,
}

#[derive(serde::Deserialize)]
struct Sleeve {
    config: String,
    #[serde(default)]
    policy: Option<String>,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_episodes")]
    episodes: usize,
    #[serde(default = "default_weight")]
    weight: f64,
}

fn default_seed() -> u64 { 42 }
fn default_episodes() -> usize { 1000 }
fn default_weight() -> f64 { 1.0 }

fn run_portfolio(plan_path: &std::path::Path, out_dir: &std::path::Path) -> Result<(), String> {
    let raw = std::fs::read_to_string(plan_path).map_err(|e| e.to_string())?;
    let plan: PortfolioPlan = toml::from_str(&raw).map_err(|e| format!("plan toml: {}", e))?;
    if plan.sleeve.is_empty() {
        return Err("plan has no sleeves".into());
    }
    let repo_root = plan_path
        .ancestors()
        .find(|a| a.join("specs").is_dir())
        .ok_or("cannot resolve repo root (specs/)")?
        .to_path_buf();
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let mut sleeve_means: Vec<f64> = Vec::new();
    let mut report = String::from("# Portfolio Report\n\n| sleeve | config | mode | weight | episodes | mean return (bp) | sharpe | survival |\n|---|---|---|---|---|---|---|---|\n");
    for (i, sleeve) in plan.sleeve.iter().enumerate() {
        let cfg_path = if std::path::Path::new(&sleeve.config).is_absolute() {
            std::path::PathBuf::from(&sleeve.config)
        } else { repo_root.join(&sleeve.config) };
        let sim = engine_io::config::load_sim_config(&cfg_path)?;
        let rand = engine_io::config::load_randomization(&cfg_path.with_file_name("randomization.toml"))?;
        let data_dir = if std::path::Path::new(&sim.data_dir).is_absolute() {
            std::path::Path::new(&sim.data_dir).to_path_buf()
        } else { repo_root.join(&sim.data_dir) };
        let sleeve_dir = out_dir.join(format!("sleeve_{}", i));
        std::fs::create_dir_all(&sleeve_dir).map_err(|e| e.to_string())?;
        // E14 multi-asset sleeve: a config with `instruments` runs the shared-account
        // engine (run_monte_carlo_multi) with a per-asset breakdown.
        let (mode, summaries, rep) = if !sim.instruments.is_empty() {
            if sleeve.policy.is_some() {
                return Err("policy override is not supported for multi-asset sleeves (E14 uses the config policy)".into());
            }
            let instruments = engine_io::load::load_instruments(&data_dir)?;
            let mut bars_list: Vec<engine_core::types::Bars> = Vec::new();
            let mut insts: Vec<engine_core::types::Instrument> = Vec::new();
            for id in &sim.instruments {
                bars_list.push(engine_io::load::load_bars(&data_dir, *id)?);
                insts.push(instruments.iter().find(|i2| i2.instrument_id == *id)
                    .ok_or("instrument not found")?.clone());
            }
            let outs = engine_mc::run_monte_carlo_multi(&bars_list, &insts, &sim, &rand,
                                                        sleeve.seed, sleeve.episodes, &repo_root);
            let summaries: Vec<engine_core::engine::Summary> =
                outs.iter().map(|o| o.summary.clone()).collect();
            let rep = engine_mc::aggregate(&summaries);
            let assets = engine_mc::aggregate_assets(&outs, &sim.instruments);
            let assets_json = serde_json::to_string_pretty(&assets).map_err(|e| e.to_string())?;
            std::fs::write(sleeve_dir.join("assets.json"), assets_json)
                .map_err(|e| e.to_string())?;
            std::fs::write(sleeve_dir.join("report.md"),
                engine_mc::report_markdown_multi(&rep, &assets)).map_err(|e| e.to_string())?;
            ("multi", summaries, rep)
        } else {
            let bars = engine_io::load::load_bars(&data_dir, sim.instrument_id)?;
            let instruments = engine_io::load::load_instruments(&data_dir)?;
            let inst = instruments.into_iter().find(|i| i.instrument_id == sim.instrument_id)
                .ok_or("instrument not found")?;
            // policy override: plan-specified bundle replaces config policy type
            let mut sim = sim;
            if let Some(pol) = &sleeve.policy {
                sim.policy.kind = "onnx".to_string();
                sim.policy.path = pol.clone();
            }
            let summaries = engine_mc::run_monte_carlo(&bars, &inst, &sim, &rand,
                                                       sleeve.seed, sleeve.episodes, &repo_root);
            let rep = engine_mc::aggregate(&summaries);
            std::fs::write(sleeve_dir.join("report.md"), engine_mc::report_markdown(&rep))
                .map_err(|e| e.to_string())?;
            ("single", summaries, rep)
        };
        sleeve_means.push(rep.mean_return_bp);
        report.push_str(&format!("| {} | {} | {} | {:.3} | {} | {:.2} | {:.3} | {:.4} |\n",
            i, sleeve.config, mode, sleeve.weight, rep.n_episodes,
            rep.mean_return_bp, rep.mean_sharpe, rep.survival_rate));
        engine_mc::write_summaries_parquet(&sleeve_dir.join("episodes.parquet"), &summaries)
            .map_err(|e| e.to_string())?;
    }
    // weighted combination + cross-sleeve correlation is reported at the mean level (v2 scope)
    let total_w: f64 = plan.sleeve.iter().map(|s| s.weight).sum();
    let weighted_mean = sleeve_means.iter().zip(plan.sleeve.iter())
        .map(|(m, s)| m * s.weight).sum::<f64>() / total_w.max(1e-12);
    report.push_str(&format!("\n- weighted mean return: {:.2} bp (total weight {:.3})\n", weighted_mean, total_w));
    std::fs::write(out_dir.join("portfolio.md"), &report).map_err(|e| e.to_string())?;
    println!("{}", report);
    Ok(())
}

fn run_portfolio_entry(plan_path: &std::path::Path, out_dir: &std::path::Path) {
    run_portfolio(plan_path, out_dir)
        .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
}

fn resolve_data_dir(sim: &engine_core::types::SimConfig, config_path: &PathBuf) -> PathBuf {
    let p = std::path::Path::new(&sim.data_dir);
    if p.is_absolute() { return p.to_path_buf(); }
    // 4c-3/A2: repo root = nearest ancestor containing specs/ (mirrors Python
    // find_repo_root) - supports both specs/parity/<case>/ and configs/ layouts.
    match config_path.ancestors().find(|a| a.join("specs").is_dir()) {
        Some(root) => root.join(&sim.data_dir),
        None => config_path.ancestors().nth(2).unwrap().join(&sim.data_dir),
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

/// E14: loads bars + instruments for every id in `sim.instruments`.
fn load_multi_bars(config: &PathBuf, sim: &engine_core::types::SimConfig)
    -> (Vec<engine_core::types::Bars>, Vec<engine_core::types::Instrument>)
{
    let data_dir = resolve_data_dir(sim, config);
    let instruments = engine_io::load::load_instruments(&data_dir)
        .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
    let mut bars_list = Vec::new();
    let mut insts = Vec::new();
    for id in &sim.instruments {
        bars_list.push(engine_io::load::load_bars(&data_dir, *id)
            .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); }));
        insts.push(instruments.iter().find(|i| i.instrument_id == *id).cloned()
            .unwrap_or_else(|| { eprintln!("error: instrument {} not found", id); std::process::exit(1); }));
    }
    (bars_list, insts)
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Simulate { config, randomization, seed, episode, out } => {
            let (bars, inst, sim, rand) = load_case_inputs(&config, &randomization)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            if !sim.instruments.is_empty() {
                // E14 multi-asset simulate
                std::fs::create_dir_all(&out).unwrap();
                let (bars_list, insts) = load_multi_bars(&config, &sim);
                let model_repo = config
                    .ancestors()
                    .find(|a| a.join("specs").is_dir())
                    .expect("repo root (specs/)")
                    .to_path_buf();
                let mut policy =
                    engine_mc::make_multi_policy(&sim, &bars_list, &insts, &model_repo);
                let res = engine_core::engine_multi::run_episode_multi(
                    &bars_list, &insts, &sim, &rand, policy.as_mut(), seed, episode);
                engine_io::output::write_trades_csv_multi(&out.join("trades.csv"), &res.trades)
                    .unwrap();
                engine_io::output::write_orders_csv_multi(&out.join("orders.csv"), &res.orders)
                    .unwrap();
                std::fs::write(out.join("summary.json"),
                    serde_json::to_string_pretty(&res.summary).unwrap()).unwrap();
                engine_io::output::write_equity_csv_rows(&out.join("equity.csv"), &res.equity)
                    .unwrap();
                println!("multi episode {} done: pnl={} term={} assets={}",
                    episode, res.summary.pnl_minor, res.summary.terminated_reason,
                    sim.instruments.len());
                return;
            }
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
            let sess = engine_ort::OnnxSession::load(&model_dir)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            let txt = std::fs::read_to_string(&obs).unwrap();
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let rows = v["rows"].as_u64().unwrap() as usize;
            let dim = v["dim"].as_u64().unwrap() as usize;
            let data: Vec<f32> = v["data"].as_array().unwrap()
                .iter().map(|x| x.as_f64().unwrap() as f32).collect();
            let actions: Vec<f32> = sess.infer_batch(&data, rows, dim)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); })
                .into_iter().map(|a| a.clamp(-1.0, 1.0)).collect();
            let out_json = serde_json::json!({ "rows": actions.len(), "data": actions });
            std::fs::write(&out, serde_json::to_string_pretty(&out_json).unwrap()).unwrap();
            println!("wrote {} actions to {:?}", actions.len(), out);
        }
        Cmd::Portfolio { plan, out_dir } => {
            run_portfolio_entry(&plan, &out_dir);
        }
        Cmd::Report { episodes, out } => {
            let summaries = engine_mc::read_summaries_parquet(&episodes)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            let report = engine_mc::aggregate(&summaries);
            std::fs::write(&out, engine_mc::report_markdown(&report)).unwrap();
            println!("wrote {} from {} episodes", out.display(), summaries.len());
        }
        Cmd::Mc { config, randomization, seed, episodes, out_dir } => {
            let (bars, inst, sim, rand) = load_case_inputs(&config, &randomization)
                .unwrap_or_else(|e| { eprintln!("error: {}", e); std::process::exit(1); });
            if !sim.instruments.is_empty() {
                // E14 multi-asset MC with per-asset breakdown
                let (bars_list, insts) = load_multi_bars(&config, &sim);
                let model_repo = config
                    .ancestors()
                    .find(|a| a.join("specs").is_dir())
                    .expect("repo root (specs/)")
                    .to_path_buf();
                let t0 = std::time::Instant::now();
                let outs = engine_mc::run_monte_carlo_multi(
                    &bars_list, &insts, &sim, &rand, seed, episodes, &model_repo);
                let elapsed = t0.elapsed();
                let sums: Vec<engine_core::engine::Summary> =
                    outs.iter().map(|o| o.summary.clone()).collect();
                let base = engine_mc::aggregate(&sums);
                let assets = engine_mc::aggregate_assets(&outs, &sim.instruments);
                std::fs::create_dir_all(&out_dir).unwrap();
                std::fs::write(out_dir.join("report.md"),
                    engine_mc::report_markdown_multi(&base, &assets)).unwrap();
                std::fs::write(out_dir.join("episodes.json"),
                    serde_json::to_string_pretty(&outs).unwrap()).unwrap();
                engine_mc::write_summaries_parquet(&out_dir.join("episodes.parquet"), &sums)
                    .unwrap_or_else(|e| eprintln!("parquet write: {}", e));
                std::fs::write(out_dir.join("assets.json"),
                    serde_json::to_string_pretty(&assets).unwrap()).unwrap();
                println!("{}", engine_mc::report_markdown_multi(&base, &assets));
                println!("elapsed: {:.2}s ({} episodes, {:.0} eps/s)",
                    elapsed.as_secs_f64(), episodes,
                    episodes as f64 / elapsed.as_secs_f64());
                return;
            }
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
            engine_mc::write_summaries_parquet(&out_dir.join("episodes.parquet"), &summaries)
                .unwrap_or_else(|e| eprintln!("parquet write: {}", e));
            println!("{}", engine_mc::report_markdown(&report));
            println!("elapsed: {:.2}s ({} episodes, {:.0} eps/s)",
                     elapsed.as_secs_f64(), episodes, episodes as f64 / elapsed.as_secs_f64());
        }
    }
}
