//! Performance regression gate (D1): Monte Carlo throughput floors.
//!
//! CI runs `cargo test --release`, so these gates measure the optimized
//! engine on both OS matrices. mc throughput scales with rayon parallelism,
//! so each floor scales with `available_parallelism()` on the current
//! machine: floor = per-core reference x cores x MARGIN. The 0.25 margin
//! absorbs hosted-runner per-core speed variance (observed ~0.4-0.7x of a
//! dev machine) plus scheduling noise, while a gross slowdown (several-fold)
//! still fails. Best-of-3 batches further dampens noise.
//!
//! Reference (dev machine, 12 cores, release, best-of-3 x300):
//!   single-asset ~150.6k eps/s total (~12.55k per core)
//!   multi-asset  ~11.7k eps/s total  (~0.98k per core)

use std::path::PathBuf;
use std::time::Instant;

use engine_io::config::load_sim_config;
use engine_io::load::{load_bars, load_instruments};

/// Single-asset per-core reference (eps/s per rayon worker), case1 (data/tiny).
const PER_CORE_SINGLE: f64 = 12_500.0;
/// Multi-asset per-core reference (eps/s per rayon worker), case13 (data/multi2).
const PER_CORE_MULTI: f64 = 980.0;
/// Floor margin: per-core reference x cores x MARGIN (see module docs).
/// 0.15 absorbs hosted-runner between-run variance (the gate passed and
/// failed on identical code across two ubuntu runs at 0.25).
const MARGIN: f64 = 0.15;
const BATCHES: usize = 5;
/// Longer batches amortize timer noise (single episodes are very fast).
const EPISODES_SINGLE: usize = 2_000;
const EPISODES_MULTI: usize = 500;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/engine/crates/engine-mc
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn resolve(root: &PathBuf, p: &str) -> PathBuf {
    let path = std::path::Path::new(p);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

fn cores() -> f64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as f64)
        .unwrap_or(2.0)
}

fn floor_for(per_core: f64) -> f64 {
    per_core * cores() * MARGIN
}

#[test]
fn d1_single_asset_mc_throughput_floor() {
    let root = repo_root();
    let case = root.join("specs").join("parity").join("case1_l0_sine");
    let sim = load_sim_config(&case.join("sim.toml")).expect("sim config");
    let data_dir = resolve(&root, &sim.data_dir);
    let bars = load_bars(&data_dir, sim.instrument_id).expect("bars");
    let inst = load_instruments(&data_dir)
        .expect("instruments")
        .into_iter()
        .find(|i| i.instrument_id == sim.instrument_id)
        .expect("instrument");
    let rand = None;
    let floor = floor_for(PER_CORE_SINGLE);
    let mut best = 0.0f64;
    for _ in 0..BATCHES {
        let t0 = Instant::now();
        let summaries = engine_mc::run_monte_carlo(
            &bars, &inst, &sim, &rand, 42, EPISODES_SINGLE, &root,
        );
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!(summaries.len(), EPISODES_SINGLE, "mc episode count");
        best = best.max(EPISODES_SINGLE as f64 / dt);
    }
    println!(
        "D1 single-asset mc: best {:.0} eps/s (cores={}, floor {:.0})",
        best,
        cores(),
        floor
    );
    assert!(
        best >= floor,
        "single-asset mc throughput {:.0} eps/s below floor {:.0} - performance regression?",
        best,
        floor
    );
}

#[test]
fn d1_multi_asset_mc_throughput_floor() {
    let root = repo_root();
    let case = root.join("specs").join("parity").join("case13_multi2_shared_account");
    let sim = load_sim_config(&case.join("sim.toml")).expect("sim config");
    let data_dir = resolve(&root, &sim.data_dir);
    let instruments = load_instruments(&data_dir).expect("instruments");
    let mut bars_list: Vec<engine_core::types::Bars> = Vec::new();
    let mut insts: Vec<engine_core::types::Instrument> = Vec::new();
    for id in &sim.instruments {
        bars_list.push(load_bars(&data_dir, *id).expect("bars"));
        insts.push(
            instruments
                .iter()
                .find(|i| i.instrument_id == *id)
                .expect("instrument")
                .clone(),
        );
    }
    let rand = None;
    let floor = floor_for(PER_CORE_MULTI);
    let mut best = 0.0f64;
    for _ in 0..BATCHES {
        let t0 = Instant::now();
        let outs = engine_mc::run_monte_carlo_multi(
            &bars_list, &insts, &sim, &rand, 42, EPISODES_MULTI, &root);
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!(outs.len(), EPISODES_MULTI, "mc episode count");
        best = best.max(EPISODES_MULTI as f64 / dt);
    }
    println!(
        "D1 multi-asset mc: best {:.0} eps/s (cores={}, floor {:.0})",
        best,
        cores(),
        floor
    );
    assert!(
        best >= floor,
        "multi-asset mc throughput {:.0} eps/s below floor {:.0} - performance regression?",
        best,
        floor
    );
}
