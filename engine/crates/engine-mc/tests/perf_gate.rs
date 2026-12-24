//! Performance regression gate (D1): Monte Carlo throughput floors.
//!
//! CI runs `cargo test --release`, so these gates measure the optimized
//! engine on both OS matrices. Floors sit well below the reference
//! throughput measured on a dev machine so that hosted-runner noise never
//! flakes, while gross regressions (several-fold slowdowns) still fail.
//! Best-of-3 batches further dampens scheduling noise.

use std::path::PathBuf;
use std::time::Instant;

use engine_io::config::load_sim_config;
use engine_io::load::{load_bars, load_instruments};

/// Single-asset mc floor (eps/s), case1 (data/tiny).
///
/// Reference: ~150k eps/s (release, dev machine, best-of-3 x300). The floor
/// sits ~8x below that so hosted runners (typically 2-3x slower) never
/// flake, while a gross slowdown (several-fold) still fails.
const FLOOR_SINGLE: f64 = 20_000.0;
/// Multi-asset mc floor (eps/s), case13 (data/multi2).
///
/// Reference: ~12k eps/s (release, dev machine, best-of-3 x300). The floor
/// sits ~6x below that for the same runner-noise margin.
const FLOOR_MULTI: f64 = 2_000.0;
const BATCHES: usize = 3;
const EPISODES: usize = 300;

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
    let mut best = 0.0f64;
    for _ in 0..BATCHES {
        let t0 = Instant::now();
        let summaries = engine_mc::run_monte_carlo(
            &bars, &inst, &sim, &rand, 42, EPISODES, &root,
        );
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!(summaries.len(), EPISODES, "mc episode count");
        best = best.max(EPISODES as f64 / dt);
    }
    println!(
        "D1 single-asset mc: best {:.0} eps/s (3x{} eps, floor {:.0})",
        best, EPISODES, FLOOR_SINGLE
    );
    assert!(
        best >= FLOOR_SINGLE,
        "single-asset mc throughput {:.0} eps/s below floor {:.0} - performance regression?",
        best,
        FLOOR_SINGLE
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
    let mut best = 0.0f64;
    for _ in 0..BATCHES {
        let t0 = Instant::now();
        let outs =
            engine_mc::run_monte_carlo_multi(&bars_list, &insts, &sim, &rand, 42, EPISODES);
        let dt = t0.elapsed().as_secs_f64();
        assert_eq!(outs.len(), EPISODES, "mc episode count");
        best = best.max(EPISODES as f64 / dt);
    }
    println!(
        "D1 multi-asset mc: best {:.0} eps/s (3x{} eps, floor {:.0})",
        best, EPISODES, FLOOR_MULTI
    );
    assert!(
        best >= FLOOR_MULTI,
        "multi-asset mc throughput {:.0} eps/s below floor {:.0} - performance regression?",
        best,
        FLOOR_MULTI
    );
}
