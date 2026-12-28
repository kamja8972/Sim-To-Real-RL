//! E16 MC batch (v2): run_monte_carlo_multi with the multi HRL policy.

use std::path::PathBuf;

use engine_io::config::load_sim_config;
use engine_io::load::{load_bars, load_instruments};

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

/// Multi sim config using the committed E16 router (models/hrl_router).
fn multi_sim_toml() -> String {
    String::from(
        r#"schema_version = 1

[data]
dir = "data/multi2"

[episode]
initial_cash_minor = 10_000_000
instruments = [1, 2]

[risk]
v_max_minor = 3_000_000
max_leverage = 2.0
max_position_lots = 0
daily_loss_limit_minor = 200_000
max_drawdown_bp = 3_000

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0

[policy]
type = "hrl-multi"
path = "models/hrl_router"

[metrics]
bars_per_year = 98_280
"#,
    )
}

fn load_multi() -> (
    engine_core::types::SimConfig,
    Vec<engine_core::types::Bars>,
    Vec<engine_core::types::Instrument>,
) {
    let root = repo_root();
    let dir = std::env::temp_dir().join("hrl_multi_mc_cfg");
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("sim_hrl_multi.toml");
    std::fs::write(&cfg_path, multi_sim_toml()).unwrap();
    let sim = load_sim_config(&cfg_path).expect("sim config");
    let data_dir = resolve(&root, &sim.data_dir);
    let instruments = load_instruments(&data_dir).expect("instruments");
    let mut bars_list = Vec::new();
    let mut insts = Vec::new();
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
    (sim, bars_list, insts)
}

#[test]
fn e16_hrl_multi_mc_runs_and_is_deterministic() {
    let root = repo_root();
    let (sim, bars_list, insts) = load_multi();
    let outs = engine_mc::run_monte_carlo_multi(
        &bars_list, &insts, &sim, &None, 42, 6, &root,
    );
    assert_eq!(outs.len(), 6);
    let mut asset_ids: std::collections::BTreeSet<i32> = Default::default();
    for o in &outs {
        assert!(o.summary.n_bars > 0, "episode ran");
        for a in &o.assets {
            asset_ids.insert(a.instrument_id);
        }
    }
    assert_eq!(asset_ids, std::collections::BTreeSet::from([1, 2]),
               "both instruments traded across the batch");
    // determinism: identical seed -> identical per-episode ledgers
    let again = engine_mc::run_monte_carlo_multi(
        &bars_list, &insts, &sim, &None, 42, 6, &root,
    );
    for (a, b) in outs.iter().zip(again.iter()) {
        assert_eq!(a.summary.pnl_minor, b.summary.pnl_minor);
        assert_eq!(a.summary.n_trades, b.summary.n_trades);
        assert_eq!(a.summary.terminated_reason, b.summary.terminated_reason);
    }
}
