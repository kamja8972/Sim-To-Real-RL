//! T2 golden parity + T4 reproducibility as automated cargo tests (프롬프트 §7 CI 게이트).

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/engine/crates/engine-io
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.ancestors().nth(3).expect("repo root").to_path_buf()
}

fn parity_cases() -> Vec<PathBuf> {
    let dir = repo_root().join("specs").join("parity");
    let mut cases: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("specs/parity exists")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("sim.toml").exists())
        .collect();
    cases.sort();
    assert!(cases.len() >= 7, "expected at least 7 golden cases, got {}", cases.len());
    cases
}

#[test]
fn t2_all_golden_cases_pass() {
    for case in parity_cases() {
        match engine_io::golden::run_parity_case(&case) {
            Ok(report) => println!("{}", report),
            Err(msg) => panic!("parity case {:?} failed:\n{}", case, msg),
        }
    }
}

#[test]
fn t4_engine_reproducible_same_seed() {
    // Run case1 twice through the raw engine and require identical trades/summary.
    let case = repo_root().join("specs").join("parity").join("case1_l0_sine");
    let sim_path = case.join("sim.toml");
    let rand_path = case.join("randomization.toml");
    let sim = engine_io::config::load_sim_config(&sim_path).expect("sim config");
    let rand = engine_io::config::load_randomization(&rand_path).expect("rand");
    let data_dir = repo_root().join(&sim.data_dir);
    let bars = engine_io::load::load_bars(&data_dir, sim.instrument_id).expect("bars");
    let instruments = engine_io::load::load_instruments(&data_dir).expect("instruments");
    let inst = instruments.into_iter().find(|i| i.instrument_id == sim.instrument_id).unwrap();
    let tick_mul = inst.tick_size * inst.lot_size * inst.contract_size;
    let bars_arc = std::sync::Arc::new(bars);

    let mk_policy = || engine_mc::build_policy(&sim, bars_arc.close[0], bars_arc.clone(),
                                                   tick_mul, &repo_root());
    let mut p1 = mk_policy();
    let r1 = engine_core::engine::run_episode(&bars_arc, &inst, &sim, &rand, p1.as_mut(), 42, 0, None);
    let mut p2 = mk_policy();
    let r2 = engine_core::engine::run_episode(&bars_arc, &inst, &sim, &rand, p2.as_mut(), 42, 0, None);

    assert_eq!(r1.summary.pnl_minor, r2.summary.pnl_minor);
    assert_eq!(r1.summary.n_trades, r2.summary.n_trades);
    assert_eq!(r1.trades.len(), r2.trades.len());
    for (a, b) in r1.trades.iter().zip(r2.trades.iter()) {
        assert_eq!(a.order_id, b.order_id);
        assert_eq!(a.ts_fill, b.ts_fill);
        assert_eq!(a.px_filled, b.px_filled);
        assert_eq!(a.fee, b.fee);
    }
    assert_eq!(r1.equity, r2.equity);
}
