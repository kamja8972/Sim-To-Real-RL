//! Golden-case parity harness (T2): run a case dir and compare with expected outputs.

use engine_core::engine::{run_episode, DummyChase, DummySine, NoPolicy, Policy};
use engine_core::engine_multi::{run_episode_multi, DummySineMulti, MultiPolicy, NoPolicyMulti};
use engine_core::types::{Bars, Instrument, Randomization, SimConfig};
use serde_json::Value;
use std::path::{Path, PathBuf};

use crate::config::{load_randomization, load_sim_config};
use crate::load::{load_bars, load_instruments};

/// Builds the policy for a golden case, resolving model paths against the repo root.
#[allow(clippy::too_many_arguments)]
fn build_policy(sim: &SimConfig, first_close: i64, bars: std::sync::Arc<engine_core::types::Bars>,
                tick_mul: i64, resolved_paths: Option<&std::collections::HashMap<String, std::path::PathBuf>>)
    -> Box<dyn Policy> {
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
            let path = resolved_paths.as_ref()
                .and_then(|m| m.get(&sim.policy.path).cloned())
                .unwrap_or_else(|| std::path::PathBuf::from(&sim.policy.path));
            Box::new(engine_ort::OnnxPolicy::load(&path, bars, tick_mul,
                                                  sim.initial_cash_minor)
                .expect("failed to load onnx policy"))
        }
        "hrl" => {
            let path = resolved_paths.as_ref()
                .and_then(|m| m.get(&sim.policy.path).cloned())
                .unwrap_or_else(|| std::path::PathBuf::from(&sim.policy.path));
            Box::new(engine_ort::hrl::HrlPolicy::load(&path, bars.clone(),
                                                      tick_mul, sim.initial_cash_minor)
                .expect("failed to load hrl router"))
        }
        "composite" => {
            let base_path = resolved_paths.as_ref()
                .and_then(|m| m.get(&sim.policy.path).cloned())
                .unwrap_or_else(|| std::path::PathBuf::from(&sim.policy.path));
            let ro_path = resolved_paths.as_ref()
                .and_then(|m| m.get(&sim.policy.path_risk_off).cloned())
                .unwrap_or_else(|| std::path::PathBuf::from(&sim.policy.path_risk_off));
            let base = engine_ort::OnnxPolicy::load(&base_path,
                bars.clone(), tick_mul, sim.initial_cash_minor).expect("base policy");
            let ro = engine_ort::OnnxPolicy::load(&ro_path,
                bars, tick_mul, sim.initial_cash_minor).expect("risk_off policy");
            Box::new(engine_ort::Composite { base, risk_off: ro, mode: "base".to_string() })
        }
        other => panic!("policy type {} not supported", other),
    }
}

fn parse_csv_i64_rows(path: &Path) -> Result<Vec<Vec<String>>, String> {
    let content = std::fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
    let mut rows = Vec::new();
    for (i, line) in content.lines().enumerate() {
        if i == 0 { continue; }
        if line.trim().is_empty() { continue; }
        rows.push(line.split(',').map(|s| s.to_string()).collect());
    }
    Ok(rows)
}

fn num_close(a: f64, b: f64) -> bool {
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs()).max(1.0);
    diff / scale <= 1e-9
}

/// Runs the golden case at `case_dir` and verifies against `expected/`.
/// Returns Ok(report) on pass.
pub fn run_parity_case(case_dir: &Path) -> Result<String, String> {
    let sim_path = case_dir.join("sim.toml");
    let rand_path = case_dir.join("randomization.toml");
    let expected = case_dir.join("expected");

    // repo root = 3 levels above case dir (specs/parity/<case>)
    let repo_root = case_dir.ancestors().nth(3)
        .ok_or("cannot resolve repo root")?.to_path_buf();

    let sim = load_sim_config(&sim_path)?;
    let rand = load_randomization(&rand_path)?;
    if !sim.instruments.is_empty() {
        // E14 multi-asset case: shared-account engine + instrument_id-tagged CSVs.
        return run_parity_case_multi(case_dir, &expected, &repo_root, &sim, &rand);
    }
    let data_dir: PathBuf = if Path::new(&sim.data_dir).is_absolute() {
        PathBuf::from(&sim.data_dir)
    } else {
        repo_root.join(&sim.data_dir)
    };
    let bars = load_bars(&data_dir, sim.instrument_id)?;
    let instruments = load_instruments(&data_dir)?;
    let inst = instruments.iter().find(|i| i.instrument_id == sim.instrument_id)
        .ok_or("instrument not found")?.clone();
    let tick_mul = inst.tick_size * inst.lot_size * inst.contract_size;
    let bars_arc = std::sync::Arc::new(bars);
    // resolve policy model paths against repo root
    let mut resolved: std::collections::HashMap<String, std::path::PathBuf> = std::collections::HashMap::new();
    for key in [&sim.policy.path, &sim.policy.path_risk_off] {
        if !key.is_empty() {
            let p = std::path::Path::new(key);
            let abs = if p.is_absolute() { p.to_path_buf() } else { repo_root.join(p) };
            resolved.insert(key.clone(), abs);
        }
    }
    let mut policy = build_policy(&sim, bars_arc.close[0], bars_arc.clone(), tick_mul, Some(&resolved));

    let seed: u64 = match std::fs::read_to_string(case_dir.join("case_meta.json")) {
        Ok(txt) => serde_json::from_str::<Value>(&txt)
            .ok()
            .and_then(|v| v.get("seed").and_then(|s| s.as_u64()))
            .unwrap_or(42),
        Err(_) => 42,
    };
    // L2 requires an ONNX exec model closure (engine_spec E5-L2)
    let mut l2_session = if sim.exec.fill_model == "L2" {
        let base = if std::path::Path::new(&sim.exec.exec_model_path).is_absolute() {
            std::path::PathBuf::from(&sim.exec.exec_model_path)
        } else {
            repo_root.join(&sim.exec.exec_model_path)
        };
        let model_path = if base.is_dir() { base.join("exec_model.onnx") } else { base };
        Some(engine_ort::OnnxSession::load_file(&model_path)
            .expect("failed to load exec model for L2"))
    } else { None };
    let mut l2_fn = l2_session.as_mut().map(|s| move |f: &[f32; 8]| -> f32 {
        s.infer_batch(f, 1, 8).expect("ort infer failed")[0]
    });
    let res = run_episode(&bars_arc, &inst, &sim, &rand, policy.as_mut(), seed, 0,
                          l2_fn.as_mut().map(|f| f as &mut dyn FnMut(&[f32; 8]) -> f32));


    let mut report = String::new();
    let mut failures: Vec<String> = Vec::new();

    // summary.json compare
    let exp_summary: Value = serde_json::from_str(
        &std::fs::read_to_string(expected.join("summary.json")).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let got_summary = serde_json::to_value(&res.summary).map_err(|e| e.to_string())?;
    let int_fields = ["pnl_minor","n_trades","turnover_lots","fees_minor","n_bars",
                      "n_orders","n_rejected","n_risk_clamped","seed","episode_id"];
    for k in int_fields {
        let e = exp_summary.get(k).and_then(|v| v.as_i64())
            .ok_or_else(|| format!("expected summary missing int {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_i64())
            .ok_or_else(|| format!("got summary missing int {}", k))?;
        if e != g { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }
    for k in ["return_bp","max_drawdown_bp","sharpe_est","latency_p50_ns","latency_p95_ns"] {
        let e = exp_summary.get(k).and_then(|v| v.as_f64())
            .ok_or_else(|| format!("expected summary missing float {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_f64())
            .ok_or_else(|| format!("got summary missing float {}", k))?;
        if !num_close(e, g) { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }
    for k in ["survived"] {
        let e = exp_summary.get(k).and_then(|v| v.as_bool())
            .ok_or_else(|| format!("expected summary missing bool {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_bool())
            .ok_or_else(|| format!("got summary missing bool {}", k))?;
        if e != g { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }
    for k in ["terminated_reason"] {
        let e = exp_summary.get(k).and_then(|v| v.as_str())
            .ok_or_else(|| format!("expected summary missing str {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_str())
            .ok_or_else(|| format!("got summary missing str {}", k))?;
        if e != g { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }

    // trades.csv compare (full field-by-field, integers exact)
    let exp_trades = parse_csv_i64_rows(&expected.join("trades.csv"))?;
    let got_trades: Vec<String> = res.trades.iter().map(|t| format!(
        "{},{},{},{},{},{},{},{},{},{}",
        t.order_id, t.ts_send, t.ts_fill, t.side, t.qty_requested, t.qty_filled,
        t.px_requested, t.px_filled, t.fee, t.liquidity)).collect();
    if exp_trades.len() != got_trades.len() {
        failures.push(format!("trades count: expected {} got {}", exp_trades.len(), got_trades.len()));
    } else {
        for (i, (e, g)) in exp_trades.iter().zip(got_trades.iter()).enumerate() {
            let e_str = e.join(",");
            if e_str != *g { failures.push(format!("trades[{}] mismatch:\n  exp {}\n  got {}", i, e_str, g)); }
        }
    }

    // orders.csv compare
    let exp_orders = parse_csv_i64_rows(&expected.join("orders.csv"))?;
    let got_orders: Vec<String> = res.orders.iter().map(|o| format!(
        "{},{},{},{},{},{},{}",
        o.order_id, o.ts_send, o.side, o.qty_requested, o.px_requested, o.status, o.reason)).collect();
    if exp_orders.len() != got_orders.len() {
        failures.push(format!("orders count: expected {} got {}", exp_orders.len(), got_orders.len()));
    } else {
        for (i, (e, g)) in exp_orders.iter().zip(got_orders.iter()).enumerate() {
            let e_str = e.join(",");
            if e_str != *g { failures.push(format!("orders[{}] mismatch:\n  exp {}\n  got {}", i, e_str, g)); }
        }
    }

    // equity.csv compare (exact ints)
    let exp_equity = parse_csv_i64_rows(&expected.join("equity.csv"))?;
    if exp_equity.len() != res.equity.len() {
        failures.push(format!("equity rows: expected {} got {}", exp_equity.len(), res.equity.len()));
    } else {
        for (i, (e, (ts, eq))) in exp_equity.iter().zip(res.equity.iter()).enumerate() {
            if e.len() != 2 { failures.push(format!("equity[{}] malformed", i)); continue; }
            if e[0] != ts.to_string() || e[1] != eq.to_string() {
                failures.push(format!("equity[{}]: expected ({},{}) got ({},{})", i, e[0], e[1], ts, eq));
                if failures.len() > 5 { break; }
            }
        }
    }

    if failures.is_empty() {
        report.push_str(&format!("PASS {}: trades={} orders={} term={}\n",
            case_dir.display(), res.trades.len(), res.orders.len(), res.summary.terminated_reason));
        Ok(report)
    } else {
        let mut msg = format!("FAIL {}: {} mismatch(es)\n", case_dir.display(), failures.len());
        for f in failures.iter().take(10) {
            msg.push_str(&format!("  - {}\n", f));
        }
        Err(msg)
    }
}

/// Runs a multi-asset golden case (E14): shared-account engine, instrument_id-prefixed CSVs.
fn run_parity_case_multi(case_dir: &Path, expected: &Path, repo_root: &Path,
                         sim: &SimConfig, rand: &Option<Randomization>) -> Result<String, String> {
    let data_dir: PathBuf = if Path::new(&sim.data_dir).is_absolute() {
        PathBuf::from(&sim.data_dir)
    } else {
        repo_root.join(&sim.data_dir)
    };
    let instruments = load_instruments(&data_dir)?;
    let mut insts: Vec<Instrument> = Vec::new();
    for id in &sim.instruments {
        let inst = instruments.iter().find(|i| i.instrument_id == *id)
            .ok_or_else(|| format!("instrument {} not found", id))?.clone();
        insts.push(inst);
    }
    let mut bars_list: Vec<Bars> = Vec::new();
    for id in &sim.instruments {
        bars_list.push(load_bars(&data_dir, *id)?);
    }

    let seed: u64 = match std::fs::read_to_string(case_dir.join("case_meta.json")) {
        Ok(txt) => serde_json::from_str::<Value>(&txt).ok()
            .and_then(|v| v.get("seed").and_then(|s| s.as_u64())).unwrap_or(42),
        Err(_) => 42,
    };

    let mut policy: Box<dyn MultiPolicy> = match sim.policy.kind.as_str() {
        "none" => Box::new(NoPolicyMulti),
        "dummy_sine_multi" => {
            let (period, amplitude) = match &sim.policy.params {
                Some(toml::Value::Table(t)) => (
                    t.get("period").and_then(|v| v.as_integer()).unwrap_or(200),
                    t.get("amplitude").and_then(|v| v.as_float()).unwrap_or(0.6),
                ),
                _ => (200, 0.6),
            };
            Box::new(DummySineMulti { period, amplitude, n: insts.len(), t: 0 })
        }
        "hrl-multi" => {
            let p = std::path::Path::new(&sim.policy.path);
            let path = if p.is_absolute() { p.to_path_buf() } else { repo_root.join(p) };
            let tick_muls: Vec<i64> = insts.iter()
                .map(|i| i.tick_size * i.lot_size * i.contract_size).collect();
            Box::new(engine_ort::hrl_multi::MultiHrlPolicy::load(
                &path, bars_list.clone(), tick_muls, sim.initial_cash_minor)
                .expect("failed to load hrl-multi router"))
        }
        other => return Err(format!(
            "policy type {} not supported in multi mode (E14 v1.3)", other)),
    };

    let res = run_episode_multi(&bars_list, &insts, sim, rand, policy.as_mut(), seed, 0);

    let mut failures: Vec<String> = Vec::new();

    // summary.json compare (same fields as single mode)
    let exp_summary: Value = serde_json::from_str(
        &std::fs::read_to_string(expected.join("summary.json")).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let got_summary = serde_json::to_value(&res.summary).map_err(|e| e.to_string())?;
    for k in ["pnl_minor", "n_trades", "turnover_lots", "fees_minor", "n_bars",
              "n_orders", "n_rejected", "n_risk_clamped", "seed", "episode_id"] {
        let e = exp_summary.get(k).and_then(|v| v.as_i64())
            .ok_or_else(|| format!("expected summary missing int {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_i64())
            .ok_or_else(|| format!("got summary missing int {}", k))?;
        if e != g { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }
    for k in ["return_bp", "max_drawdown_bp", "sharpe_est", "latency_p50_ns", "latency_p95_ns"] {
        let e = exp_summary.get(k).and_then(|v| v.as_f64())
            .ok_or_else(|| format!("expected summary missing float {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_f64())
            .ok_or_else(|| format!("got summary missing float {}", k))?;
        if !num_close(e, g) { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }
    for k in ["survived"] {
        let e = exp_summary.get(k).and_then(|v| v.as_bool())
            .ok_or_else(|| format!("expected summary missing bool {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_bool())
            .ok_or_else(|| format!("got summary missing bool {}", k))?;
        if e != g { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }
    for k in ["terminated_reason"] {
        let e = exp_summary.get(k).and_then(|v| v.as_str())
            .ok_or_else(|| format!("expected summary missing str {}", k))?;
        let g = got_summary.get(k).and_then(|v| v.as_str())
            .ok_or_else(|| format!("got summary missing str {}", k))?;
        if e != g { failures.push(format!("summary.{}: expected {} got {}", k, e, g)); }
    }

    // trades.csv compare (instrument_id first, E14.4)
    let exp_trades = parse_csv_i64_rows(&expected.join("trades.csv"))?;
    let got_trades: Vec<String> = res.trades.iter().map(|mt| format!(
        "{},{},{},{},{},{},{},{},{},{},{}",
        mt.instrument_id, mt.trade.order_id, mt.trade.ts_send, mt.trade.ts_fill,
        mt.trade.side, mt.trade.qty_requested, mt.trade.qty_filled,
        mt.trade.px_requested, mt.trade.px_filled, mt.trade.fee, mt.trade.liquidity)).collect();
    if exp_trades.len() != got_trades.len() {
        failures.push(format!("trades count: expected {} got {}", exp_trades.len(), got_trades.len()));
    } else {
        for (i, (e, g)) in exp_trades.iter().zip(got_trades.iter()).enumerate() {
            let e_str = e.join(",");
            if e_str != *g { failures.push(format!("trades[{}] mismatch:\n  exp {}\n  got {}", i, e_str, g)); }
        }
    }

    // orders.csv compare (instrument_id first, E14.4)
    let exp_orders = parse_csv_i64_rows(&expected.join("orders.csv"))?;
    let got_orders: Vec<String> = res.orders.iter().map(|mo| format!(
        "{},{},{},{},{},{},{},{}",
        mo.instrument_id, mo.order.order_id, mo.order.ts_send, mo.order.side,
        mo.order.qty_requested, mo.order.px_requested, mo.order.status, mo.order.reason)).collect();
    if exp_orders.len() != got_orders.len() {
        failures.push(format!("orders count: expected {} got {}", exp_orders.len(), got_orders.len()));
    } else {
        for (i, (e, g)) in exp_orders.iter().zip(got_orders.iter()).enumerate() {
            let e_str = e.join(",");
            if e_str != *g { failures.push(format!("orders[{}] mismatch:\n  exp {}\n  got {}", i, e_str, g)); }
        }
    }

    // equity.csv compare (account level, exact ints)
    let exp_equity = parse_csv_i64_rows(&expected.join("equity.csv"))?;
    if exp_equity.len() != res.equity.len() {
        failures.push(format!("equity rows: expected {} got {}", exp_equity.len(), res.equity.len()));
    } else {
        for (i, (e, (ts, eq))) in exp_equity.iter().zip(res.equity.iter()).enumerate() {
            if e.len() != 2 { failures.push(format!("equity[{}] malformed", i)); continue; }
            if e[0] != ts.to_string() || e[1] != eq.to_string() {
                failures.push(format!("equity[{}]: expected ({},{}) got ({},{})", i, e[0], e[1], ts, eq));
                if failures.len() > 5 { break; }
            }
        }
    }

    if failures.is_empty() {
        Ok(format!("PASS {}: trades={} orders={} term={}\n",
            case_dir.display(), res.trades.len(), res.orders.len(), res.summary.terminated_reason))
    } else {
        let mut msg = format!("FAIL {}: {} mismatch(es)\n", case_dir.display(), failures.len());
        for f in failures.iter().take(10) {
            msg.push_str(&format!("  - {}\n", f));
        }
        Err(msg)
    }
}
