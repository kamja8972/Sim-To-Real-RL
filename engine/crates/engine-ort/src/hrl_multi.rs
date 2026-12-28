//! Multi-asset hierarchical policy (engine_spec E16, v1.5): one shared router,
//! per-asset routing.
//!
//! Mirrors Python `policies/hrl_multi.py::MultiHierarchicalPolicy` exactly:
//! every `decision_interval` bars each asset's 7 regime features (per-asset
//! `compute_features` first 6 values + the SHARED account `dd_norm`) are
//! batched into a single (N, 7) router inference; row-wise first-max argmax
//! selects a fresh skill per asset (option reset); the actions form the E14
//! `a_vec` (asset index order).

use std::path::Path;

use engine_core::engine_multi::{MultiObs, MultiPolicy};
use engine_core::types::Bars;

use crate::{cached_session, compute_features, OnnxSession};

/// E16 evaluation policy: one shared router routes every asset independently.
pub struct MultiHrlPolicy {
    sess: std::sync::Arc<OnnxSession>,
    skills: Vec<String>,
    interval: usize,
    bars_list: Vec<Bars>,
    tick_muls: Vec<i64>,
    first_closes: Vec<f64>,
    initial_cash: i64,
    sine_period: f64,
    sine_amplitude: f64,
    active: Option<Vec<usize>>,
    prev_actions: Vec<f64>,
}

impl MultiHrlPolicy {
    /// Loads manifest.json (skills/decision_interval/router file) + router.onnx.
    ///
    /// # Errors
    /// Returns a message on I/O, JSON, or missing manifest fields.
    pub fn load(model_dir: &Path, bars_list: Vec<Bars>, tick_muls: Vec<i64>,
                initial_cash: i64) -> Result<MultiHrlPolicy, String> {
        let m: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(model_dir.join("manifest.json"))
                .map_err(|e| format!("read manifest: {}", e))?)
            .map_err(|e| format!("manifest json: {}", e))?;
        let skills: Vec<String> = m.get("skills").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .ok_or("manifest missing skills")?;
        let interval = m.get("decision_interval").and_then(|v| v.as_u64())
            .unwrap_or(20) as usize;
        let router = m.get("router").and_then(|r| r.get("file"))
            .and_then(|v| v.as_str()).unwrap_or("router.onnx");
        let sess = cached_session(&model_dir.join(router))?;
        let n = bars_list.len();
        let first_closes = bars_list.iter().map(|b| b.close[0] as f64).collect();
        Ok(MultiHrlPolicy {
            sess,
            skills,
            interval,
            bars_list,
            tick_muls,
            first_closes,
            initial_cash,
            sine_period: 200.0,
            sine_amplitude: 0.6,
            active: None,
            prev_actions: vec![0.0; n],
        })
    }
}

impl MultiPolicy for MultiHrlPolicy {
    fn act(&mut self, obs: &MultiObs) -> Vec<f64> {
        let t = obs.t as usize;
        if t == 0 {
            // E16: fresh episode - reset router/skill state, decide immediately.
            self.active = None;
            self.prev_actions = vec![0.0; self.bars_list.len()];
        }
        let n = self.bars_list.len();
        if self.active.is_none() || t % self.interval == 0 {
            // (N, 7) batched regime features: per-asset compute_features first 6
            // values + the SHARED account dd_norm (E16.1).
            let mut x: Vec<f32> = Vec::with_capacity(n * 7);
            for i in 0..n {
                let vpl = (obs.closes[i] as i64) * self.tick_muls[i];
                let comp = compute_features(&self.bars_list[i], t, obs.positions[i],
                                            vpl, obs.equity, self.initial_cash,
                                            self.prev_actions[i]);
                for k in 0..6 {
                    x.push(comp[k] as f32);
                }
                x.push((obs.dd_now_bp / 1000.0) as f32);
            }
            let out = self.sess.infer_batch(&x, n, 7)
                .expect("hrl-multi router infer failed");
            // Row-wise argmax, first-max on ties (matches np.argmax).
            let k = self.skills.len().max(1);
            let mut active: Vec<usize> = Vec::with_capacity(n);
            for r in 0..n {
                let mut best = 0usize;
                let mut bv = out[r * k];
                for c in 1..k {
                    if out[r * k + c] > bv {
                        best = c;
                        bv = out[r * k + c];
                    }
                }
                active.push(best);
            }
            self.active = Some(active);
        }
        let act = self.active.clone().unwrap_or_default();
        let mut a_vec: Vec<f64> = Vec::with_capacity(n);
        for i in 0..n {
            let idx = act.get(i).copied().unwrap_or(0);
            let a = match self.skills.get(idx).map(|s| s.as_str()) {
                Some("sine") => {
                    let a = self.sine_amplitude
                        * (2.0 * std::f64::consts::PI * obs.t / self.sine_period).sin();
                    a.clamp(-1.0, 1.0)
                }
                Some("chase") => {
                    let ref_c = self.first_closes[i];
                    if ref_c <= 0.0 {
                        0.0
                    } else {
                        let a = (ref_c - obs.closes[i]) / (0.01 * ref_c);
                        a.tanh().clamp(-1.0, 1.0)
                    }
                }
                _ => 0.0,
            };
            a_vec.push(a);
        }
        self.prev_actions = a_vec.clone();
        a_vec
    }
}
