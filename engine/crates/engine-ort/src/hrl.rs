//! Hierarchical policy (engine_spec E15, v1.4): regime router + deterministic skills.
//!
//! Mirrors Python `policies/hrl.py::HierarchicalPolicy` exactly: every
//! `decision_interval` bars the router.onnx logits (7 regime features) select a
//! skill by first-max argmax; skills are deterministic formulas of the obs
//! (sine/chase/flat). Regime features reuse `compute_features` (first 6 values)
//! plus `dd_norm = dd_now_bp / 1000`.

use std::path::Path;
use std::sync::Arc;

use engine_core::engine::{Obs, Policy};
use engine_core::types::Bars;

use crate::{compute_features, OnnxSession};

/// E15 evaluation policy: router argmax selects a skill every decision interval.
pub struct HrlPolicy {
    sess: Arc<OnnxSession>,
    skills: Vec<String>,
    interval: usize,
    bars: Arc<Bars>,
    tick_mul: i64,
    initial_cash: i64,
    sine_period: f64,
    sine_amplitude: f64,
    active: Option<usize>,
    prev_action: f64,
}

impl HrlPolicy {
    /// Loads manifest.json (skills/decision_interval/router file) + router.onnx.
    ///
    /// # Errors
    /// Returns a message on I/O, JSON, or missing manifest fields.
    pub fn load(model_dir: &Path, bars: Arc<Bars>, tick_mul: i64,
                initial_cash: i64) -> Result<HrlPolicy, String> {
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
        let sess = OnnxSession::load_file(&model_dir.join(router))?;
        Ok(HrlPolicy {
            sess: Arc::new(sess),
            skills,
            interval,
            bars,
            tick_mul,
            initial_cash,
            sine_period: 200.0,
            sine_amplitude: 0.6,
            active: None,
            prev_action: 0.0,
        })
    }
}

impl Policy for HrlPolicy {
    fn act(&mut self, obs: &Obs) -> f64 {
        let t = obs.t as usize;
        if t == 0 {
            // E15: fresh episode - reset router/skill state, decide immediately.
            self.active = None;
            self.prev_action = 0.0;
        }
        if self.active.is_none() || t % self.interval == 0 {
            let vpl = (obs.close_tick as i64) * self.tick_mul;
            let comp = compute_features(&self.bars, t, obs.position, vpl,
                                        obs.equity, self.initial_cash,
                                        self.prev_action);
            let mut x: Vec<f32> = Vec::with_capacity(7);
            for k in 0..6 {
                x.push(comp[k] as f32);
            }
            x.push((obs.dd_now_bp / 1000.0) as f32);
            let out = self.sess.infer_batch(&x, 1, 7).expect("hrl router infer failed");
            // argmax, first-max on ties (matches np.argmax)
            let mut best = 0usize;
            let mut bv = out.first().copied().unwrap_or(0.0);
            for (i, &v) in out.iter().enumerate().skip(1) {
                if v > bv {
                    best = i;
                    bv = v;
                }
            }
            self.active = Some(best);
        }
        let idx = self.active.unwrap_or(0);
        let a = match self.skills.get(idx).map(|s| s.as_str()) {
            Some("sine") => {
                let a = self.sine_amplitude
                    * (2.0 * std::f64::consts::PI * obs.t / self.sine_period).sin();
                a.clamp(-1.0, 1.0)
            }
            Some("chase") => {
                let ref_c = self.bars.close[0] as f64;
                if ref_c <= 0.0 {
                    0.0
                } else {
                    let a = (ref_c - obs.close_tick) / (0.01 * ref_c);
                    a.tanh().clamp(-1.0, 1.0)
                }
            }
            _ => 0.0,
        };
        self.prev_action = a;
        a
    }
}
