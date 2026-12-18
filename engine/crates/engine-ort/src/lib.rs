//! engine-ort: ONNX policy inference for Rust (T3 parity + MC with trained policies).
//!
//! `OnnxPolicy` mirrors `qtresearch.engine_ref.policies.OnnxPolicy`:
//! manifest feature_list resolution (raw obs keys first, then computed features),
//! normalization from the manifest, deterministic-mean action, prev_action tracking.
//! The computed-feature math must match `qtresearch.envs.sim_env.compute_features`
//! bit-for-bit on f64 (population std via 2-pass algorithm).
#![deny(missing_docs)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use engine_core::engine::{Obs, Policy};
use engine_core::types::Bars;
use ort::environment::Environment;

static ORT_ENV: OnceLock<Arc<Environment>> = OnceLock::new();

thread_local! {
    /// Per-thread session cache (D7): sessions are expensive to load and NOT
    /// shareable across threads (`run` takes `&mut self`), so each rayon worker
    /// keeps its own loaded sessions keyed by resolved model path.
    static SESSION_CACHE: std::cell::RefCell<std::collections::HashMap<PathBuf, Arc<OnnxSession>>>
        = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Returns a thread-cached session for the model file, loading on first use (D7).
pub fn cached_session(onnx_path: &Path) -> Result<Arc<OnnxSession>, String> {
    let key = onnx_path.to_path_buf();
    if let Some(hit) = SESSION_CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(hit);
    }
    let sess = Arc::new(OnnxSession::load_file(onnx_path)?);
    SESSION_CACHE.with(|c| c.borrow_mut().insert(key, sess.clone()));
    Ok(sess)
}

fn ort_env() -> Result<Arc<Environment>, String> {
    if let Some(e) = ORT_ENV.get() {
        return Ok(e.clone());
    }
    let env: Arc<Environment> = Arc::new(ort::init().build().map_err(|e| format!("ort env: {}", e))?);
    let _ = ORT_ENV.set(env.clone());
    Ok(env)
}

/// ONNX Runtime session wrapper (thread-cached via [`cached_session`], D7).
pub struct OnnxSession {
    /// Process-global ONNX Runtime environment (kept alive for the session).
    _env: Arc<Environment>,
    /// Underlying ORT session (guarded: `run` takes `&mut self`).
    session: std::sync::Mutex<ort::session::Session>,
    /// Name of the single input tensor ("obs").
    input_name: String,
}

impl OnnxSession {
    /// Load a policy bundle (directory containing policy.onnx).
    pub fn load(model_dir: &Path) -> Result<OnnxSession, String> {
        let onnx_path = model_dir.join("policy.onnx");
        Self::load_file(&onnx_path)
    }

    /// Load an ONNX file directly (exec model uses exec_model.onnx).
    pub fn load_file(onnx_path: &Path) -> Result<OnnxSession, String> {
        let env = ort_env()?;
        let session = ort::session::Session::builder(&env)
            .map_err(|e| e.to_string())?
            .commit_from_file(onnx_path)
            .map_err(|e| format!("load {:?}: {}", onnx_path, e))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or("model has no inputs")?;
        Ok(OnnxSession { _env: env.into(), session: std::sync::Mutex::new(session), input_name })
    }

    /// obs: row-major [T x D] f32. Returns T action means.
    pub fn infer_batch(&self, data: &[f32], rows: usize, dim: usize) -> Result<Vec<f32>, String> {
        let tensor = ort::value::Tensor::from_array(([rows, dim], data.to_vec()))
            .map_err(|e| e.to_string())?;
        let mut guarded = self.session.lock().map_err(|e| e.to_string())?;
        let outputs = guarded
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| e.to_string())?;
        let out = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (shape, view) = out;
        let _ = shape;
        Ok(view.iter().copied().collect())
    }
}

/// Computed features — MUST match Python `compute_features` exactly (f64 math order).
/// Order: [log_ret_1, log_ret_5, log_ret_20, vol_20, pos_frac, unreal_bp, prev_action]
pub fn compute_features(bars: &Bars, t: usize, position: i64, vpl: i64,
                        equity: i64, initial_cash: i64, prev_action: f64) -> [f64; 7] {
    let c = &bars.close;
    let logret = |k: usize| -> f64 {
        if k > t { return 0.0; }
        let j = t - k;
        if c[j] <= 0 || c[t] <= 0 { 0.0 } else { (c[t] as f64 / c[j] as f64).ln() }
    };
    let lo = t.saturating_sub(19).max(1);
    let mut rets: Vec<f64> = Vec::new();
    if t >= 1 {
        for i in lo..=t {
            let pm1 = c[i - 1];
            let ci = c[i];
            if pm1 > 0 && ci > 0 {
                rets.push((ci as f64 / pm1 as f64).ln());
            }
        }
    }
    let vol20 = if rets.len() > 1 {
        // 2-pass population std (matches numpy std ddof=0)
        let mean = rets.iter().sum::<f64>() / rets.len() as f64;
        let var = rets.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>()
            / rets.len() as f64;
        var.sqrt()
    } else {
        0.0
    };
    let denom = initial_cash.max(1) as f64;
    [
        logret(1),
        logret(5),
        logret(20),
        vol20,
        (position * vpl) as f64 / denom,
        (equity - initial_cash) as f64 / denom * 10000.0,
        prev_action,
    ]
}

/// v2 order-book features appended to the base set (D5) — mirrors Python
/// `compute_features_v2`: spread_bp, depth_imbalance.
pub fn orderbook_features(bars: &Bars, t: usize) -> (f32, f32) {
    let c = bars.close[t];
    let (bb, ba) = (bars.best_bid[t], bars.best_ask[t]);
    let spread_bp = if c > 0 && ba > bb { (ba - bb) as f64 / c as f64 * 10000.0 } else { 0.0 };
    let total = bars.bid_size[t] + bars.ask_size[t];
    let imb = if total > 0 {
        (bars.bid_size[t] - bars.ask_size[t]) as f64 / total as f64
    } else {
        0.0
    };
    (spread_bp as f32, imb as f32)
}

/// Manifest-driven ONNX policy (deterministic-mean actor) with internal feature build.
pub struct OnnxPolicy {
    /// ORT session for policy.onnx (thread-cached, D7).
    sess: Arc<OnnxSession>,
    /// Feature names in input order (from manifest).
    features: Vec<String>,
    /// Per-feature normalization means (from manifest).
    mean: Vec<f32>,
    /// Per-feature normalization stds (from manifest).
    std: Vec<f32>,
    /// Bars history for computed features (shared).
    bars: Arc<Bars>,
    /// tick_size * lot_size * contract_size (value-per-lot multiplier).
    tick_mul: i64,
    /// Episode initial cash (for pos_frac / unreal_bp features).
    initial_cash: i64,
    /// Previous clamped action (feature "prev_action").
    prev_action: f64,
    /// D1 history: raw feature frames (pre-normalization), newest last.
    hist: Vec<Vec<f32>>,
    /// History window length from manifest (0 = single frame).
    hist_len: usize,
    /// History stride from manifest.
    hist_stride: usize,
    /// Whether the feature set includes v2 order-book features.
    has_v2: bool,
}

impl OnnxPolicy {
    /// Real constructor (kept separate to read the manifest first).
    pub fn load(model_dir: &Path, bars: Arc<Bars>, tick_mul: i64,
                initial_cash: i64) -> Result<OnnxPolicy, String> {
        let manifest_path = model_dir.join("manifest.json");
        let m: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&manifest_path)
                .map_err(|e| format!("read {:?}: {}", manifest_path, e))?)
            .map_err(|e| format!("parse manifest: {}", e))?;
        let features: Vec<String> = m["feature_list"].as_array()
            .ok_or("manifest feature_list")?
            .iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let mean: Vec<f32> = m["normalization"]["mean"].as_array()
            .ok_or("manifest normalization.mean")?
            .iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
        let std: Vec<f32> = m["normalization"]["std"].as_array()
            .ok_or("manifest normalization.std")?
            .iter().map(|v| v.as_f64().unwrap_or(1.0) as f32).collect();
        let hist_len = m["history_length"].as_u64().unwrap_or(0) as usize;
        let hist_stride = m["history_stride"].as_u64().unwrap_or(1).max(1) as usize;
        let has_v2 = features.iter().any(|f| f == "spread_bp" || f == "depth_imbalance");
        let sess = cached_session(&model_dir.join("policy.onnx"))?;
        Ok(OnnxPolicy {
            sess, features, mean, std, bars, tick_mul, initial_cash,
            prev_action: 0.0, hist: Vec::new(), hist_len, hist_stride, has_v2,
        })
    }

    fn feature_value(&self, name: &str, obs: &Obs, comp: &[f64; 7]) -> f64 {
        match name {
            "log_ret_1" => comp[0],
            "log_ret_5" => comp[1],
            "log_ret_20" => comp[2],
            "vol_20" => comp[3],
            "pos_frac" => comp[4],
            "unreal_bp" => comp[5],
            "prev_action" => comp[6],
            "close_tick" => obs.close_tick,
            "t" => obs.t,
            "position" => obs.position as f64,
            "cash" => obs.cash as f64,
            "equity" => obs.equity as f64,
            "initial_cash" => obs.initial_cash as f64,
            "dd_now_bp" => obs.dd_now_bp,
            "volume" => obs.volume,
            "spread_bp" => orderbook_features(&self.bars, obs.t as usize).0 as f64,
            "depth_imbalance" => orderbook_features(&self.bars, obs.t as usize).1 as f64,
            other => panic!("unknown feature: {}", other),
        }
    }
}

impl Policy for OnnxPolicy {
    fn act(&mut self, obs: &Obs) -> f64 {
        let t = obs.t as usize;
        let vpl = (obs.close_tick as i64) * self.tick_mul;
        let comp = compute_features(&self.bars, t, obs.position, vpl,
                                    obs.equity, self.initial_cash, self.prev_action);
        let mut x_raw = Vec::with_capacity(self.features.len());
        for name in self.features.iter() {
            let raw = self.feature_value(name, obs, &comp) as f32;
            x_raw.push(raw);
        }
        self.hist.push(x_raw.clone());
        // D1: sliding window sparsely sampled by stride, front-padded until full
        // (mirrors Python env + OnnxPolicy window logic exactly).
        let arr: Vec<f32> = if self.hist_len > 0 {
            let n = self.hist.len();
            let mut window: Vec<Vec<f32>> = if self.hist_stride > 1 {
                (0..n).rev().step_by(self.hist_stride).take(self.hist_len)
                    .map(|i| self.hist[i].clone()).collect()
            } else {
                self.hist[n.saturating_sub(self.hist_len)..].to_vec()
            };
            window.reverse();
            while window.len() < self.hist_len {
                let first = window.first().cloned().unwrap_or_else(|| x_raw.clone());
                window.insert(0, first);
            }
            window.into_iter().flatten().collect()
        } else {
            x_raw
        };
        let dim = arr.len();
        let x: Vec<f32> = arr.iter().enumerate()
            .map(|(i, v)| (v - self.mean[i]) / self.std[i]).collect();
        let out = self.sess.infer_batch(&x, 1, dim).expect("ort infer failed");
        let a = out[0] as f64;
        let a = a.clamp(-1.0, 1.0);
        self.prev_action = a;
        a
    }
}

/// Composite policy (engine_spec E10): base / risk_off switching via set_mode.
pub struct Composite {
    /// Default policy while drawdown is below the switch threshold.
    pub base: OnnxPolicy,
    /// Policy activated while drawdown exceeds the switch threshold.
    pub risk_off: OnnxPolicy,
    /// Current mode: "base" | "risk_off".
    pub mode: String,
}

impl Policy for Composite {
    fn act(&mut self, obs: &Obs) -> f64 {
        if self.mode == "risk_off" {
            self.risk_off.act(obs)
        } else {
            self.base.act(obs)
        }
    }

    fn set_mode(&mut self, mode: &str) {
        self.mode = mode.to_string();
    }
}
