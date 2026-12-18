//! Spec types (engine_spec §E, data_spec §D3).

use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct Instrument {
    pub instrument_id: i32,
    pub symbol: String,
    pub tick_size: i64,
    pub lot_size: i64,
    pub contract_size: i64,
    pub fee_rate_bps: i32,
}

#[derive(Debug, Clone)]
pub struct Bar {
    pub ts: i64,
    pub open: i64,
    pub high: i64,
    pub low: i64,
    pub close: i64,
    pub volume: i64,
    #[allow(dead_code)]
    pub best_bid: i64,
    #[allow(dead_code)]
    pub best_ask: i64,
    #[allow(dead_code)]
    pub bid_size: i64,
    #[allow(dead_code)]
    pub ask_size: i64,
}

pub struct Bars {
    pub ts: Vec<i64>,
    pub open: Vec<i64>,
    pub high: Vec<i64>,
    pub low: Vec<i64>,
    pub close: Vec<i64>,
    pub volume: Vec<i64>,
    pub best_bid: Vec<i64>,
    pub best_ask: Vec<i64>,
    pub bid_size: Vec<i64>,
    pub ask_size: Vec<i64>,
}

impl Bars {
    pub fn from_bars(bars: &[Bar]) -> Bars {
        Bars {
            ts: bars.iter().map(|b| b.ts).collect(),
            open: bars.iter().map(|b| b.open).collect(),
            high: bars.iter().map(|b| b.high).collect(),
            low: bars.iter().map(|b| b.low).collect(),
            close: bars.iter().map(|b| b.close).collect(),
            volume: bars.iter().map(|b| b.volume).collect(),
            best_bid: bars.iter().map(|b| b.best_bid).collect(),
            best_ask: bars.iter().map(|b| b.best_ask).collect(),
            bid_size: bars.iter().map(|b| b.bid_size).collect(),
            ask_size: bars.iter().map(|b| b.ask_size).collect(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RiskCfg {
    pub v_max_minor: i64,
    pub max_leverage: f64,
    pub max_position_lots: i64,
    pub daily_loss_limit_minor: i64,
    pub max_drawdown_bp: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExecCfg {
    pub fill_model: String,
    #[serde(default)]
    pub latency_ns: i64,
    #[serde(default)]
    pub slippage_ticks: f64,
    #[serde(default)]
    pub slippage_noise_std: f64,
    #[serde(default)]
    pub impact_lambda: f64,
    #[serde(default)]
    pub gap_prob: f64,
    #[serde(default)]
    pub gap_max_ticks: i64,
    #[serde(default)]
    pub exec_model_path: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PolicyCfg {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub path_risk_off: String,
    #[serde(default)]
    pub switch_dd_bp: i64,
    #[serde(default)]
    pub params: Option<toml::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SimConfigRaw {
    pub schema_version: i64,
    pub data: DataCfg,
    pub episode: EpisodeCfg,
    pub risk: RiskCfg,
    pub execution: ExecCfg,
    pub policy: PolicyCfg,
    pub metrics: MetricsCfg,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DataCfg {
    pub dir: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EpisodeCfg {
    pub initial_cash_minor: i64,
    #[serde(default = "default_instrument")]
    pub instrument_id: i32,
}

fn default_instrument() -> i32 {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct MetricsCfg {
    pub bars_per_year: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Dist {
    pub dist: String,
    #[serde(default)]
    pub low: Option<f64>,
    #[serde(default)]
    pub high: Option<f64>,
    #[serde(default)]
    pub values: Option<Vec<f64>>,
    #[serde(default)]
    pub switch_prob: Option<f64>,
}

pub type RandScenarios = std::collections::BTreeMap<String, Dist>;

#[derive(Debug, Clone, Deserialize)]
pub struct Randomization {
    pub schema_version: i64,
    pub scenarios: Option<RandScenarios>,
}

pub struct SimConfig {
    pub initial_cash_minor: i64,
    pub instrument_id: i32,
    pub risk: RiskCfg,
    pub exec: ExecCfg,
    pub policy: PolicyCfg,
    pub bars_per_year: i64,
    pub data_dir: String,
}

impl SimConfig {
    pub fn from_raw(raw: SimConfigRaw) -> SimConfig {
        SimConfig {
            initial_cash_minor: raw.episode.initial_cash_minor,
            instrument_id: raw.episode.instrument_id,
            risk: raw.risk,
            exec: raw.execution,
            policy: raw.policy,
            bars_per_year: raw.metrics.bars_per_year,
            data_dir: raw.data.dir,
        }
    }
}
