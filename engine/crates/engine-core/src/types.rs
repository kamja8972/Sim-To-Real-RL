//! Spec types (data_spec D3 config, D2 data rows) shared by the engine and IO crates.
//!
//! Every field's unit and meaning is part of the contract in `specs/data_spec.md`;
//! changing semantics requires a spec version bump.
#![deny(missing_docs)]

use serde::Deserialize;

/// A tradable contract: tick/lot sizing and fee schedule (instruments.parquet row).
#[derive(Debug, Clone)]
pub struct Instrument {
    /// Unique instrument identifier.
    pub instrument_id: i32,
    /// Human-readable symbol (e.g. "SIM/USD").
    pub symbol: String,
    /// Value of one price tick in minor currency units (e.g. USD cent).
    pub tick_size: i64,
    /// Number of asset units per lot.
    pub lot_size: i64,
    /// Contract multiplier per asset unit (v1 sample = 1).
    pub contract_size: i64,
    /// Commission in basis points of notional.
    pub fee_rate_bps: i32,
}

/// One OHLCV bar with optional top-of-book (bars_<id>.parquet row).
#[derive(Debug, Clone)]
pub struct Bar {
    /// Bar **start** timestamp (UTC nanoseconds), strictly increasing.
    pub ts: i64,
    /// Open price (ticks).
    pub open: i64,
    /// High price (ticks).
    pub high: i64,
    /// Low price (ticks).
    pub low: i64,
    /// Close price (ticks).
    pub close: i64,
    /// Traded volume (lots).
    pub volume: i64,
    /// Best bid price (ticks; may equal close - 1 in synthetic data).
    pub best_bid: i64,
    /// Best ask price (ticks; may equal close + 1 in synthetic data).
    pub best_ask: i64,
    /// Best bid size (lots).
    pub bid_size: i64,
    /// Best ask size (lots).
    pub ask_size: i64,
}

/// Column-major bars for fast engine access (built from `Vec<Bar>`).
#[derive(Clone)]
pub struct Bars {
    /// Bar start timestamps (UTC ns).
    pub ts: Vec<i64>,
    /// Open prices (ticks).
    pub open: Vec<i64>,
    /// High prices (ticks).
    pub high: Vec<i64>,
    /// Low prices (ticks).
    pub low: Vec<i64>,
    /// Close prices (ticks).
    pub close: Vec<i64>,
    /// Volumes (lots).
    pub volume: Vec<i64>,
    /// Best bid prices (ticks).
    pub best_bid: Vec<i64>,
    /// Best ask prices (ticks).
    pub best_ask: Vec<i64>,
    /// Best bid sizes (lots).
    pub bid_size: Vec<i64>,
    /// Best ask sizes (lots).
    pub ask_size: Vec<i64>,
}

impl Bars {
    /// Builds column-major storage from row structs.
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

/// Risk limits — enforced OUTSIDE the policy action space (engine_spec E6).
#[derive(Debug, Clone, Deserialize)]
pub struct RiskCfg {
    /// Maximum exposure value of `|a| * v_max` mapping (minor units).
    pub v_max_minor: i64,
    /// Max |position value| / equity before clamping.
    pub max_leverage: f64,
    /// Absolute position cap in lots (0 = unlimited).
    pub max_position_lots: i64,
    /// Per-UTC-day equity loss before forced flattening (minor; 0 = off).
    pub daily_loss_limit_minor: i64,
    /// Peak-to-trough equity drawdown that terminates the episode (bp; 0 = off).
    pub max_drawdown_bp: i64,
}

/// Execution settings (§E4/E5).
#[derive(Debug, Clone, Deserialize)]
pub struct ExecCfg {
    /// Fill model level: "L0" | "L1" | "L2".
    pub fill_model: String,
    /// Fixed order latency in nanoseconds (overridden by randomization).
    #[serde(default)]
    pub latency_ns: i64,
    /// Base slippage in ticks.
    #[serde(default)]
    pub slippage_ticks: f64,
    /// Gaussian slippage noise std (ticks).
    #[serde(default)]
    pub slippage_noise_std: f64,
    /// Linear impact coefficient (qty / adv20 term).
    #[serde(default)]
    pub impact_lambda: f64,
    /// Probability of an adverse gap event per order.
    #[serde(default)]
    pub gap_prob: f64,
    /// Upper bound of gap size in ticks.
    #[serde(default)]
    pub gap_max_ticks: i64,
    /// Path to the ONNX execution model (L2 only); directory or file.
    #[serde(default)]
    pub exec_model_path: String,
    /// Order type: "market" (default) | "limit" (D2/v1.2).
    #[serde(default = "default_order_type")]
    pub order_type: String,
    /// Limit-price offset in ticks (buy: -offset, sell: +offset).
    #[serde(default)]
    pub limit_offset_ticks: i64,
    /// Max fill per bar as fraction of bar volume (0 < r <= 1).
    #[serde(default = "default_participation")]
    pub participation_rate: f64,
}

fn default_participation() -> f64 { 1.0 }

fn default_order_type() -> String { "market".to_string() }

/// Policy selection block of sim_config.toml.
#[derive(Debug, Clone, Deserialize)]
pub struct PolicyCfg {
    /// Policy kind: none | dummy_sine | dummy_chase | onnx | composite.
    #[serde(rename = "type")]
    pub kind: String,
    /// Path to the base ONNX policy bundle.
    #[serde(default)]
    pub path: String,
    /// Path to the risk-off ONNX policy bundle (composite only).
    #[serde(default)]
    pub path_risk_off: String,
    /// Drawdown (bp) above which composite switches to risk_off.
    #[serde(default)]
    pub switch_dd_bp: i64,
    /// Free-form parameters (e.g. dummy_sine period/amplitude).
    #[serde(default)]
    pub params: Option<toml::Value>,
}

/// Raw TOML shape of sim_config.toml (validated before conversion).
#[derive(Debug, Clone, Deserialize)]
pub struct SimConfigRaw {
    /// Schema version (must be 1).
    pub schema_version: i64,
    /// Input data location block.
    pub data: DataCfg,
    /// Episode setup block.
    pub episode: EpisodeCfg,
    /// Risk limits block.
    pub risk: RiskCfg,
    /// Execution block.
    pub execution: ExecCfg,
    /// Policy block.
    pub policy: PolicyCfg,
    /// Metrics block.
    pub metrics: MetricsCfg,
}

/// Data location block.
#[derive(Debug, Clone, Deserialize)]
pub struct DataCfg {
    /// Dataset directory (absolute, or relative to repo root).
    pub dir: String,
}

/// Episode setup block.
#[derive(Debug, Clone, Deserialize)]
pub struct EpisodeCfg {
    /// Starting cash (minor units).
    pub initial_cash_minor: i64,
    /// Instrument to simulate (default 1).
    #[serde(default = "default_instrument")]
    pub instrument_id: i32,
    /// Multi-asset instrument list (E14); empty = single-asset mode.
    #[serde(default)]
    pub instruments: Vec<i32>,
}

/// Default instrument id for sim configs.
fn default_instrument() -> i32 {
    1
}

/// Metrics block.
#[derive(Debug, Clone, Deserialize)]
pub struct MetricsCfg {
    /// Bars per year used to annualize the Sharpe estimate.
    pub bars_per_year: i64,
}

/// A single distribution declaration from randomization.toml.
#[derive(Debug, Clone, Deserialize)]
pub struct Dist {
    /// Distribution kind: uniform | uniform_int | choice.
    pub dist: String,
    /// Lower bound (uniform/uniform_int).
    #[serde(default)]
    pub low: Option<f64>,
    /// Upper bound (uniform/uniform_int).
    #[serde(default)]
    pub high: Option<f64>,
    /// Values (choice).
    #[serde(default)]
    pub values: Option<Vec<f64>>,
    /// Per-bar switch probability (choice).
    #[serde(default)]
    pub switch_prob: Option<f64>,
}

/// Randomization scenario table keyed by parameter name (§E9).
pub type RandScenarios = std::collections::BTreeMap<String, Dist>;

/// Domain randomization config (randomization.toml).
#[derive(Debug, Clone, Deserialize)]
pub struct Randomization {
    /// Schema version (must be 1).
    pub schema_version: i64,
    /// Scenario distributions; None means fixed execution parameters.
    pub scenarios: Option<RandScenarios>,
}

/// Resolved, validated simulation configuration.
pub struct SimConfig {
    /// Starting cash (minor units).
    pub initial_cash_minor: i64,
    /// Instrument to simulate.
    pub instrument_id: i32,
    /// Multi-asset instrument list (E14); empty = single-asset mode.
    pub instruments: Vec<i32>,
    /// Risk limits.
    pub risk: RiskCfg,
    /// Execution parameters.
    pub exec: ExecCfg,
    /// Policy selection.
    pub policy: PolicyCfg,
    /// Bars per year for Sharpe annualization.
    pub bars_per_year: i64,
    /// Dataset directory (absolute or repo-root relative).
    pub data_dir: String,
}

impl SimConfig {
    /// Converts the validated raw TOML into the resolved config.
    pub fn from_raw(raw: SimConfigRaw) -> SimConfig {
        SimConfig {
            initial_cash_minor: raw.episode.initial_cash_minor,
            instrument_id: raw.episode.instrument_id,
            instruments: raw.episode.instruments,
            risk: raw.risk,
            exec: raw.execution,
            policy: raw.policy,
            bars_per_year: raw.metrics.bars_per_year,
            data_dir: raw.data.dir,
        }
    }
}
