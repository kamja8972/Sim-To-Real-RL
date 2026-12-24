//! Episode output records: orders, trades, summary, result (§E11/E7).

/// One order record with final status and RNG draw results (§E11 orders.csv row).
#[derive(Debug, Clone)]
pub struct Order {
    /// Monotonic order id (1-based, per episode).
    pub order_id: i64,
    /// Send timestamp: send-bar start + bar_duration - 1.
    pub ts_send: i64,
    /// Index of the bar that created the order.
    pub send_bar: usize,
    /// "buy" | "sell".
    pub side: String,
    /// Requested quantity (lots).
    pub qty_requested: i64,
    /// Send-bar close price (ticks) — recorded as requested price.
    pub px_requested: i64,
    /// pending | filled | cancelled | risk_rejected.
    pub status: String,
    /// Machine reason: replaced | risk_clamped | cash_clamped | zero_after_clamp | beyond_data | episode_end | "".
    pub reason: String,
    /// Fill timestamp (ts_send + latency).
    pub ts_fill: i64,
    /// Filled quantity (lots; v1 = qty_requested).
    pub qty_filled: i64,
    /// Fill price (ticks).
    pub px_filled: i64,
    /// Commission charged (minor units).
    pub fee: i64,
    /// Intended target position when the order was created (keep-pending rule).
    pub intended_q_star: i64,
    /// Next bar index to scan for fills (partial fills, D2).
    pub last_scan_bar: usize,
    /// Drawn latency (nanoseconds).
    pub latency_ns: i64,
    /// Drawn adverse gap (ticks; 0 when not triggered).
    pub gap_ticks: i64,
    /// Drawn standard-normal slippage noise.
    pub slip_noise_z: f64,
    /// Whether the one-time per-order RNG draws have been consumed (§E8).
    pub draws_done: bool,
}

/// One executed fill (§E11 trades.csv row).
#[derive(Debug, Clone)]
pub struct Trade {
    /// Originating order id.
    pub order_id: i64,
    /// Order send timestamp.
    pub ts_send: i64,
    /// Fill timestamp.
    pub ts_fill: i64,
    /// "buy" | "sell".
    pub side: String,
    /// Requested quantity (lots).
    pub qty_requested: i64,
    /// Filled quantity (lots).
    pub qty_filled: i64,
    /// Requested price (send-bar close, ticks).
    pub px_requested: i64,
    /// Fill price (ticks).
    pub px_filled: i64,
    /// Commission (minor units).
    pub fee: i64,
    /// Liquidity flag (v1: always "taker").
    pub liquidity: String,
}

/// Episode-level metrics (§E7/E9) — serialized to summary.json.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Summary {
    /// Final equity minus initial cash (minor units).
    pub pnl_minor: i64,
    /// PnL as basis points of initial cash.
    pub return_bp: f64,
    /// Max peak-to-trough drawdown (bp).
    pub max_drawdown_bp: f64,
    /// Number of fills.
    pub n_trades: usize,
    /// Sum of |qty_filled| (lots).
    pub turnover_lots: i64,
    /// Sum of fees (minor units).
    pub fees_minor: i64,
    /// True iff terminated_reason == "end_of_data".
    pub survived: bool,
    /// end_of_data | bankruptcy | max_drawdown.
    pub terminated_reason: String,
    /// Annualized Sharpe estimate over per-bar equity returns.
    pub sharpe_est: f64,
    /// Median order latency (ns).
    pub latency_p50_ns: f64,
    /// 95th percentile order latency (ns).
    pub latency_p95_ns: f64,
    /// Base seed used for this episode.
    pub seed: u64,
    /// Episode id.
    pub episode_id: i64,
    /// Number of bars processed (equity marks).
    pub n_bars: usize,
    /// Total order records (including rejected/cancelled).
    pub n_orders: usize,
    /// Orders rejected by the risk layer.
    pub n_rejected: usize,
    /// Orders clamped by risk/cash rules.
    pub n_risk_clamped: usize,
}

/// Full episode output: summary, trades, orders, and the per-bar equity curve.
pub struct EpisodeResult {
    /// Episode-level metrics (§E7).
    pub summary: Summary,
    /// Fill records (§E11 trades.csv order).
    pub trades: Vec<Trade>,
    /// Order records with final status (§E11 orders.csv order).
    pub orders: Vec<Order>,
    /// (bar ts, marked equity) per processed bar.
    pub equity: Vec<(i64, i64)>,
}
