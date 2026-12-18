//! Output writers matching engine_spec E11 formats.

use engine_core::engine::EpisodeResult;
use std::io::Write;

/// Writes the `write_trades_csv` artifact (engine_spec E11) — Python-format compatible.
///
/// # Errors
/// Returns a message on file I/O failure.
pub fn write_trades_csv(path: &std::path::Path, res: &EpisodeResult) -> Result<(), String> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    writeln!(f, "order_id,ts_send,ts_fill,side,qty_requested,qty_filled,px_requested,px_filled,fee,liquidity")
        .map_err(|e| e.to_string())?;
    for t in &res.trades {
        writeln!(f, "{},{},{},{},{},{},{},{},{},{}",
            t.order_id, t.ts_send, t.ts_fill, t.side, t.qty_requested, t.qty_filled,
            t.px_requested, t.px_filled, t.fee, t.liquidity).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Writes the `write_orders_csv` artifact (engine_spec E11) — Python-format compatible.
///
/// # Errors
/// Returns a message on file I/O failure.
pub fn write_orders_csv(path: &std::path::Path, res: &EpisodeResult) -> Result<(), String> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    writeln!(f, "order_id,ts_send,side,qty_requested,px_requested,status,reason")
        .map_err(|e| e.to_string())?;
    for o in &res.orders {
        writeln!(f, "{},{},{},{},{},{},{}",
            o.order_id, o.ts_send, o.side, o.qty_requested, o.px_requested, o.status, o.reason)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Writes the `write_summary_json` artifact (engine_spec E11) — Python-format compatible.
///
/// # Errors
/// Returns a message on file I/O failure.
pub fn write_summary_json(path: &std::path::Path, res: &EpisodeResult) -> Result<(), String> {
    let s = serde_json::to_string_pretty(&res.summary).map_err(|e| e.to_string())?;
    std::fs::write(path, s).map_err(|e| e.to_string())
}

/// Writes the `write_equity_csv` artifact (engine_spec E11) — Python-format compatible.
///
/// # Errors
/// Returns a message on file I/O failure.
pub fn write_equity_csv(path: &std::path::Path, res: &EpisodeResult) -> Result<(), String> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    writeln!(f, "ts,equity_minor").map_err(|e| e.to_string())?;
    for (ts, eq) in &res.equity {
        writeln!(f, "{},{}", ts, eq).map_err(|e| e.to_string())?;
    }
    Ok(())
}
