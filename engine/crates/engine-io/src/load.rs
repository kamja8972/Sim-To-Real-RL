//! Parquet readers per data_spec D1-D2 (schema + invariant validation).

use arrow::array::{Array, Int64Array, Int32Array, StringArray};
use engine_core::types::{Bar, Bars, Instrument};

/// Reads instruments.parquet from a dataset directory.
///
/// # Errors
/// Returns a message on I/O, schema, or empty-table failure.
pub fn load_instruments(data_dir: &std::path::Path) -> Result<Vec<Instrument>, String> {
    let path = data_dir.join("instruments.parquet");
    let file = std::fs::File::open(&path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("parquet builder {:?}: {}", path, e))?
        .build()
        .map_err(|e| format!("parquet read {:?}: {}", path, e))?;
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|e| format!("batch: {}", e))?;
        let id = batch.column_by_name("instrument_id").ok_or("col instrument_id")?
            .as_any().downcast_ref::<Int32Array>().ok_or("type instrument_id")?;
        let symbol = batch.column_by_name("symbol").ok_or("col symbol")?
            .as_any().downcast_ref::<StringArray>().ok_or("type symbol")?;
        let tick = batch.column_by_name("tick_size").ok_or("col tick_size")?
            .as_any().downcast_ref::<Int64Array>().ok_or("type tick_size")?;
        let lot = batch.column_by_name("lot_size").ok_or("col lot_size")?
            .as_any().downcast_ref::<Int64Array>().ok_or("type lot_size")?;
        let contract = batch.column_by_name("contract_size").ok_or("col contract_size")?
            .as_any().downcast_ref::<Int64Array>().ok_or("type contract_size")?;
        let fee = batch.column_by_name("fee_rate_bps").ok_or("col fee_rate_bps")?
            .as_any().downcast_ref::<Int32Array>().ok_or("type fee_rate_bps")?;
        for i in 0..batch.num_rows() {
            out.push(Instrument {
                instrument_id: id.value(i),
                symbol: symbol.value(i).to_string(),
                tick_size: tick.value(i),
                lot_size: lot.value(i),
                contract_size: contract.value(i),
                fee_rate_bps: fee.value(i),
            });
        }
    }
    if out.is_empty() {
        return Err("instruments empty".into());
    }
    Ok(out)
}

/// Reads bars_<id>.parquet and validates ordering/OHLC invariants.
///
/// # Errors
/// Returns a message on I/O, schema, or invariant failure.
pub fn load_bars(data_dir: &std::path::Path, instrument_id: i32) -> Result<Bars, String> {
    let path = data_dir.join(format!("bars_{}.parquet", instrument_id));
    let file = std::fs::File::open(&path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("parquet builder {:?}: {}", path, e))?
        .build()
        .map_err(|e| format!("parquet read {:?}: {}", path, e))?;
    let mut bars: Vec<Bar> = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|e| format!("batch: {}", e))?;
        let get_i64 = |name: &str| -> Result<&Int64Array, String> {
            batch.column_by_name(name)
                .ok_or_else(|| format!("col {}", name))?
                .as_any().downcast_ref::<Int64Array>()
                .ok_or_else(|| format!("type {}", name)).map(|a| a)
        };
        let ts = get_i64("ts")?;
        let open = get_i64("open")?;
        let high = get_i64("high")?;
        let low = get_i64("low")?;
        let close = get_i64("close")?;
        let volume = get_i64("volume")?;
        let best_bid = get_i64("best_bid")?;
        let best_ask = get_i64("best_ask")?;
        let bid_size = get_i64("bid_size")?;
        let ask_size = get_i64("ask_size")?;
        for i in 0..batch.num_rows() {
            bars.push(Bar {
                ts: ts.value(i), open: open.value(i), high: high.value(i),
                low: low.value(i), close: close.value(i), volume: volume.value(i),
                best_bid: best_bid.value(i), best_ask: best_ask.value(i),
                bid_size: bid_size.value(i), ask_size: ask_size.value(i),
            });
        }
    }
    // invariants: ts strictly increasing, low<=open,close<=high
    for w in bars.windows(2) {
        if w[0].ts >= w[1].ts {
            return Err("ts not strictly increasing".into());
        }
    }
    for (i, b) in bars.iter().enumerate() {
        if !(b.low <= b.open && b.open <= b.high && b.low <= b.close && b.close <= b.high) {
            return Err(format!("ohlc invariant violated at {}", i));
        }
    }
    Ok(Bars::from_bars(&bars))
}
