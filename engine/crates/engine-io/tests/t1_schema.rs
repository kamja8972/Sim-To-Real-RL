//! T1 schema parity: Rust (arrow-rs) must parse data/tiny identically to the
//! Python/pyarrow fingerprint committed at specs/parity/schema_fingerprint.json.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3).unwrap().to_path_buf()
}

#[test]
fn t1_rust_parses_same_as_python_fingerprint() {
    let root = repo_root();
    let fp_path = root.join("specs").join("parity").join("schema_fingerprint.json");
    let fp: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&fp_path).expect("fingerprint file"))
        .expect("fingerprint json");

    let bars = engine_io::load::load_bars(&root.join("data").join("tiny"), 1).expect("load bars");
    assert_eq!(bars.ts.len(), fp["rows"].as_u64().unwrap() as usize, "row count");

    let expected_cols = fp["columns"].as_object().unwrap();
    assert_eq!(expected_cols.len(), 10, "column count");
    // FNV-1a over i64 values as u64 — protocol documented in schema_fingerprint.py
    let fnv1a = |vals: &[i64]| -> u64 {
        let mut h: u64 = 14695981039346656037;
        for &v in vals {
            h ^= v as u64;
            h = h.wrapping_mul(1099511628211);
        }
        h
    };
    for (name, meta) in expected_cols {
        let vals: &[i64] = match name.as_str() {
            "ts" => &bars.ts,
            "open" => &bars.open,
            "high" => &bars.high,
            "low" => &bars.low,
            "close" => &bars.close,
            "volume" => &bars.volume,
            "best_bid" => &bars.best_bid,
            "best_ask" => &bars.best_ask,
            "bid_size" => &bars.bid_size,
            "ask_size" => &bars.ask_size,
            other => panic!("unhandled column {}", other),
        };
        let expected_hash: u64 = meta["hash"].as_str().expect("hash string")
            .parse().expect("u64 hash");
        assert_eq!(fnv1a(vals), expected_hash, "column hash mismatch: {}", name);
        // dtype must be integer family in both languages
        assert!(meta["dtype"].as_str().unwrap().contains("int"), "dtype {}", name);
    }

    // first/last row exact match
    let first = fp["first_row"].as_object().unwrap();
    assert_eq!(bars.ts[0], first["ts"].as_i64().unwrap());
    assert_eq!(bars.open[0], first["open"].as_i64().unwrap());
    assert_eq!(bars.close[0], first["close"].as_i64().unwrap());
    let last = fp["last_row"].as_object().unwrap();
    assert_eq!(bars.ts[bars.ts.len() - 1], last["ts"].as_i64().unwrap());
    assert_eq!(bars.close[bars.close.len() - 1], last["close"].as_i64().unwrap());
}
