//! engine-io: parquet data loading, TOML configs, output writers, golden-case parity.
#![deny(missing_docs)]

/// TOML config loading (data_spec D3).
pub mod config;
/// Golden-case parity harness (T2).
pub mod golden;
/// Parquet readers (data_spec D1-D2).
pub mod load;
/// Output writers matching engine_spec E11.
pub mod output;
