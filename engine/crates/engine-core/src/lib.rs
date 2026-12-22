//! engine-core: deterministic trading engine (parity ground truth).
//!
//! All public items are part of the parity contract with the Python reference
//! engine; documentation is enforced with `#![deny(missing_docs)]`.
#![deny(missing_docs)]

/// Deterministic trading engine state machine and policies (§E3-E11).
pub mod engine;
/// Multi-asset engine: N instruments in one shared account (E14, v1.3).
pub mod engine_multi;
/// Spec RNG: splitmix64 stream + Box-Muller (§E8).
pub mod rng;
/// Config and data row types (data_spec D2/D3).
pub mod types;
