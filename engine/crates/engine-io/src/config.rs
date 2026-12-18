//! TOML config loading (data_spec D3).

use engine_core::types::{Randomization, SimConfig, SimConfigRaw};

/// Loads and validates a sim_config.toml into the resolved config.
///
/// # Errors
/// Returns a message on I/O, TOML parse, or schema-version failure.
pub fn load_sim_config(path: &std::path::Path) -> Result<SimConfig, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
    let parsed: SimConfigRaw = toml::from_str(&raw).map_err(|e| format!("toml {:?}: {}", path, e))?;
    if parsed.schema_version != 1 {
        return Err(format!("unsupported schema_version {}", parsed.schema_version));
    }
    Ok(SimConfig::from_raw(parsed))
}

/// Loads randomization.toml; returns None when the file does not exist.
///
/// # Errors
/// Returns a message on I/O, TOML parse, or schema-version failure.
pub fn load_randomization(path: &std::path::Path) -> Result<Option<Randomization>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
    let parsed: Randomization = toml::from_str(&raw).map_err(|e| format!("toml {:?}: {}", path, e))?;
    if parsed.schema_version != 1 {
        return Err(format!("unsupported schema_version {}", parsed.schema_version));
    }
    Ok(Some(parsed))
}
