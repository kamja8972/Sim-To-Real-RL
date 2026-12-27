# Portfolio Runner (D3, v2 scope)

`qt-engine portfolio --plan portfolio.toml --out-dir reports/portfolio`

## portfolio.toml
```toml
schema_version = 1

[[sleeve]]
config = "configs/sim_l0_standard.toml"   # single-asset sim config
policy = "models/ppo_v1"                  # ONNX bundle (falls back to the config policy)
seed = 42
episodes = 1000
weight = 0.5                              # aggregation weight (sum 1.0 recommended)

[[sleeve]]
config = "configs/sim_l1_rand_tiny.toml"
seed = 43
episodes = 1000
weight = 0.5
```

## Behavior
- Run each sleeve as an independent Monte Carlo (reusing run_monte_carlo) →
  episodes.parquet + summary
- Aggregation: weighted return, weighted Sharpe, combined survival rate, cross-sleeve
  return correlation (over the common seed range)
- Output: reports/portfolio/portfolio.md + sleeves/<i>/episodes.parquet

## Limitations (v2 scope)
- A layer composing the single-asset engine per sleeve. Cross-asset fills (shared
  cash·margin) are not supported — use the E14 multi-asset engine for that.
- Correlation is approximated as the return correlation across identical seed sequences.
