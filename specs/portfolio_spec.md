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
- Each sleeve is detected as multi-asset (E14) when its config declares
  `instruments` — multi sleeves run the shared-account Monte Carlo
  (run_monte_carlo_multi) and write a per-asset breakdown (assets.json +
  a per-asset section in the sleeve report). Single sleeves run run_monte_carlo.
- Aggregation: weighted return, weighted Sharpe, combined survival rate, cross-sleeve
  return correlation (over the common seed range) — account-level summaries for both modes.
- The plan policy override (an ONNX bundle) applies to single-asset sleeves only;
  multi sleeves use their config policy (e.g., hrl-multi).
- Output: reports/portfolio/portfolio.md (with a per-sleeve mode column) +
  sleeves/<i>/episodes.parquet (+ assets.json for multi sleeves).

## Limitations (v2 scope)
- Each sleeve is an independent account: a single-asset MC or one E14 multi-asset
  account. Cross-SLEEVE shared accounts remain unsupported (sleeves never share
  cash·margin with each other).
- Correlation is approximated as the return correlation across identical seed sequences.
- Correlation uses account-level returns only (per-asset correlations are not aggregated).

Change history: v1.5.1 (2026-12-27) multi-asset (E14) sleeves documented (English
canonical version; multi-sleeve support in run_portfolio).
