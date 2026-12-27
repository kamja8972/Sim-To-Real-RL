# Data Specification (Data Spec) — v1.1 (D1~D5)

> The common file formats read identically by Python (pyarrow) and Rust (arrow-rs).
> `specs/schemas/*.schema.json` is the machine-verification standard; this document is
> the human-readable definition. Changes require a version bump + a migration note.
> [The Korean original (v1.1) is archived under `docs/ko/`.]

## D1. File layout

```
data/<dataset_name>/
├─ instruments.parquet      # contract info (1+ rows)
└─ bars_<instrument_id>.parquet   # time series (one file per instrument)
```

- Parquet, snappy compression; column order and types exactly as in the tables below.
  Extra columns forbidden.

## D2. Schema

**instruments**
| column | type | meaning |
|---|---|---|
| instrument_id | int32 | unique ID |
| symbol | utf8 | display only (e.g., "SIM/USD") |
| tick_size | int64 | minor-currency value of 1 tick (e.g., cent) |
| lot_size | int64 | asset quantity of 1 lot (units) |
| contract_size | int64 | contract multiplier of 1 unit (v1 sample = 1) |
| fee_rate_bps | int32 | fee (bps of notional) |

**bars_<id>**
| column | type | meaning |
|---|---|---|
| ts | int64 | bar **start** time (UTC ns), ascending, no duplicates |
| open | int64 | open (ticks) |
| high | int64 | high (ticks) |
| low | int64 | low (ticks) |
| close | int64 | close (ticks) |
| volume | int64 | volume (lots) |
| best_bid | int64 | best bid (ticks, nullable) |
| best_ask | int64 | best ask (ticks, nullable) |
| bid_size | int64 | nullable |
| ask_size | int64 | nullable |

- Invariants: low <= open,close <= high. ts gaps > 0. volume >= 0.
- **Unnamed-column ignore rule**: when reading parquet, columns with empty names
  (index-like columns some pyarrow versions restore from ARROW:schema metadata) are
  ignored and excluded from schema validation. Readers pass when the 10 named columns
  match. (v1.1)

**fills.csv / orders.csv**: see engine_spec §E11 (engine output formats).

## D3. Config files (TOML v1)

**sim_config.toml** — sections: data(dir), episode(initial_cash_minor), risk(v_max_minor, max_leverage,
max_position_lots, daily_loss_limit_minor, max_drawdown_bp), execution(fill_model, latency_ns,
slippage_ticks, slippage_noise_std, impact_lambda, gap_prob, gap_max_ticks), policy(type, path,
params...), metrics(bars_per_year). Every top-level TOML file requires `schema_version = 1`.

**randomization.toml** — distribution declarations under `[scenarios]`. Supported dists:
`uniform{low,high}`, `uniform_int{low,high}`, `choice{values[], switch_prob}`. Keys:
fee_multiplier, slippage_ticks, slippage_noise_std, impact_lambda, latency_ns, gap_prob,
gap_max_ticks, vol_regime_mult.

**policy manifest (models/<id>/manifest.json)** — `schema_version, policy_id, feature_list,
history_length, history_stride, normalization{mean[],std[]}, action_space{dim,min,max},
action_quantization{v_max_minor}, onnx{file, sha256}, framework, created_at`.

## D4. Sample datasets (generator: `qtresearch.dataio.generate`)

- `tiny`: 1 day, 390 bars (fast unit-test·parity checks), seed=1
- `standard`: 25 days, 9,750 bars (default simulation), seed=2
- `stress`: 200 days, 78,000 bars (performance bench), seed=3
- `gap`: 1 day, 390 bars, price level 150,000 ticks, **inter-bar open gap mode** (open = previous
  close × (1+g), g ∈ {+2%, +1%, -1%, -2%} with probability 0.2 each, remaining 0.2 = 0) — for
  validating cash-limit paths such as bankruptcy, seed=4

[v1.1 change] added the gap dataset (additive only; existing columns unchanged — minor bump).
- Price generation: GBM-based (fixed pseudocode at the bottom of this spec), single
  instrument_id=1, tick_size=1, lot_size=1, contract_size=1, fee_rate_bps=2. bid/ask = close ∓ 1 tick,
  size = 10×volume with a floor of 1.
- Generation is **deterministic**: same seed → same files (the generator also uses splitmix64,
  §E8 algorithm).

### Price generation pseudocode (fixed)
```
p0 = 1_500_000 ticks ($15,000 @ tick=1cent), state rng = SplitMix64(seed)
per bar i:
    regime = choice([0.6,1.0,1.6], switch_prob=0.02)   # starts at 1.0
    z = gauss()                                        # Box-Muller
    ret = (annual_drift/252/390) + vol_base×regime×z/sqrt(252×390)
    px = round(prev_px × exp(ret))                     # floor(x+0.5)
    volume = 100 + floor(400×|z2|)  (z2 = gaussian from the next 2 uniforms)
    open = previous close (first bar uses p0)
    high = max(open, px) + floor(3×u3×vol_noise) + 1
    low  = max(1, min(open, px) - floor(3×u4×vol_noise) - 1)
```
(The exact implementation is `research/src/qtresearch/dataio/generate.py` — when this document and
the code disagree, the code is wrong.)

## D5. Backward-compatibility rules

- Column additions are a minor bump; removals, type changes, or meaning changes are a major bump.
- Record migration notes at the end of this document.
