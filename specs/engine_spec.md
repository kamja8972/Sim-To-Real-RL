# Trading Engine Specification (Engine Spec) — spec v1.5.1 (E1~E16)

> This document is the contract shared by the Python reference engine
> (`research/qtresearch/engine_ref`) and the Rust engine (`engine/`). It is the
> single source of truth; both implementations must follow these rules 100%.
> Rule changes require a version bump + a change-history entry. [History at the
> end of this document. The Korean original (v1.5) is archived under `docs/ko/`.]

## E1. Episode

- An episode is fully determined by (bars data, sim_config, scenario parameters, seed, policy).
- Episodes are independent; they share no global state.
- Episode seed: `seed_ep = splitmix64_mix(base_seed XOR episode_id)`
  - `splitmix64_mix(x)` = one splitmix64 round, whose result initializes the stream (§E8).
- With no policy (`policy.type = "none"`), the action is always 0 → no orders (baseline).

## E2. Data and units

- bars: `ts(i64, bar **start** time, UTC ns)`, `open/high/low/close(i64 ticks)`, `volume(i64 lots)`.
- Price math is always integer ticks. Cash/PnL is always integer minor units (e.g., USD cent).
- Conversion: `value_per_lot_minor(px) = px_tick × tick_size × lot_size × contract_size`
  (`tick_size`, `lot_size`, `contract_size` come from instruments.parquet).
- Rounding: **half-away-from-zero** unless stated otherwise. For a float `x`, positive rounding is
  `floor(x + 0.5)`, negative is `ceil(x - 0.5)` (sign-symmetric).

## E3. Event loop (per bar, fixed order)

For bar `t`, perform the following steps **exactly** (fills precede new orders):

1. **Data settle**: read bar t prices. Information after bar t is forbidden in every step (no look-ahead).
2. **Fill processing (§E5)**: orders queued on previous bars fill in the current bar. An order's
   one-time draws (latency·gap·z) happen at **first processing time (current bar, §E8)**. If the fill
   bar has not arrived yet, keep the order pending. Update the ledger (cash·position). The vol-regime
   switch draw (when configured) runs once per bar immediately before this step.
3. **Observation**: build features in the manifest `feature_list` order against the post-fill ledger
   and update the history buffer.
4. **Policy inference**: continuous action `a_t ∈ [-1,1]`. For composite policies apply the §E10
   switching rule first.
5. **Action quantization (§E4)** → target quantity `q*`; if `Δq = q* - q_t ≠ 0`, create one market
   order. `ts_send = ts_t + bar_duration_ns - 1` (last nanosecond of bar t). `bar_duration_ns` is the
   minimum adjacent gap in the bars data. **At most one pending order at a time**: when a new order
   fires, existing pending orders are cancelled (reason `replaced`). However, if a pending order's
   intended target (`intended_q_star`) equals the current `q*`, keep the pending order instead of
   creating a new one (keep working order). A forced liquidation order takes precedence over this
   rule and cancels pending orders as `replaced`. Pending orders record `intended_q_star`.
6. **Risk layer (§E6)**: order checks, rejection, forced reduction. Reaching the daily-loss limit
   triggers a forced liquidation order.
7. **Metrics/termination check (§E7)**: record equity, check bankruptcy/max drawdown, decide
   episode termination.

## E4. Action quantization

- Target notional: `V* = a_t × V_max` (minor). `V_max` = sim_config.risk.v_max_minor.
- Target quantity: `q* = trunc_toward_zero(V* / value_per_lot_minor(close_t))`
  - `value_per_lot_minor(close_t)` uses the **bar t close**. If the denominator is 0, q* = 0.
- `Δq = q* - q_t`. If `Δq ≠ 0`, one order (`qty_requested = |Δq|`, `side = sign(Δq)`).
- No partial fills in v1: assume full execution. (Extended by §E13.)

## E5. Fill model (plugin, 3 levels)

Fill bar decision (common): `ts_fill = ts_send + L`. fill_bar = first bar j with `ts_j >= ts_fill`.
(ts is the bar start time, so L=0 means fill_bar = t+1). If `ts_fill > end of last bar`, cancel as unfilled.

Fill price base = **open of the fill_bar** (ticks).

- **L0 immediate**: `slip_raw = slip_ticks + gap_ticks + z × noise_std × vol_mult` (§E8 z·gap, §E9 vol_mult)
  `slip_ticks_fill = max(0, floor(slip_raw + 0.5))`
  `px_fill = base + slip_ticks_fill (buy)`, `base - slip_ticks_fill (sell)`
- **L1 linear impact**: `adv = mean(volume[t-19 .. t])` (20 bars including the order bar t; average of
  the available part when data is short).
  `slip_raw = slip_ticks + gap_ticks + impact_lambda × (qty_lots / adv) + z × noise_std × vol_mult`
  (imp=0 if adv ≤ 0). Otherwise same as L0.
- **L2 learned model**: an ONNX execution model predicts `slip_ticks_fill`. Feature vector (f32, 8
  values, relative to fill bar j, fixed order) — port of the paper's actuator model:
  `f0 = qty / adv20` (adv20 = mean(volume[t-19..t]), 0 if 0),
  `f1 = ln(1 + qty)`, `f2 = ln(close_j / close_{j-5})` (0 if j-5 < 0 or non-positive),
  `f3 = ln(close_j / close_{j-20})` (same rule),
  `f4 = mean(volume[j-4..j]) / mean(volume[j-19..j])` (0 if denominator 0),
  `f5 = (best_ask - best_bid) / close_j × 10000` (0 if ba <= bb or close <= 0),
  `f6 = vol_mult` (current scenario vol regime value, 1.0 if unused),
  `f7 = slip_ticks` (current scenario slip_ticks, sim_config value if unused).
  Compute in f64 then cast to f32. For model output pred(f32):
  `slip_ticks_fill = max(0, floor(pred + 0.5))`. No `noise/gap` applied.
  The f64 operation order of the features must match the formulas above exactly (both implementations).
  `exec_model_path` convention: if a directory, load `<path>/exec_model.onnx`; if a file, load as-is.

Fee: `fee = floor(fee_rate_bps × fee_mult × |notional| / 10000 + 0.5)` (minor, unsigned),
`notional = px_fill_tick × tick_size × lot_size × contract_size × qty_filled`.
Exactly: `fee = floor(fee_rate_bps × fee_mult × (px_fill_tick × tick_size × lot_size × contract_size) × qty / 10000 + 0.5)`.
Applied at fill time: deducted from the fill bar's cash.

Ledger update (on fill): `cash -= sign(qty_filled) × qty_filled × (px_fill_tick × tick_size × lot_size × contract_size)`,
`cash -= fee`, `position += sign(qty_filled) × qty_filled`.

## E6. Risk layer (outside the policy, enforced)

Check time: immediately after order creation (on the quantized `q*`). Equity used:
`equity_t = cash + position × value_per_lot(close_t)` — the ledger **before** this bar's (step 6) fills.

1. **Max leverage**: if `|q* × value_per_lot_minor(close_t)| > max_leverage × equity_t`, truncate `q*`
   to the maximum within the limit (trunc toward zero) and record `risk_event = "clamped"`. If
   `equity_t <= 0` even after truncation, reject the order (`"rejected_no_equity"`).
2. **Max position**: if `max_position_lots > 0` and `|q*| > max_position_lots`, truncate.
3. **Cash sufficiency (no margin loans, v1)**: for buys (`dq > 0`),
   `available_cash = cash - Σ(pending buy orders' qty_requested × value_per_lot(px_requested))`,
   `affordable = trunc_toward_zero(available_cash / vpl_t)`; if `dq > affordable`,
   `dq = max(0, affordable)` (reason `cash_clamped`). Sells are not truncated. Under the §E3-5
   replace rule there is at most 1 pending order, so the reservation is at most 1. Fees are excluded
   from the truncation calculation (v1 approximation). If `cash < 0` after fills due to fill-price
   movement, the §E7 bankruptcy termination applies as-is.
3. **Daily loss limit**: at bar end (§E3-7), if `equity_t - equity_day_start < -daily_loss_limit_minor`,
   set the `flat_for_day = true` flag. From the next bar while the flag is on: (a) no new target
   orders — the action is ignored (observation·inference still run, but no order is created), (b) if
   `position != 0`, fire one liquidation order (`qty = |position|`, opposite side). The flag clears
   at the **start of the next day** (UTC date change). `equity_day_start` is the equity at the end of
   each UTC day's first bar.

## E7. Termination and metrics

Checked in bar step 7, in the following order (on the equity after fills·fees):

1. `cash < 0` → terminate, `terminated_reason = "bankruptcy"`.
2. `equity < peak_equity × (1 - max_drawdown_bp / 10000)` → terminate, `"max_drawdown"`.
   `peak_equity` starts at the episode's initial cash and updates every bar (after fills).
3. Last bar processed → normal termination, `"end_of_data"`.

At termination, unfilled orders are cancelled (recorded: `cancelled`).

**Episode summary metrics (§E7)**:
- `pnl_minor = equity_final - initial_cash`
- `return_bp = pnl / initial_cash × 10000` (f64)
- `max_drawdown_bp = max(peak-to-trough) / peak × 10000` (f64, over the whole bar series)
- `n_trades = number of fills`, `turnover_lots = Σ|qty_filled|`, `fees_minor = Σ fee`
- `survived = (terminated_reason == "end_of_data")`
- `sharpe_est`: bar returns `r_i = (eq_i - eq_{i-1}) / eq_{i-1}` (r_i = 0 if eq_{i-1} <= 0).
  `sharpe = mean(r) / std(r) × sqrt(bars_per_year)` (0 if std=0; sample std, n-1 denominator).
- `latency_p50_ns / p95_ns`: percentiles of (ts_fill - ts_send) over fills. 0 if none.
  Percentiles use **linear interpolation (not nearest-rank)**: `p = (n-1) × q`, floor/ceil interpolation.

## E8. RNG specification (parity core)

- splitmix64, single round:
  `state += 0x9E3779B97F4A7C15 (mod 2^64); z = state;`
  `z = (z ^ (z >> 30)) × 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) × 0x94D049BB133111EB;`
  `return z ^ (z >> 31)` (all multiplications mod 2^64, logical shifts)
- Uniform `u = (next_u64 >> 11) × 2^-53` ∈ [0, 1).
- Gaussian: Box-Muller, **consume 2 uniforms, return only z1**:
  `u1 = max(u, 2^-53)`, `z = sqrt(-2 ln u1) × cos(2π u2)`.
- Uniform real range: `low + u × (high - low)`. Uniform integer `[lo, hi]`: `lo + floor(u × (hi - lo + 1))`, hi clamped.
- **Consumption order (fixed)**:
  - Episode start: [fee_mult, slip_ticks, slippage_noise_std, impact_lambda, gap_prob, gap_max_ticks,
    vol_regime initial index] — consumed in **this fixed order**, not the randomization_config key order.
    (Missing keys skip their draw — no consumption without randomization)
  - Every bar (immediately before step 2 fills): if `u < vol_switch_prob`, re-draw the vol regime
    (uniform integer over values). vol_switch_prob = randomization_config.vol_regime_mult's switch_prob.
  - Per pending order (first processing time, step 2): [latency(u), gap_u, gap_size(conditional), z(2 uniforms)] — in order.
    - latency: uniform_int(low, high) (ns)
    - gap_u: uniform [0,1). If `gap_u < gap_prob`, additionally draw gap_size = uniform_int(1, gap_max_ticks).
    - z: always 2 uniform draws (Box-Muller) regardless of gap. Used by L0/L1 only.
- Determinism: same seed + same spec version → identical stream. Conditional branches keep the stream
  aligned as long as both sides implement the same logic.

## E9. Scenario parameter resolution

- With randomization_config: at episode start, draw in §E8 order to replace the execution parameters.
- Without: use the fixed values in sim_config.execution (no stream consumption).
- `vol_mult` is the vol_regime value; gap uses the draws above; fee_mult feeds the fee calculation.

## E10. Policy composition (maps to the paper's skill decomposition)

- `policy.type = "composite"`: two policy bundles, `base` and `risk_off`, plus a switching rule (TOML).
- Switching rule (v1): `dd_bp > switch_dd_bp → risk_off active, else base active`. No hysteresis (v1).
- Training the two sub-policies with overlapping observation distributions is the responsibility of
  the research guidelines (§R4).

## E11. Output file formats

- `trades.csv` (fill list), header order:
  `order_id,ts_send,ts_fill,side,qty_requested,qty_filled,px_requested,px_filled,fee,liquidity`
  - side ∈ {buy,sell}, liquidity ∈ {taker} (v1 market orders only). px_requested = the close of the bar
    that fired the order.
  - **One record per fill event (including partial fills)**: an order filling across several bars emits
    one record per bar. qty_requested/qty_filled/fee are that event's values. ts_fill uses the same
    formula as the order ts_fill (market: `ts_send + latency_ns`, limit: `ts[j] + bar_dur - 1`).
    Unfilled orders have no records. `n_trades` = total records (consistent with the §E7 summary).
- `summary.json`: all §E7 metrics + `seed, episode_id, terminated_reason, n_bars, n_orders, n_rejected, n_risk_clamped`.
- Orders log (debug): `orders.csv`: `order_id,ts_send,side,qty_requested,px_requested,status(filled|cancelled|risk_rejected),reason`

## E12. Numerical reproduction rules

- All f64 arithmetic is standard IEEE754 double. f32 only inside ONNX inference.
- Multiply/divide order must follow the formulas above. No re-association.
- Statistics (mean/std) accumulate in f64 then take the square root. std is the sample standard
  deviation (n-1).

## E13. Order type extensions (v1.2 — D2)

Added fields in sim_config.execution:
- `order_type = "market" | "limit"` (default market)
- `limit_offset_ticks` (default 0): limit offset. Buy limit = px_requested - offset, sell limit =
  px_requested + offset (offset >= 0 means a more favorable price).
- `participation_rate` (default 1.0, 0 < r <= 1): max fill per bar = floor(r × volume[bar]).

### E13.1 Market order (existing behavior preserved)
Same as E5, except with participation_rate < 1 the per-bar fill quantity is capped as above and the
remainder stays as a **GTC pending order**, filling on later bars under the same rules.

### E13.2 Limit order
- Limit price: buy `px_requested - offset`, sell `px_requested + offset` (ticks).
- Fill condition (on fill-check bar j): buy `low[j] <= limit_px`, sell `high[j] >= limit_px`.
- Fill price = limit price (price guaranteed; no slippage·gap·noise).
- Per-bar fill quantity = same cap as E13.1. Waits on bars that do not meet the condition.
- Draws: latency only (§E8 per-order [latency] — gap_u/z are NOT consumed for limit orders).
- No expiry (GTC, cancelled at episode end).

### E13.3 Pending order queue
- Multiple pending orders are allowed (partial-fill remainders + new orders). FIFO processing.
- The §E3-5 replace rule holds: when a new order fires, only existing pendings with the **same
  intended_q_star** are kept; all others are cancelled as `replaced`. A forced liquidation cancels all
  pendings as `replaced`.
- A partially filled order does NOT update intended_q_star to the remainder (keeps the original target).
- The risk layer's cash clamp applies only at new-order creation time (no re-check of remainders —
  v1.2 approximation).

## E14. Multi-asset engine (v1.3 — Phase 4c-1)

A mode where N assets trade in **one account** (shared cash·margin). Separate from the single-asset
path (§E1~E13); **a N=1 multi run must exactly match single mode** (enforced by tests).

### E14.1 Config·data
- `[episode] instruments = [1, 2, ...]` (new, optional): presence enables multi mode. Absence keeps
  the existing `instrument_id` single mode.
- Data: one `data/<dir>/bars_<instrument_id>.parquet` per asset + `instruments.parquet` (N rows).
- **Time grid invariant**: every asset's `ts` array must be identical (error on violation). Same bar count n.

### E14.2 Ledger and orders
- Shared: `cash` (minor), account equity, the day flag (`flat_for_day`), the order id counter.
- Per asset: `position_i` (lots), at most 1 pending order (the §E3-5 replace rule applied per asset,
  `intended_q_star` per asset).
- Order firing and fills are processed in **ascending asset index** order.

### E14.3 Event loop (multi extension of §E3, fixed order)
1. Data settle (all assets).
2. vol_switch draw (§E8, when randomized) — once per bar, before fills.
3. Fills: apply §E3-2·E5·E13 in asset index order. Order one-time draws (latency·gap·z) are consumed
   in **(bar, asset index, FIFO)** order. The L2 exec model is unsupported in v1.3 (L0/L1 only).
4. Policy: vector action `a_i ∈ [-1,1]^N` (e.g., `dummy_sine_multi`: `a_i = amplitude × sin(2π·t/period + i·π/N)`).
5. Quantization·order creation: asset index order. `V*_i = a_i × v_max_minor`,
   `q*_i = trunc_toward_zero(V*_i / vpl_i(close_i))` (vpl_i = vpl of asset i at close_i).
6. Risk (shared margin): per order, in asset index order —
   - Account equity `equity_t = cash + Σ_j q_j × vpl_j(close_j)` (before fills; q_j = current position).
     If `equity_t <= 0`, reject (`"rejected_no_equity"`).
   - **Leverage (account total)**: assets j<i already processed this bar use their risk-adjusted final
     target `q̄_j`, unprocessed assets j>i use the current position `q_j`, such that
     `Σ_{j<i} |q̄_j × vpl_j| + |q_target_i × vpl_i| + Σ_{j>i} |q_j × vpl_j| ≤ max_leverage × equity_t`;
     truncate `q_target_i` toward 0. With N=1 this equals §E6-1.
   - Max position: same as §E6-2 per asset.
   - Cash sufficiency: buy reservation = sum of pending BUY orders across **all assets** (including
     orders created earlier this bar, accumulated in asset index order).
   - Rejection (`risk_rejected`) and truncation (`risk_clamped`/`cash_clamped`) counters sum across assets.
7. Metrics·termination (account level): `equity = cash + Σ_i q_i × vpl_i`. Bankruptcy (cash<0), max
   drawdown, daily loss; `flat_for_day` is an **account-wide** flag — when on, new orders are forbidden
   for all assets and liquidation orders fire for assets with positions. Cleared on UTC date change.
   The §E7 metrics' n_trades/turnover/fees sum across all assets.

### E14.4 Output
- Multi-mode trades/orders CSVs prepend an `instrument_id` column as the **first column**:
  - trades: `instrument_id,order_id,ts_send,ts_fill,side,qty_requested,qty_filled,px_requested,px_filled,fee,liquidity`
  - orders: `instrument_id,order_id,ts_send,side,qty_requested,px_requested,status,reason`
- summary/equity use the same schema as account-level single mode.
- **Single-mode output is byte-identical to v1.2** (existing golden files kept).

## E15. Hierarchical policy — skill router (v1.4)

A hierarchy where the upper policy looks at **regime features** and selects one of K deterministic
sub-skills. The upper policy is trained with SB3 PPO (Discrete) and only the router
(router.onnx, logits) is deployed.
**Rust mirror verified**: `engine-ort/src/hrl.rs` + golden case14 (2026-12-19, A1).

### E15.1 Sub-skills (deterministic; a fresh instance = option-reset semantics)
- `sine`: `a = amplitude × sin(2π·t/period)` (default period=200, amplitude=0.6; internal counter)
- `chase`: `a = tanh((ref − close) / (0.01 × ref))`, ref = the episode's first close (mean reversion)
- `flat`: `a = 0`
- On every skill selection, activate a **fresh instance** of the selected skill.

### E15.2 Regime features (7-dim, fixed order — reuses envs.compute_features)
`[log_ret_1, log_ret_5, log_ret_20, vol_20, pos_frac, unreal_bp, dd_norm]`
- The first 6 come from the §E3.3 observation (same formulas as `envs.sim_env.compute_features`)
- `dd_norm = dd_now_bp / 1000`

### E15.3 Upper policy (router)
- **Decision interval**: run the router every `decision_interval` bars (default 20, t % interval == 0):
  regime features → router.onnx → select the skill by **argmax(logits)**. On other bars the active
  skill generates the action. Router input [batch, 7], output logits [batch, K] (dynamic batch).
- Training: SB3 PPO (MlpPolicy, Discrete(K)), `UpperLevelEnv` — wraps engine episodes at
  `decision_interval` bar granularity; reward = interval Δequity(bp)/100 − 0.01×Σ|dq|; termination =
  bankruptcy/max drawdown (terminated) or end of data (truncated).

### E15.4 Deployment format (models/<hrl_dir>/)
- `router.onnx`: regime features(7) → logits(K)
- `manifest.json`: `{skills: [names...], decision_interval, feature_list, router: {file, sha256}}`
- Evaluation: policy.type = "hrl", policy.path = the router directory.

## E16. Multi-asset hierarchical policy (v1.5)

E14 (multi-asset engine) combined with the E15 skill router. **One shared router** serves N assets;
each asset routes independently on its own regime features.
**Rust mirror verified**: `engine-ort/src/hrl_multi.rs` + golden case15 (2026-12-19).

### E16.1 Shared router (deployment)
- One router: regime features(7) → logits(K) — all assets share the same weights.
- Every `decision_interval` bars (default 20, t % interval == 0): batch each asset's regime vector
  into one (N, 7) inference → **row-wise argmax** selects the per-asset skill.
- Asset i's regime vector = the E15.2 formula applied to asset i:
  `compute_features(bars_i, t, positions[i], vpl_i, equity(account), initial_cash, prev_a[i])`
  + `dd_norm = account dd_now_bp / 1000` (the drawdown is shared at account level).
- On every skill selection, activate a **fresh instance** of the selected skill per asset (option
  reset, same as E15.1).
- Actions go to the MultiAssetRunner as `a_vec` (asset index order, E14.3).

### E16.2 Upper policy training (UpperLevelEnvMulti)
- Observation = the **mean** of the per-asset regime vectors (7-dim — same layout as E15).
- Action = Discrete(K): apply the chosen skill to **all assets** for `decision_interval` bars
  (the router learns regime→skill quality from the account-level reward; deployment routes each
  asset independently).
- Reward = interval Δequity(bp)/100 − 0.01×|Σ_i dq_i| (account level); termination = account
  bankruptcy/max drawdown (terminated) or end of data (truncated).

### E16.3 Deployment format (models/<hrl_multi_dir>/)
- Same schema as E15.4 + `"type": "hrl-multi"`.
- Evaluation: policy.type = "hrl-multi", policy.path = the router directory (requires multi-instrument
  config).

### E16.4 N=1 equivalence (contract)
- With the same router, a single hrl (E15) run and an hrl-multi N=1 (E16) run produce identical
  trades/orders/equity (per-asset regime = the single regime, same router input).

---
Change history:
- v1.5.1 (2026-12-27) English translation; E15/E16 status updated (Rust mirrors verified by case14/case15).
- v1.5 (2026-12-19) added E16 multi-asset hierarchical policy.
- v1.4 (2026-12-19) added E15 hierarchical policy (skill router).
- v1.3 (2026-12-19) added E14 multi-asset engine.
- v1.2 (2026-12-19) added E13 order type extensions.
- v1.0 (2026-12-19) first ratified version.
