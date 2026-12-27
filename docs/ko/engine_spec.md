# 거래 엔진 명세 (Engine Spec) v1.0

> 이 문서는 Python 레퍼런스 엔진(`research/qtresearch/engine_ref`)과 Rust 엔진(`engine/`)이
> 공유하는 계약이다. 원진실(single source of truth)이며, 양쪽 구현은 이 규칙에 100% 부합해야 한다.
> 규칙 변경은 버전 bump + 변경 이력 기록을 요구한다. [변경 이력은 문서 말미]

## E1. 에피소드 (Episode)

- 에피소드 = (bars 데이터, sim_config, 시나리오 파라미터, 시드, 정책) 로 완전히 결정된다.
- 에피소드는 서로 독립적이다. 어떤 전역 상태도 공유하지 않는다.
- 에피소드 시드: `seed_ep = splitmix64_mix(base_seed XOR episode_id)`
  - `splitmix64_mix(x)` = splitmix64 라운드 1회 적용 결과를 스트림 초기 상태로 사용 (§E8).
- 정책이 없으면(`policy.type = "none"`) 행동은 항상 0 → 주문 없음(베이스라인용).

## E2. 데이터와 단위

- bars: `ts(i64, 바 **시작** 시각, UTC ns)`, `open/high/low/close(i64 ticks)`, `volume(i64 lots)`.
- 가격 연산은 항상 정수 tick. 현금/손익은 항상 정수 minor unit(예: USD cent).
- 변환: `value_per_lot_minor(px) = px_tick × tick_size × lot_size × contract_size`
  (`tick_size`, `lot_size`, `contract_size`는 instruments.parquet의 값).
- 반올림: 별도 명시 없는 한 **half-away-from-zero**. 부동소수 `x`의 양의 반올림은 `floor(x + 0.5)`,
  음수는 `ceil(x - 0.5)`로 구현한다(부호 대칭).

## E3. 이벤트 루프 (바 단위, 순서 고정)

바 `t`에 대해 아래 순서를 **정확히** 수행한다 (체결이 신규 주문보다 먼저 온다):

1. **데이터 확정**: 바 t의 시세를 읽는다. t 바 이후 정보는 어떤 단계에서도 사용 금지(look-ahead 금지).
2. **체결 처리 (§E5)**: 이전 바에 발화된 대기 주문을 현재 바에서 체결한다. 대기 주문의 1회성
   드로우(latency·gap·z)는 **첫 처리 시점(현재 바, §E8)** 에 수행한다. 체결 바가 아직 도래하지
   않았으면 대기 목록에 유지한다. 원장(현금·포지션)을 갱신한다. vol 레짐 스위치 드로우(해당 시)는
   이 단계 직전에 매 바 1회 수행한다.
3. **관측 생성**: 체결 반영 원장 기준으로 매니페스트 `feature_list` 순서대로 특징을 만들고
   히스토리 버퍼를 갱신한다.
4. **정책 추론**: 연속 행동 `a_t ∈ [-1,1]`. 복합 정책이면 §E10 스위칭 규칙을 먼저 적용한다.
5. **행동 양자화 (§E4)** → 목표 수량 `q*` 산출, `Δq = q* - q_t ≠ 0`이면 시장가 주문 1건 생성.
   `ts_send = ts_t + bar_duration_ns - 1` (바 t의 마지막 나노초). `bar_duration_ns`는 bars 데이터의
   최소 인접 간격(min of diffs). **대기 주문은 동시에 최대 1건**: 새 주문 발화 시 기존 대기 주문은
   취소 처리한다(사유 `replaced`). 단, 대기 주문의 의도 목표(`intended_q_star`)가 현재 `q*`와
   같으면 새 주문을 만들지 않고 대기 주문을 유지한다(작업 주문 유지). 강제 청산 주문은 이 규칙보다
   우선하며 기존 대기 주문을 `replaced`로 취소한다. 대기 주문은 `intended_q_star`를 기록한다.
6. **리스크 레이어 (§E6)**: 주문 검사·거부·강제 축소. 데일리 손실 한도 도달 시 강제 청산 주문 발동.
7. **메트릭·종료 검사 (§E7)**: 에쿼티 기록, 파산/최대낙폭 검사, 에피소드 종료 판정.

## E4. 행동 양자화

- 목표 노출 금액: `V* = a_t × V_max` (minor). `V_max`는 sim_config.risk.v_max_minor.
- 목표 수량: `q* = trunc_toward_zero(V* / value_per_lot_minor(close_t))`
  - `value_per_lot_minor(close_t)`는 **바 t 종가** 기준. 분모가 0이면 q* = 0.
- `Δq = q* - q_t`. `Δq ≠ 0`이면 주문 1건(`qty_requested = |Δq|`, `side = sign(Δq)`).
- 부분체결 없음(v1): 전량 체결 가정.

## E5. 체결 모델 (플러그인, 3레벨)

체결 바 결정(공통): `ts_fill = ts_send + L`. fill_bar = `ts_j >= ts_fill`을 만족하는 첫 바 j.
(ts는 바 시작 시각이므로 L=0이면 fill_bar = t+1). `ts_fill > 마지막 바 종료`면 미체결 취소.

체결가 기준(base) = **fill_bar의 open** (ticks).

- **L0 즉시체결**: `slip_raw = slip_ticks + gap_ticks + z × noise_std × vol_mult` (§E8 z·gap, §E9 vol_mult)
  `slip_ticks_fill = max(0, floor(slip_raw + 0.5))`
  `px_fill = base + slip_ticks_fill (buy)`, `base - slip_ticks_fill (sell)`
- **L1 선형 임팩트**: `adv = mean(volume[t-19 .. t])` (주문 발화 바 t 포함 20바, 데이터 부족 시 가용분 평균).
  `slip_raw = slip_ticks + gap_ticks + impact_lambda × (qty_lots / adv) + z × noise_std × vol_mult`
  (adv ≤ 0이면 imp=0). 나머지 L0과 동일.
- **L2 학습 모델**: ONNX 실행 모델이 `slip_ticks_fill`을 예측. 특징 벡터(f32, 8개, 체결 바 j 기준,
  고정 순서) — 논문 작동기 모델 방식의 이식:
  `f0 = qty / adv20` (adv20 = volume[t-19..t] 평균, 0이면 0),
  `f1 = ln(1 + qty)`, `f2 = ln(close_j / close_{j-5})` (j-5 < 0이면 0, 비양수면 0),
  `f3 = ln(close_j / close_{j-20})` (동일 규칙),
  `f4 = mean(volume[j-4..j]) / mean(volume[j-19..j])` (분모 0이면 0),
  `f5 = (best_ask - best_bid) / close_j × 10000` (ba <= bb 또는 close<=0이면 0),
  `f6 = vol_mult` (현재 시나리오 vol regime 값, 미사용 시 1.0),
  `f7 = slip_ticks` (현재 시나리오 slip_ticks, 미사용 시 sim_config 값).
  f64로 계산 후 f32로 캐스팅. 모델 출력 pred(f32)에 대해
  `slip_ticks_fill = max(0, floor(pred + 0.5))`. `noise/gap` 미적용.
  특징 계산의 f64 연산 순서는 위 식 그대로 (양쪽 구현 동일성 전제).
  `exec_model_path` 규약: 디렉터리면 `<path>/exec_model.onnx`를, 파일이면 그대로 로드한다.

수수료: `fee = floor(fee_rate_bps × fee_mult × |notional| / 10000 + 0.5)` (minor, 부호 없음),
`notional = px_fill × value_per_lot_minor(px_fill) / px_fill = px_fill_tick × tick_size × lot_size × contract_size × qty_filled`.
정확히: `fee = floor(fee_rate_bps × fee_mult × (px_fill_tick × tick_size × lot_size × contract_size) × qty / 10000 + 0.5)`.
적용 시점: 체결 바의 현금에서 차감.

원장 갱신(체결 시): `cash -= sign(qty_filled) × qty_filled × (px_fill_tick × tick_size × lot_size × contract_size)`,
`cash -= fee`, `position += sign(qty_filled) × qty_filled`.

## E6. 리스크 레이어 (정책 밖, 강제)

검사 시점: 주문 생성 직후(양자화된 `q*` 기준). 사용 에쿼티: `equity_t = cash + position × value_per_lot(close_t)` — **본 바(step 6) 체결 반영 전** 원장 기준.

1. **최대 레버리지**: `|q* × value_per_lot_minor(close_t)| > max_leverage × equity_t`이면
   `q*`를 한도 내 최대값으로 절삭(trunc toward zero), `risk_event = "clamped"` 기록. 절삭 후에도
   `equity_t <= 0`이면 주문 거부(`"rejected_no_equity"`).
2. **최대 포지션**: `max_position_lots > 0`이고 `|q*| > max_position_lots`이면 절삭.
3. **현금 충분성 (증거금 대출 없음, v1)**: 매수 방향(`dq > 0`)에서 `available_cash = cash - Σ(대기 매수 주문의 qty_requested × value_per_lot(px_requested))`, `affordable = trunc_toward_zero(available_cash / vpl_t)`, `dq > affordable`이면 `dq = max(0, affordable)`로 절삭(사유 `cash_clamped`). 매도 방향은 절삭 없음. §E3-5의 replace 규칙상 대기 주문은 1건이므로 예약은 최대 1건. 수수료는 절삭 계산에서 제외(v1 근사). 절삭 후에도 체결가 변동으로 `cash < 0`이 되면 §E7 파산 종료가 그대로 적용된다.
3. **데일리 손실 한도**: 바 종료 시(§E3-7) `equity_t - equity_day_start < -daily_loss_limit_minor`이면
   `flat_for_day = true` 플래그 설정. 플래그가 켜진 다음 바부터: (a) 새 목표 주문 생성 금지 —
   행동 무시(관측·추론은 수행하되 주문 미생성), (b) `position != 0`이면 청산 주문 1건 발화
   (`qty = |position|`, 반대편). 플래그는 **다음 날 시작**(UTC 일자 변경) 시 해제.
   `equity_day_start`는 UTC 일자별 첫 바 종료 시 에쿼티.

## E7. 종료 조건과 메트릭

바 단계 7에서 아래 순서로 검사(체결·수수료 반영 후 에쿼티 기준):

1. `cash < 0` → 종료, `terminated_reason = "bankruptcy"`.
2. `equity < peak_equity × (1 - max_drawdown_bp / 10000)` → 종료, `"max_drawdown"`.
   `peak_equity`는 에피소드 시작 초기자본에서 시작해 매 바 갱신(체결 후).
3. 마지막 바 처리 완료 → 정상 종료, `"end_of_data"`.

종료 시 미체결 주문 취소(기록: `cancelled`).

**에피소드 요약 메트릭(§B9)**:
- `pnl_minor = equity_final - initial_cash`
- `return_bp = pnl / initial_cash × 10000` (f64)
- `max_drawdown_bp = max(peak-to-trough) / peak × 10000` (f64, 전 바 시계열 기준)
- `n_trades = 체결 건수`, `turnover_lots = Σ|qty_filled|`, `fees_minor = Σ fee`
- `survived = (terminated_reason == "end_of_data")`
- `sharpe_est`: 바 수익률 `r_i = (eq_i - eq_{i-1}) / eq_{i-1}` (eq_{i-1} <= 0이면 r_i = 0).
  `sharpe = mean(r) / std(r) × sqrt(bars_per_year)` (std=0이면 0; 샘플 std, n-1 분모).
- `latency_p50_ns / p95_ns`: 체결 건들의 (ts_fill - ts_send) 백분위. 0건이면 0.
  백분위는 **선형 보간(nearest-rank 아님)**: `p = (n-1) × q`, floor/ceil 보간.

## E8. 난수 명세 (패리티 핵심)

- splitmix64 단일 라운드:
  `state += 0x9E3779B97F4A7C15 (mod 2^64); z = state;`
  `z = (z ^ (z >> 30)) × 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) × 0x94D049BB133111EB;`
  `return z ^ (z >> 31)` (모든 곱셈은 mod 2^64, 시프트는 논리 시프트)
- 균등 `u = (next_u64 >> 11) × 2^-53` ∈ [0, 1).
- 가우시안: Box-Muller, **2개 균등 소비 후 z1만 반환**:
  `u1 = max(u, 2^-53)`, `z = sqrt(-2 ln u1) × cos(2π u2)`.
- 균등 실수 구간: `low + u × (high - low)`. 균등 정수 `[lo, hi]`: `lo + floor(u × (hi - lo + 1))`, hi 클램프.
- **소비 순서 (고정)**:
  - 에피소드 시작: [fee_mult, slip_ticks, slip_noise_std, impact_lambda, gap_prob, gap_max_ticks,
    vol_regime 초기 인덱스] — randomization_config의 키 순서가 아닌 **이 고정 순서**로 그대로 소비.
    (해당 키가 없으면 그 드로우는 생략 — 랜덤라이제이션 미사용 시 소비 없음)
  - 매 바 (단계 2 체결 처리 직전): `u < vol_switch_prob`이면 vol_regime 재추출(균등 정수 over values).
    vol_switch_prob는 randomization_config.vol_regime_mult의 switch_prob.
  - 대기 주문 1건당 (첫 처리 시점, 단계 2): [latency(u), gap_u, gap_size(조건부), z(2 균등)] — 순서대로.
    - latency: uniform_int(low, high) (ns)
    - gap_u: 균등 [0,1). `gap_u < gap_prob`이면 gap_size = uniform_int(1, gap_max_ticks) 추가 소비.
    - z: gap 발생 여부와 무관하게 항상 2 균등 소비(Box-Muller). L0/L1만 사용.
- 결정성: 같은 시드·같은 명세 버전 → 동일 스트림. 조건 분기는 양쪽이 동일 로직이면 스트림 정렬 유지.

## E9. 시나리오 파라미터 결정

- randomization_config가 제공되면: 에피소드 시작 시 §E8 순서로 추출해 실행 파라미터를 대체한다.
- 미제공이면 sim_config.execution의 고정값 사용(스트림 소비 없음).
- `vol_mult`는 vol_regime 값, gap은 위 드로우 사용. fee_mult는 수수료 계산에 사용.

## E10. 정책 컴포지션 (기술 분해 대응)

- `policy.type = "composite"`: `base`와 `risk_off` 두 정책 번들 + 스위칭 규칙(TOML).
- 스위칭 규칙(v1): `dd_bp > switch_dd_bp → risk_off 활성, 아니면 base 활성`. 히스테리시스 없음(v1).
- 두 하위 정책의 관측 분포가 겹치도록 학습하는 것은 research 가이드라인(§R4)의 책임.

## E11. 출력 파일 규격

- `trades.csv` (체결 목록): 헤더 순서
  `order_id,ts_send,ts_fill,side,qty_requested,qty_filled,px_requested,px_filled,fee,liquidity`
  - side ∈ {buy,sell}, liquidity ∈ {taker} (v1 시장가만). px_requested = 주문 발화 바 close.
  - **체결 이벤트 단위 레코드 (부분체결 포함)**: 한 주문이 여러 바에 걸쳐 체결되면 바당 1레코드.
    qty_requested/qty_filled/fee는 해당 이벤트 값. ts_fill은 주문 ts_fill과 동일 공식
    (market: `ts_send + latency_ns`, limit: `ts[j] + bar_dur - 1`). 미체결 주문은 레코드 없음.
    `n_trades` = 이 레코드 총수 (§E7 요약과 일치).
- `summary.json`: §E7 메트릭 전부 + `seed, episode_id, terminated_reason, n_bars, n_orders, n_rejected, n_risk_clamped`.
- orders 기록(디버그): `orders.csv`: `order_id,ts_send,side,qty_requested,px_requested,status(filled|cancelled|risk_rejected),reason`

## E12. 수치 재현 규칙

- 모든 f64 연산은 표준 IEEE754 배정밀. f32는 ONNX 추론 내부만.
- 곱/나눗셈 순서는 위 식 그대로. 괄호 재배열 금지.
- 통계(mean/std)는 f64 누적 후 제곱근. std는 샘플 표준편차(n-1).

---
변경 이력: v1.0 (2026-12-19) 초판 확정.


## E13. 주문 유형 확장 (v1.2 — D2)

sim_config.execution에 추가 필드:
- `order_type = "market" | "limit"` (기본 market)
- `limit_offset_ticks` (기본 0): 지정가 오프셋. 매수 제한가 = px_requested - offset, 매도 제한가 = px_requested + offset (offset >= 0이면 더 유리한 가격).
- `participation_rate` (기본 1.0, 0 < r <= 1): 바당 최대 체결량 = floor(r × volume[bar]).

### E13.1 시장가 (기존 동작 보존)
E5 그대로. 단 participation_rate < 1이면 바당 체결량이 위 cap으로 제한되고
잔량은 **GTC 대기 주문**으로 남아 이후 바에서 동일 규칙으로 계속 체결된다.

### E13.2 지정가
- 제한가: 매수 `px_requested - offset`, 매도 `px_requested + offset` (ticks).
- 체결 조건 (체결 검사 바 j에서): 매수 `low[j] <= limit_px`, 매도 `high[j] >= limit_px`.
- 체결가 = 제한가 (가격 보장; 슬리피지·갭·노이즈 미적용).
- 바당 체결량 = E13.1과 동일 cap. 조건 미충족 바에서는 대기.
- 드로우: latency만 소비 (§E8 주문당 [latency] — gap_u/z는 지정가에서 소비하지 않는다).
- 만료 없음 (GTC, 에피소드 종료 시 취소).

### E13.3 대기 주문 큐
- 대기 주문은 **복수** 가능 (부분체결 잔량 + 신규 주문). FIFO 처리.
- §E3-5 replace 규칙은 유지: 새 주문 발화 시 **동일 intended_q_star인 기존 대기만 유지**,
  나머지 대기는 전부 `replaced` 취소. 강제 청산은 모든 대기를 `replaced` 취소.
- 부분체결된 잔량 주문은 intended_q_star를 **잔량 목표로 갱신하지 않는다**(원 목표 유지).
- 리스크 레이어의 cash clamp는 신규 주문 생성 시점에만 적용(잔량 재검사 없음 — v1.2 근사).

## E14. 멀티에셋 엔진 (v1.3 — Phase 4c-1)

N개 자산이 **하나의 계좌**(공유 현금·증거금)에서 거래되는 모드. 단일 자산 경로(§E1~E13)와 별도이며,
**N=1 멀티 결과는 단일 모드와 정확히 일치해야 한다**(테스트로 강제).

### E14.1 설정·데이터
- `[episode] instruments = [1, 2, ...]` (신규, 선택): 존재하면 멀티 모드. 부재 시 기존 `instrument_id` 단일 모드.
- 데이터: `data/<dir>/bars_<instrument_id>.parquet` 자산별 1개 + `instruments.parquet`(N행).
- **시간 격자 불변식**: 전 자산의 `ts` 배열이 동일해야 한다(위반 시 오류). 바 수 n 동일.

### E14.2 원장과 주문
- 공유: `cash`(minor), 계좌 에쿼티, 일자 플래그(`flat_for_day`), 주문 id 카운터.
- 자산별: `position_i`(lots), 대기 주문 최대 1건(§E3-5 replace 규칙을 자산별 적용, `intended_q_star` 자산별).
- 주문 발화·체결은 **자산 인덱스 오름차순**으로 처리한다.

### E14.3 이벤트 루프 (§E3의 멀티 확장, 순서 고정)
1. 데이터 확정(전 자산).
2. vol_switch 드로우(§E8, 랜덤라이제이션 시) — 매 바 1회, 체결 직전.
3. 체결: 자산 인덱스 순으로 §E3-2·E5·E13 적용. 주문 1회성 드로우(latency·gap·z)는
   **(바, 자산 인덱스, FIFO)** 순서로 소비한다. L2 실행모델은 v1.3 미지원(L0/L1만).
4. 정책: 벡터 행동 `a_i ∈ [-1,1]^N` (예: `dummy_sine_multi`: `a_i = amplitude × sin(2π·t/period + i·π/N)`).
5. 양자화·주문 생성: 자산 인덱스 순. `V*_i = a_i × v_max_minor`,
   `q*_i = trunc_toward_zero(V*_i / vpl_i(close_i))` (vpl_i = vpl of asset i at close_i).
6. 리스크(공유 증거금): 자산 인덱스 순으로 각 주문에 대해 —
   - 계좌 에쿼티 `equity_t = cash + Σ_j q_j × vpl_j(close_j)` (체결 반영 전, q_j = 현재 포지션).
     `equity_t <= 0`이면 거부(`"rejected_no_equity"`).
   - **레버리지(계좌 총액)**: 이 바에서 앞서 처리된 자산 j<i는 리스크 조정 최종 목표 `q̄_j`,
     미처리 자산 j>i는 현재 포지션 `q_j`를 사용해
     `Σ_{j<i} |q̄_j × vpl_j| + |q_target_i × vpl_i| + Σ_{j>i} |q_j × vpl_j| ≤ max_leverage × equity_t`
     를 만족하도록 `q_target_i`를 0 방향 절삭(trunc). N=1이면 §E6-1과 동일.
   - 최대 포지션: 자산별 §E6-2와 동일.
   - 현금 충분성: 매수 예약 = **전 자산** 대기 매수 주문 합(이 바 앞서 생성된 주문 포함, 자산 인덱스 순 누적).
   - 거부(`risk_rejected`)·절삭(`risk_clamped`/`cash_clamped`) 카운터는 전 자산 합산.
7. 메트릭·종료(계좌 기준): `equity = cash + Σ_i q_i × vpl_i`. 파산(cash<0), 최대낙폭, 데일리 손실,
   `flat_for_day`는 **계좌 공통** 플래그 — 켜지면 전 자산 신규 주문 금지 + 포지션 보유 자산 청산 주문.
   날짜 변경(UTC) 시 해제. §E7 메트릭의 n_trades/turnover/fees는 전 자산 합.

### E14.4 출력
- 멀티 모드 trades/orders CSV에 `instrument_id` 열을 **첫 열**로 추가:
  - trades: `instrument_id,order_id,ts_send,ts_fill,side,qty_requested,qty_filled,px_requested,px_filled,fee,liquidity`
  - orders: `instrument_id,order_id,ts_send,side,qty_requested,px_requested,status,reason`
- summary/equity는 계좌 기준 단일 모드와 동일 스키마.
- **단일 모드 출력은 v1.2와 바이트 동일**(기존 golden 유지).

## E15. 계층형 정책 — 스킬 라우터 (v1.4, Python 전용)

상위 정책이 **레짐 피처**를 보고 K개의 결정론적 하위 스킬 중 하나를 선택하는 계층 구조.
상위 정책은 SB3 PPO(Discrete)로 학습하고, 라우터(router.onnx, logits)만 배포한다.
**v1.4는 Python 레퍼런스 전용** — Rust 미러·골든 케이스는 후속 버전.

### E15.1 하위 스킬 (결정론, 새 인스턴스 = 옵션 리셋 의미론)
- `sine`: `a = amplitude × sin(2π·t/period)` (기본 period=200, amplitude=0.6; 내부 카운터)
- `chase`: `a = tanh((ref − close) / (0.01 × ref))`, ref = 에피소드 첫 close (평균회귀)
- `flat`: `a = 0`
- 스킬 선택 시점마다 선택된 스킬의 **새 인스턴스**를 활성화한다.

### E15.2 레짐 피처 (7차원, 고정 순서 — envs.compute_features 재사용)
`[log_ret_1, log_ret_5, log_ret_20, vol_20, pos_frac, unreal_bp, dd_norm]`
- 앞 6개는 §E3.3 관측에서 계산 (`envs.sim_env.compute_features`와 동일 공식)
- `dd_norm = dd_now_bp / 1000`

### E15.3 상위 정책 (라우터)
- **결정 간격**: `decision_interval` 바마다(기본 20, t % interval == 0) 라우터 실행:
  레짐 피처 → router.onnx → **argmax(logits)** 로 스킬 선택. 나머지 바는 활성 스킬이
  행동을 생성한다. 라우터 입력 [batch, 7], 출력 logits [batch, K] (동적 배치).
- 학습: SB3 PPO (MlpPolicy, Discrete(K)), `UpperLevelEnv` — 엔진 에피소드를
  `decision_interval` 바 단위로 래핑, 보상 = 구간 Δequity(bp)/100 − 0.01×Σ|dq|,
  종료 = 파산/최대낙폭(terminated) 또는 데이터 끝(truncated).

### E15.4 배포 포맷 (models/<hrl_dir>/)
- `router.onnx`: 레짐 피처(7) → logits(K)
- `manifest.json`: `{skills: [이름...], decision_interval, feature_list, router: {file, sha256}}`
- 평가: policy.type = "hrl", policy.path = 라우터 디렉터리.

## E16. 멀티에셋 계층형 정책 (v1.5, Python 전용)

E14 멀티에셋 엔진 위에서 E15 스킬 라우터를 결합. **하나의 공유 라우터**를 N 자산이
사용하며, 자산별 레짐 피처로 독립 라우팅한다. **v1.5는 Python 레퍼런스 전용** —
Rust 미러·골든 케이스는 후속 버전.

### E16.1 공유 라우터 (배포)
- 라우터 1개: 레짐 피처(7) → logits(K) — 모든 자산이 동일 가중치를 공유한다.
- 결정 간격 `decision_interval` 바마다(기본 20, t % interval == 0):
  각 자산 i의 레짐 벡터를 (N, 7) 배치로 1회 추론 → **행별 argmax**로 자산별 스킬 선택.
- 자산 i의 레짐 벡터 = E15.2 공식에 자산 i 데이터 적용:
  `compute_features(bars_i, t, positions[i], vpl_i, equity(계좌), initial_cash, prev_a[i])`
  + `dd_norm = 계좌 dd_now_bp / 1000` (드로다운은 계좌 수준 공유).
- 스킬 선택 시점마다 자산별로 선택된 스킬의 **새 인스턴스**(옵션 리셋, E15.1 동일).
- 행동은 `a_vec`(자산 인덱스 순)로 MultiAssetRunner에 전달(E14.3 순서).

### E16.2 상위 정책 학습 (UpperLevelEnvMulti)
- 관측 = 자산별 레짐 벡터의 **평균** (7차원 — E15와 동일 형태).
- 행동 = Discrete(K): 선택된 스킬을 **모든 자산**에 `decision_interval` 바 적용
  (라우터는 "레짐→스킬" 품질을 계좌 수준 보상으로 학습; 배포 시 자산별 독립 라우팅).
- 보상 = 구간 Δequity(bp)/100 − 0.01×|Σ_i dq_i| (계좌 수준), 종료 = 계좌
  파산/최대낙폭(terminated) 또는 데이터 끝(truncated).

### E16.3 배포 포맷 (models/<hrl_multi_dir>/)
- E15.4와 동일 스키마 + `"type": "hrl-multi"`.
- 평가: policy.type = "hrl-multi", policy.path = 라우터 디렉터리 (다중 instruments 설정 필요).

### E16.4 N=1 동등성 (계약)
- 같은 라우터로 단일 hrl(E15)과 hrl-multi(N=1, E16)을 구동하면
  trades/orders/equity가 동일하다 (자산별 레짐 = 단일 레짐이고 라우터 입력이 같으므로).

변경 이력: v1.5 (2026-12-19) E16 멀티에셋 계층형 정책 추가.
변경 이력: v1.4 (2026-12-19) E15 계층형 정책(스킬 라우터, Python 전용) 추가.
변경 이력: v1.3 (2026-12-19) E14 멀티에셋 엔진 추가.
변경 이력: v1.2 (2026-12-19) E13 주문 유형 확장 추가.
