# 데이터 규격 (Data Spec) v1.0

> Python(pyarrow)과 Rust(arrow-rs)가 동일하게 읽는 공통 파일 규격. `specs/schemas/*.schema.json`이
> 기계 검증 기준이며, 이 문서는 사람용 정의다. 변경은 version bump + 마이그레이션 노트.

## D1. 파일 배치

```
data/<dataset_name>/
├─ instruments.parquet      # 계약 정보 (1행 이상)
└─ bars_<instrument_id>.parquet   # 시계열 (instrument별 1개 파일)
```

- Parquet, snappy 압축, 컬럼 순서·타입은 아래 표 그대로. extra 컬럼 금지.

## D2. 스키마

**instruments**
| 컬럼 | 타입 | 의미 |
|---|---|---|
| instrument_id | int32 | 고유 ID |
| symbol | utf8 | 표기용 (예: "SIM/USD") |
| tick_size | int64 | 1 tick의 minor 화폐 단위 값 (예: cent) |
| lot_size | int64 | 1 lot의 자산 수량 (단위수) |
| contract_size | int64 | 1 unit의 계약 승수 (v1 샘플 = 1) |
| fee_rate_bps | int32 | 수수료 (bps of notional) |

**bars_<id>**
| 컬럼 | 타입 | 의미 |
|---|---|---|
| ts | int64 | 바 **시작** 시각 (UTC ns), 오름차순·중복 없음 |
| open | int64 | 시가 (ticks) |
| high | int64 | 고가 (ticks) |
| low | int64 | 저가 (ticks) |
| close | int64 | 종가 (ticks) |
| volume | int64 | 거래량 (lots) |
| best_bid | int64 | 매수1호가 (ticks, nullable) |
| best_ask | int64 | 매도1호가 (ticks, nullable) |
| bid_size | int64 | nullable |
| ask_size | int64 | nullable |

- 불변식: low <= open,close <= high. ts 간격 > 0. volume >= 0.
- **이름 없는 컬럼 무시 규칙**: parquet 읽기 시 이름이 빈 컬럼(일부 pyarrow 버전이
  ARROW:schema 메타데이터에서 복원하는 인덱스성 컬럼)은 무시하고 스키마 검증에서 제외한다.
  리더는 named 10컬럼만 일치하면 통과다. (v1.1)

**fills.csv / orders.csv**: engine_spec §E11 참고 (엔진 출력 규격).

## D3. 설정 파일 (TOML v1)

**sim_config.toml** — 섹션: data(dir), episode(initial_cash_minor), risk(v_max_minor, max_leverage,
max_position_lots, daily_loss_limit_minor, max_drawdown_bp), execution(fill_model, latency_ns,
slippage_ticks, slippage_noise_std, impact_lambda, gap_prob, gap_max_ticks), policy(type, path,
params...), metrics(bars_per_year). 모든 최상위 톰l 파일에 `schema_version = 1` 필수.

**randomization.toml** — `[scenarios]` 아래 분포 선언. 지원 dist: `uniform{low,high}`,
`uniform_int{low,high}`, `choice{values[], switch_prob}`. 키: fee_multiplier, slippage_ticks,
slippage_noise_std, impact_lambda, latency_ns, gap_prob, gap_max_ticks, vol_regime_mult.

**policy manifest (models/<id>/manifest.json)** — `schema_version, policy_id, feature_list,
history_length, history_stride, normalization{mean[],std[]}, action_space{dim,min,max},
action_quantization{v_max_minor}, onnx{file, sha256}, framework, created_at`.

## D4. 샘플 데이터셋 (생성기: `qtresearch.dataio.generate`)

- `tiny`: 1일 390바 (단위테스트·패리티 빠른 검증), seed=1
- `standard`: 25일 9,750바 (기본 시뮬레이션), seed=2
- `stress`: 200일 78,000바 (성능 벤치), seed=3
- `gap`: 1일 390바, 가격 레벨 150,000 ticks, **바 간 open 갭 모드** (open = 이전 close × (1+g),
  g ∈ {+2%, +1%, -1%, -2%} 확률 0.2씩, 나머지 0.2는 0) — bankruptcy 등 현금 한계 경로 검증용, seed=4

[v1.1 변경] gap 데이터셋 추가 (추가 전용, 기존 컬럼 불변 — minor bump).
- 가격 생성: GBM 기반 (스펙 하단 고정 의사코드), 단일 instrument_id=1, tick_size=1, lot_size=1,
  contract_size=1, fee_rate_bps=2. bid/ask = close ∓ 1 tick, size = 10×volume 하한 1.
- 생성은 **결정론**: 같은 seed → 같은 파일 (생성기도 splitmix64 사용, §E8 알고리즘).

### 가격 생성 의사코드 (고정)
```
p0 = 1_500_000 ticks ($15,000 @ tick=1cent), 상태 rng = SplitMix64(seed)
per bar i:
    regime = choice([0.6,1.0,1.6], switch_prob=0.02)   # 시작 1.0
    z = gauss()                                        # Box-Muller
    ret = (annual_drift/252/390) + vol_base×regime×z/sqrt(252×390)
    px = round(prev_px × exp(ret))                     # floor(x+0.5)
    volume = 100 + floor(400×|z2|)  (z2 = 다음 균등 2개로 만든 가우시안)
    open = 이전 close (첫 바는 p0)
    high = max(open, px) + floor(3×u3×vol_noise) + 1
    low  = max(1, min(open, px) - floor(3×u4×vol_noise) - 1)
```
(정확 구현은 `research/src/qtresearch/dataio/generate.py` — 이 문서와 코드가 불일치하면 코드가 틀린 것.)

## D5. 하위호환 규칙

- 컬럼 추가는 minor bump, 제거·타입 변경·의미 변경은 major bump.
- 마이그레이션 노트를 이 문서 말미에 기록.
