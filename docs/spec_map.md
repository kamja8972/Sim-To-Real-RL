# 스펙 ↔ 코드 매핑 (Spec ↔ Code Map)

스펙 문서(`specs/engine_spec.md` E1~E16, `specs/data_spec.md` D1~D5,
`specs/portfolio_spec.md`)의 각 섹션이 코드와 검증으로 어떻게 대응되는지의 표.
경로 기준: Python = `research/src/qtresearch/`, Rust = `engine/crates/`.
아키텍처 개요는 [architecture.md](architecture.md) 참고.

## 1. 엔진 스펙 (engine_spec E1~E16)

| 스펙 | 내용 | Python 참조 | Rust 검증 엔진 | 검증 |
|---|---|---|---|---|
| E1 | 에피소드(바 그리드, 초기 자본, 종료) | `engine_ref/engine.py::EpisodeRunner` | `engine-core/src/engine.rs::EpisodeRunner` | 전 골든 케이스 |
| E2 | 데이터·단위(tick/minor, value_per_lot) | `engine_ref/engine.py::value_per_lot` | `engine-core/src/engine/math.rs` | 전 골든 케이스 |
| E3 | 이벤트 루프(순서 고정) + 관측 | `EpisodeRunner.begin_bar/build_obs` | `engine.rs::run_episode` + `engine/obs.rs` | 전 골든 케이스 |
| E4 | 행동 양자화·주문 생성(keep-pending/replace) | `EpisodeRunner._apply_action` | `engine.rs` (quantize/order 단계) | case2, 4, 5, 7 |
| E5 | 체결 모델 L0/L1/L2, gap, partial fills | `engine.py::_fill_one_order`(공유 헬퍼, C2) + `_l2_slip` | `engine.rs` fill scan | case1(L0), 3(L1), 6(L2), 9(gap), 11(partial) |
| E6 | 리스크 레이어(레버리지·현금·포지션 클램프) | `engine.py::_apply_action` (risk 절반) | `engine.rs` risk 단계 | case4, 8, 10 |
| E7 | 종료 조건·메트릭(§E7 요약) | `_metrics_phase` + `result()` | `_metrics_phase` + `engine/records.rs::Summary` | 전 골든 케이스 summary 비교 |
| E8 | 난수 명세(splitmix64, draw 순서 고정) | `rng.py::SplitMix64` | `engine-core/src/rng.rs` | `rng::tests` 2종 + 전 골든 케이스 |
| E9 | 시나리오 파라미터(randomization) | `engine.py::_scenario_draws` | `engine/scenario.rs::scenario_draws` | case3, 4 (randomization.toml) |
| E10 | 정책 컴포지션(base/risk-off dd switch) | `engine_ref/policies.py::Composite` | `engine-ort::Composite` | case7 |
| E11 | 출력 파일 규격(trades/orders/summary/equity) | `dataio/io.py::write_*` | `engine-io/src/output.rs` | expected/ 전 케이스 비교 |
| E12 | 수치 재현 규칙(half-away 등) | `engine.py::round_half_away_pos/trunc_toward_zero` | `engine/math.rs` | t4 재현성 + 전 골든 케이스 |
| E13 | 주문 유형 확장(지정가·limit offset) | `_fill_one_order` limit 분기 | `engine.rs` limit 분기 | case12 |
| E14 | 멀티에셋 엔진(공유 증거금, 자산 순 루프) | `engine_ref/engine_multi.py::MultiAssetRunner` | `engine-core/src/engine_multi.rs` | case13 + N=1 동등성(`test_multi_asset`) |
| E15 | 계층형 정책(레짐→라우터→스킬) | `policies/hrl.py::HierarchicalPolicy` | `engine-ort/src/hrl.rs::HrlPolicy` | case14 (models/hrl_router) |
| E16 | 멀티에셋 계층형 정책(공유 라우터) | `policies/hrl_multi.py::MultiHierarchicalPolicy` | `engine-ort/src/hrl_multi.rs::MultiHrlPolicy` | case15 + E16.4 N=1(`test_hrl_multi`) |

비고:
- 스펙 문서는 D4(2026-12-27)부터 영문이 캐노니컬이다 — 한국어 원본(v1.5 스냅샷)은
  `docs/ko/`에 보존된다. E15/E16의 "Python 전용" 표기는 Rust 미러 완비에 맞춰 정리되었다
  (engine-ort/src/hrl.rs·hrl_multi.rs, case14/case15로 검증).
- E5의 체결 스캔은 C2 리팩터에서 Python 공유 헬퍼(`_fill_one_order`)로 통합되어
  단일/멀티가 같은 코드를 사용한다. Rust도 C1에서 engine.rs를 하위 모듈로 분할했다.
- E4(양자화/주문)는 멀티 모드에서 shared-margin(E14.3-6) 구조가 단일과 달라서
  양쪽 모두 러너 내부에 유지된다(의도적 중복 아님).

## 2. 데이터 스펙 (data_spec D1~D5)

| 스펙 | 내용 | Python | Rust | 검증 |
|---|---|---|---|---|
| D1 | 파일 배치(data/<name>/) | `dataio/generate.py::write_dataset` | `engine-io/src/load.rs` | CI Generate 스텝 |
| D2 | 스키마(bars/instruments parquet) | `dataio/io.py::load_bars/load_instruments` | `engine-core/src/types.rs::Bar/Bars/Instrument` | t1 스키마 fingerprint |
| D3 | 설정 파일(TOML v1) | `engine_ref/config.py` (jsonschema) | `engine-io/src/config.rs` | t1 + `specs/schemas/` |
| D4 | 샘플 데이터셋(결정론 생성기) | `dataio/generate.py` (DATASETS, write_multi_dataset) | — (소비만) | CI Generate, case13/15 |
| D5 | 하위호환 규칙 | `config.py` (schema_version 검사) | `config.rs` (schema_version 검사) | t1 |

## 3. 포트폴리오 (v2 스코프)

| 스펙 | Python | Rust | 검증 |
|---|---|---|---|
| portfolio.toml 다중 슬리브 | — (v2 스코프) | `engine-cli/src/main.rs::run_portfolio` | 수동 실행 (CI 게이트 밖) |

## 4. 골든 케이스 인벤토리 (specs/parity/ — 15/15)

| 케이스 | 커버 영역 |
|---|---|
| case1_l0_sine | E5-L0 기본 체결, 더미 sine |
| case2_l0_chase | E5-L0 + chase 정책 |
| case3_l1_rand_chase | E5-L1(impact) + E9 randomization(latency draw) |
| case4_l0_rand_risk | E6 리스크 클램프 + E9 |
| case5_l0_dd_stop | E7 max_drawdown 종료 |
| case6_l2_execmodel | E5-L2 (ONNX exec model) |
| case7_composite_ddswitch | E10 컴포지션 + dd switch |
| case8_daily_loss_flat | E6/E7 daily loss flatten |
| case9_gap_events | E5 gap draw |
| case10_bankruptcy | E7 bankruptcy 종료 |
| case11_partial_fills | E5 partial fills (participation cap) |
| case12_limit_orders | E13 지정가 |
| case13_multi2_shared_account | E14 멀티(공유 계좌, dummy_sine_multi) |
| case14_hrl_router | E15 HRL (router.onnx) |
| case15_multi_hrl | E16 멀티 HRL (공유 라우터, hrl-multi) |

## 5. 테스트 인벤토리

**Rust** (`cargo test --release` — 7 tests, D1 성능 게이트 포함):

| 테스트 | 내용 |
|---|---|
| `engine-core` rng::tests 2종 | splitmix64/gauss Python 일치 |
| `engine-io` t2_all_golden_cases_pass | 15개 골든 케이스 전체 패리티 |
| `engine-io` t4_engine_reproducible_same_seed | 같은 시드 재현성 |
| `engine-io` t1_rust_parses_same_as_python_fingerprint | 스키마 파싱 일치 |
| `engine-mc` perf_gate 2종 (D1) | mc eps/s floor (코어 스케일링) |

**Python** (`pytest research/tests` — 40 tests):

| 파일 | 내용 |
|---|---|
| `test_reproducibility.py` | 참조 엔진 재현성 |
| `test_multi_asset.py` | E14 N=1 동등성 + N=2 스모크 |
| `test_hrl.py` / `test_hrl_multi.py` | E15 / E16 학습→배포 엔드투엔드 |
| `test_t1_schema.py` | D3 스키마 fingerprint |
| `test_live_pipeline.py` / `test_online_adaptation.py` | 4c-2 라이브 파이프라인 / 4c-5 적응 |
| `test_broker_binance.py` | B1 브로커 어댑터(오프라인) |
| `test_drift.py` | B2 PSI/CUSUM 진단·게이트 |

**CLI**: `qt-engine parity` (15/15) · `qtresearch.cli live-sync/live-rollback/train-upper(-multi)` 등.
