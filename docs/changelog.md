# 변경 이력 (상세 진행 기록)

> STATUS.md를 v1.5 릴리스(2026-12-19)에 맞춰 슬림화하면서 이전한 세션별 상세 진행 기록.
> 초기 개요(§1~§3)의 수치는 작성 시점 기준이며, 현재 기준선은 [STATUS.md](../STATUS.md)와
> [release_v1.5.md](release_v1.5.md)를 참고.

## 1. 시스템 개요

논문 「Heavy Metal Acrobatics」(Science Robotics, 2026)의 sim-to-real RL 레시피를
퀀트 트레이딩에 이식한 **Python(연구) × Rust(검증) 듀얼 완제품**.

- Python 2,210 lines | Rust 2,630 lines | Specs 328 lines
- Golden parity cases: 12 | Models: 7 | Datasets: 5
- Git commits: 6 (9500e59 → 331dd4a)

## 2. 기능 구현 상태 (전 항목)

| 기능 | 상태 | 검증 |
|---|---|---|
| M0 공유 명세·스키마·데이터 생성기 | ✅ | data_spec v1.1, engine_spec v1.2(E13), JSON Schema 5종 |
| M1 Python 레퍼런스 엔진 | ✅ | EpisodeRunner 상태머신 + run_episode 래퍼 |
| M1 Rust 엔진 | ✅ | 6 crates, 빌드 클린, `#![deny(missing_docs)]` |
| M2 연구 스택 (PPO→ONNX) | ✅ | ppo_v1(7피처), ppo_v2(9피처), ppo_hist(히스토리 10×3) |
| M3 몬테카를로+리포트 | ✅ | rayon 병렬, Parquet 출력(D8), report 서브커맨드(D9) |
| M4 실행 모델 재학습 | ✅ | 합성(1,600샘플) + 실측(D6, 180 fills→exec_v2_live) |
| M5 문서·데모 | ✅ | README, Makefile, run_all.ps1, 7단계 ALL PASSED |
| D1 히스토리 관측 | ✅ | env + Rust OnnxPolicy 윈도잉, T3 diff=0.0 |
| D2 지정가+부분체결 | ✅ 구현 | 스펙 v1.2(E13), 양쪽 엔진 큐·제한가·participation_rate |
| D3 포트폴리오 러너 | ✅ | multi-sleeve + 가중 합산, portfolio.md |
| D4 distillation | ✅ | composite 교사 → BC 학생 → ONNX |
| D5 호가창 피처 | ✅ | spread_bp + depth_imbalance (v2 set) |
| D6 수집/재학습 CLI | ✅ | collect + retrain-exec 서브커맨드 |
| D7 세션 공유 | ✅ | thread-local 캐시, 681→958 eps/s (+41%) |
| D8 Parquet 출력 | ✅ | arrow-rs episodes.parquet + read_summaries |
| D9 report 서브커맨드 | ✅ | `qt-engine report --episodes --out` |
| CI 워크플로 | ✅ | Windows+Ubuntu 매트릭스, 클린클론 실증 |
| git | ✅ | 6 commits, 클린 트리 |

## 3. 패리티 상태

| 테스트 | 케이스 수 | PASS | FAIL |
|---|---|---|---|
| T1 스키마 (Python↔Rust) | 1 | ✅ | — |
| T2 엔진 패리티 | 12 | **12** | **0** |
| T3 ONNX 정책 (3모델) | 3 | ✅ 전부 diff=0.0 | — |
| T4 재현성 | 2 | ✅ | — |
| RNG known-answer | 2 | ✅ | — |
| cargo test | 5 | ✅ | — |
| pytest | 5 | ✅ | — |

### T2 잔여 케이스: 없음 (12/12 완수)

> case11 (partial fills) 해결 (2026-12-19): 원인은 Rust가 아니라 Python 레퍼런스
> `result()`가 `status=="filled"` 주문만 trades로 재투영해 부분체결 레코드를 누락한 것.
> 체결 이벤트 단위 레코드(§E11)로 수정 → 305건 완전 일치.

> case3/case4 (randomization) 해결 (2026-12-19): Rust `engine-core` fills phase의
> vol_switch 바당 드로우가 `rng.next_f64()`를 **2회** 소비(첫 값 shadowed) — §E8은
> 바당 정확히 1회. 랜덤라이제이션 케이스에서만 이 분기가 실행되어 스트림이 1 shift.
> 중복 draw 제거 → case3/case4 즉시 일치 (Rust 1줄 수정).

## 4. 향후 진행 계획

### Phase 4a: F1 완수 (최우선 — 1세션)

| 순서 | 작업 | 예상 시간 |
|---|---|---|
| 1 | ~~크로스언어 스텝 디버거~~ 불필요: RNG 소비 지점 정적 대조로 즉시 특정 (engine.py vs engine.rs draw sites) | ✅ |
| 2 | ~~case3 원인 특정~~ **완료**: Rust vol_switch 바당 `next_f64()` 2회 소비 → 1회로 수정 | ✅ |
| 3 | ~~case4 재검증~~ **완료**: 동일 원인, 즉시 일치 | ✅ |
| 4 | ~~case11 스텝 비교~~ **완료**: Python trades_out 부분체결 누락 수정 (Rust 변경 없음) | ✅ |
| 5 | ~~12케이스 전부 PASS 확인~~ **완료**: parity 12/12 + cargo test 5 + pytest 5 | ✅ |

**✅ 달성: 12/12 패리티 PASS — v1.2 완전신뢰 상태 (2026-12-19, commits f5a375d + RNG fix)**

### Phase 4b: 운영 고도화 (2세션)

| 순서 | 작업 | 예상 시간 |
|---|---|---|
| 1 | GitHub push + Actions **완료** (2026-12-19): kamja8972/Sim-To-Real-RL push, CI run #2/#3 **success** (Windows+Ubuntu). run #1 실패(T3 `qt-engine.exe` 하드코딩 → Linux file-not-found) 수정 커밋 `b48e8b4`. Ubuntu에서도 T2 패리티 12/12·cargo test·pytest·T3 전부 통과 | ✅ |
| 2 | ~~`make demo` 단일 커맨드 풀사이클~~ **완료** (2026-12-19): Makefile `demo`/`demo-full`이 run_all.ps1 위임(단일 진실 공급원, data 타겟 GAP_DATASET 정합화), make 없는 Windows용 `scripts\demo.cmd` [-Full] 추가. 빠른 데모 12s / -Full 96s(PPO 학습 30s 포함, 재학습 모델로도 T3 diff=0) 전 단계 통과. -Full은 models/를 재학습하므로 실행 후 `git restore models/` 원복 확인 | ✅ |
| 3 | ~~deny(missing_docs)를 engine-cli로 확장~~ **완료** (2026-12-19): crate doc 보강 + `#![deny(missing_docs)]`, 빌드 검증 | ✅ |
| 4 | ~~부하 테스트~~ **완료** (2026-12-19): standard 20k eps → **12,891 eps/s** (286 trades/ep, 1.55s) / stress 5k eps → **498 eps/s** (3,108 trades/ep, 10.04s). Parquet·JSON·report 출력 정상, survival 100%, rayon 병렬 안정 | ✅ |

### Phase 4c: 기능 심화 (3세션+)

| 순서 | 작업 | 설명 |
|---|---|---|
| 1 | ~~멀티에셋 엔진~~ **완료** (E14 v1.3, 패리티 13/13) | 단일 자산 엔진을 N-자산으로 확장, 슬리브 간 공유 마진 |
| 2 | ~~실거래 연동~~ **완료** (`live-sync`/`live-rollback`) | 브로커 API → 체결 로그 → 자동 재학습 → ONNX 재배포 파이프라인 |
| 3 | ~~성능 최적화~~ **완료** (동적 배치 export·bisect 매핑·mmap) | ONNX 배치 추론, equity curve 병렬화(Rust rayon으로 기 충족), 메모리맵 데이터 로딩 |
| 4 | ~~계층형 RL~~ **완료** (E15 v1.4, **패리티 14/14** — Rust 미러 포함) | 레짐 상위 정책 + 하위 기술 선택, PPO upper-level training |
| 5 | ~~온라인 적응~~ **완료** (`live-sync` 확장: window/drift/auto-rollback) | rolling window 재학습, concept drift 감지, 자동 롤백 |

### Phase 4c-1 (멀티에셋 엔진) 진행 상태 — commit 42da724

- ✅ Stage A: E14 스펙(v1.3) + 설정 스키마(`episode.instruments`, `dummy_sine_multi`) +
  Python `MultiAssetRunner`(engine_multi.py, 451줄) + `write_multi_dataset` +
  멀티 CSV 라이터 + runner 디스패치 + 테스트(N=1 단일 모드 바이트 동일, N=2 공유 계좌) — 7 passed
- ✅ Stage B: Rust `engine_multi.rs`(619줄, engine-core) + types.rs `instruments` +
  golden.rs 멀티 디스패치(`run_parity_case_multi`) + golden **case13_multi2_shared_account**
  생성(make_golden이 data/multi2 멱등 생성) → **패리티 13/13 PASS**
  (case13: 2자산 공유 계좌 65 trades, Rust=Python 완전 일치) + cargo test 5 + pytest 7
- ✅ Stage C: CI 무수정 달성 — make_golden이 data/multi2를 자체 생성하므로
  기존 "Generate datasets + golden" 단계가 그대로 멀티 케이스를 커버한다

### Phase 4c-2 (실거래 연동) 완료

- `qtresearch/live/broker.py`: BrokerAdapter 인터페이스 + 결정론적 PaperBroker
  (per-fill 시드 파생, 상태 없음 → fetch_fills 순수 함수) + 범용 CsvBroker
- `qtresearch/live/pipeline.py`: `sync_and_deploy` — fetch → collect_fills →
  staging 재학습 → **홀드아웃 MAE 검증 게이트**(staged ≤ current×(1+tol) 아니면 보류) →
  버전 승격(vN+1 + manifest) + current/ 스왑 배포. `rollback` — 이전 버전 복원
- CLI: `live-sync` (paper|csv 브로커), `live-rollback`
- 테스트: 브로커 결정론·중복 제거, v1→v2 승격+롤백, 게이트 거부(tolerance=-10 결정론) — **10 passed**

### 위생 번들 (2026-12-19, 권장 순서 1+2)

- ✅ 러너 경고 정리: engine.rs dead 변수(last_fee/last_dq_exec)·불필요 mut 제거,
  engine-ort dead field(has_v2) 제거, engine-cli unused import/mut/dead field 제거
  → **cargo build 경고 0개** (회귀 없음: parity 13/13 + cargo test 5 유지)
- ✅ README.md 전면 갱신: CI 배지, 13케이스 패리티(멀티 E14 포함), 라이브 루프,
  현재 성능 수치, Phase 4a~4c-2 상태 테이블

### Phase 4c-5 (온라인 적응) 완료

- `sync_and_deploy` 확장: `window`(rolling 학습 윈도우 — 최근 N fill만 학습),
  `max_rejections` + `drift_threshold`
- **drift 감지**: 현재 모델의 홀드아웃 MAE ÷ 승격 시 baseline_mae 비율 > threshold
- **자동 롤백**: drift 감지 또는 연속 게이트 거부 ≥ max_rejections → 이전 버전 즉시 복원
  (카운터 리셋), 승격 시 baseline_mae 기록·거부 카운터 리셋
- 근본 수정: PaperBroker에 bar-anchored `px_path` 전달 — 라벨 |px_filled−bar_open|이
  slip을 추적 (기존: 브로커 워크 vs bars 불일치 노이즈가 drift 신호를 희석)
- CLI: `live-sync --window/--max-rejections/--drift-threshold`
- 테스트: rolling window n_train=40 검증, drift 감지→자동 롤백(v2→v1),
  연속 거부 2회→자동 롤백 — **13 passed**

### Phase 4c-3 (성능 최적화) 완료

- **동적 배치 export**: `train_exec_model`이 exec_model.onnx를 `dynamic_axes`로
  export → 배당 추론 1회 실행. shape-aware 폴백으로 기존 고정 (1,8) 모델도 로드
  (배치/행 루프 MAE 완전 일치 검증)
- **bisect 매핑**: fill-log → fill-bar 매핑을 정렬 ts 그리드 bisect로 교체
  (O(fills×bars) 선형 스캔 제거): 4,000 fills × 1,560 bars **0.204s → 0.093s**,
  로그·데이터가 커질수록 격차 확대 (100k × 78k: 선형 ~분 단위 → ~0.1s)
- **mmap**: dataio parquet 로딩 `memory_map=True`
- equity curve 병렬화는 Rust MC의 rayon 에피소드 병렬로 이미 충족
- pytest 13 passed (동적 배치 모델 입력 ['batch', 8] 확인)

### Phase 4c-4 (계층형 RL) 완료

- E15 스펙 (v1.4, Python 전용): 레짐 피처(7차원) → 라우터 ONNX argmax → K개 결정론적
  스킬(sine/chase/flat, 결정 시점마다 새 인스턴스) 선택, decision_interval 기본 20바
- `policies/hrl.py`: `UpperLevelEnv`(검증된 EpisodeRunner를 결정 간격으로 래핑하는
  gymnasium env, 보상 = 구간 Δequity − turnover 페널티) + `train_upper`(SB3 PPO
  Discrete) + 라우터 export(동적 배치) + `HierarchicalPolicy`(engine_ref 평가 정책)
- CLI: `train-upper` / policy type `hrl` (schema enum 추가)
- 테스트: 스킬 결정론, env 스모크, 학습→export→hrl 에피소드 엔디-투-엔디 결정론 — **16 passed**

### A1 (E15 Rust 미러 + case14) 완료 — 패리티 14/14

- `engine-ort/src/hrl.rs`: `HrlPolicy` — 라우터 ONNX(7 레짐 피처, 동적 배치) argmax로
  20바마다 스킬 선택 + 결정론적 스킬 공식(sine/chase/flat), `engine_core::engine::Policy` 구현.
  레짐 피처는 기존 `compute_features`(첫 6값) 재사용 + dd_norm
- golden **case14_hrl_router** (8 trades): 커밋된 `models/hrl_router` 라우터를
  양쪽이 로드 → **Rust HrlPolicy = Python HierarchicalPolicy 첫 실행에서 완전 일치**
- `train-upper`로 라우터 학습·커밋 (models/hrl_router: router.onnx + .data + manifest)
- 스펙 E15의 "Python 전용" 제한 해제 — E1~E15 전 스펙이 크로스언어 검증됨
- 회귀: cargo test 5 + pytest 16 유지

### A2 (engine-cli 멀티에셋 simulate/mc) 완료

- `engine-mc`: `make_multi_policy`(none | dummy_sine_multi) + `run_monte_carlo_multi`
  (rayon 병렬 공유 계좌 에피소드) + 자산별 분해 집계(`MultiAssetStats`/
  `aggregate_assets` — trades·turnover·fees·net flow)
- `engine-io output`: 멀티 trades/orders CSV 라이터(instrument_id 선두) + equity rows
- CLI: `simulate`/`mc`가 `episode.instruments` 설정 시 멀티 디스패치;
  mc 리포트에 **자산별 breakdown 테이블** + assets.json 출력
- `resolve_data_dir` 개선: configs/ 2레벨 경로 지원(specs/ 상위 탐색 —
  기존 단일 simulate의 잠재 버그 수정)
- 검증: simulate (65 trades, 양 자산 태깅, golden case13과 일치), mc 100 eps
  (8,035 eps/s, 자산별 3,100/3,400 trades), parity 14/14 + pytest 16 회귀 없음

### B1 (실거래 브로커 어댑터 — Binance Spot Testnet) 완료

- `qtresearch/live/binance.py`: `BinanceTestnetAdapter(BrokerAdapter)` —
  서명 GET /v3/myTrades (HMAC-SHA256), myTrades 행 → E11 fill 매핑
  (ms→ns, side, **E2 half-away 반올림**, 수수료 quote/base 분기 → sim minor),
  startTime strictly-after `since_ts` (중복 제거)
- 키는 환경변수(QT_BINANCE_API_KEY/SECRET)로만 공급 — 하드코딩·로그 출력 없음
- CLI: `live-sync --broker binance-testnet --symbol BTCUSDT --price-scale 100`
- 오프라인 테스트 6개 (매핑 2분기, 서명 HMAC golden, since_ms, 키 필수,
  build_broker 연결) — 네트워크 호출 없음, **22 passed**
- 비고: 실제 테스트넷 엔드포인트 호출은 API 키 필요(사용자 제공) — 매핑·서명은 오프라인 검증됨

### B2 (드리프트 감지 고도화 — PSI/CUSUM + 피처별 진단) 완료

- `qtresearch/live/drift.py` (신규): PSI(레퍼런스 분위수 bin, ε 스무딩, 상수
  레퍼런스는 2-bin 분할), 표준화 1-side CUSUM(k=0.5, h=5), 피처별 진단
  `feature_diagnostics`(8피처 표준 이름 자동 부여) + `summarize`
- `live/pipeline.py` 연동: 매 사이클 최신 fills vs 이전 fills 피처 진단 →
  `drift_report.json` 기록 + 리포트에 psi_max/drift_features 첨부
- 게이트 기여는 **옵트인**(`--psi-gate`): PSI > 임계(기본 0.25) 또는 CUSUM
  위반 시 롤백 사유 "psi_drift"/"mae+psi_drift" (기존 MAE 게이트 불변)
- 테스트 13개 신규 (PSI 정의 일치·이동·상수·부족표본, CUSUM 무/유 시프트,
  피처 진단 플래그, 파이프라인 리포트/게이트 온·오프) — **35 passed**

### B3 (멀티에셋 HRL — E14+E15 결합, E16 v1.5) 완료

- 스펙 E16 (engine_spec.md v1.5): **공유 라우터 1개**(레짐 7→K logits)를 N 자산이
  사용, 자산별 레짐 → (N,7) 배치 추론 → 행별 argmax → 자산별 스킬(옵션 리셋),
  계좌 dd 공유. 학습은 UpperLevelEnvMulti(관측=자산별 레짐 평균, 행동=Discrete(K)
  → 모든 자산 적용, 보상=계좌 Δequity−턴오버 패널티)
- `policies/hrl_multi.py` (신규, 214줄): regime_vector_multi,
  MultiHierarchicalPolicy, UpperLevelEnvMulti, train_upper_multi
  (manifest에 type: hrl-multi)
- 연결: runner.py multi 분기에 policy.type="hrl-multi", CLI train-upper-multi,
  sim_config 스키마 policy.type enum에 hrl-multi 추가
- **E16.4 N=1 동등성 검증**: 같은 커밋된 라우터(models/hrl_router)로 단일 E15 vs
  hrl-multi(N=1) → summary/trades/orders 동일
- 테스트 5개 신규 (레짐 벡터/자산별 라우팅 스텁/N=1 동등성/상위 env 스모크/
  엔드투엔드 학습+배포) — **40 passed**
- 비고: v1.5 Python 전용 — Rust 미러·골든 케이스는 후속 (패리티 14/14 유지)

### C1 (engine.rs 분할 리팩터) 완료

- `engine-core/src/engine.rs` 824줄 → **509줄** + 모듈 5개 추출 (공개 경로 보존):
  - `engine/math.rs` (39): DAY_NS, trunc_toward_zero, round_half_away_pos,
    value_per_lot, percentile (pub(crate) 승격 — run_episode가 사용)
  - `engine/records.rs` (118): Order, Trade, Summary, EpisodeResult (순수 구조체)
  - `engine/obs.rs` (68): features_at_fill, Obs
  - `engine/policy.rs` (48): Policy 트레이트 + NoPolicy/DummySine/DummyChase
  - `engine/scenario.rs` (71): Scenario, scenario_draws (pub(crate))
- engine.rs는 run_episode 오케스트레이터 + `pub use` 재-export — 모든 외부 경로
  (`engine_core::engine::*`, engine_multi의 `crate::engine::*`) 불변 → 의존 크레이트 무수정
- 검증: cargo check 0 경고, cargo test 5 passed (t2_all_golden 포함),
  release 빌드 0 경고, **CLI parity 14/14 전부 PASS**

### E16 Rust 미러 + golden case15 (멀티 HRL 크로스언어 패리티) 완료

- `engine-ort/src/hrl_multi.rs` (신규, 137줄): `MultiHrlPolicy` — E16.1 그대로
  미러링: 자산별 레짐(per-asset compute_features 6값 + 계좌 공유 dd_norm)을
  (N,7) 배치 1회 추론 → 행별 first-max argmax → 자산별 스킬(옵션 리셋) → a_vec.
  커밋된 models/hrl_router 매니페스트(E15 형식 호환) 재사용
- golden.rs multi 디스패치에 `hrl-multi` 추가 (repo root 경로 해석)
- golden case15 (`specs/parity/case15_multi_hrl/`): data/multi2 2자산 + 공유
  라우터(models/hrl_router) + policy.type=hrl-multi — expected는 Python 참조
  (MultiAssetRunner + MultiHierarchicalPolicy, seed 42)가 생성, 82 trades/1560 bars
- types.rs Bars에 `#[derive(Clone)]` 추가 (정책이 bars 사본 소유 — 무해한 개선)
- make_golden.py에 MULTI_HRL_SIM_TOML + case15 엔트리 (재생성 가능)
- 검증: cargo test 5 passed (t2가 15 케이스 전부 실행), **CLI parity 15/15 PASS**,
  release 0 경고, pytest 40 passed

### C2 (Python 체결 로직 통합 리팩터) 완료

- engine.py/engine_multi.py의 체결 스캔 중복(~90줄 × 2) 제거 — **순수 코드 이동**:
  - `engine.py`에 모듈 함수 추출: `_fill_one_order(r, p, i)` (§E4 주문당 체결
    스캔 — i=None 단일 / i=자산 인덱스 멀티, 접근자 4곳만 분기: 바 배열·
    position·instrument_id·L2 처리) + `_vol_switch_draw(r)` (§E8 바당 1 draw)
  - engine.py 537→577줄, engine_multi.py 452→368줄 — Rust 레이아웃과 동일
    (engine_multi가 engine의 공유 헬퍼를 import)
- `_apply_action`은 통합 제외 — shared-margin 구조가 구조적으로 상이 (E14.3-6)
- 검증: **리팩터된 Python으로 15개 골든 전체 재생성 → expected 바이트 동일
  (diff 0)**, pytest 40 passed (N=1 동등성 포함), CLI parity 15/15 PASS

### D1 (CI 성능 회귀 게이트 — mc eps/s 임계치) 완료

- `engine-mc/tests/perf_gate.rs` (신규): 단일/멀티 mc 처리량 게이트 —
  case1(단일, data/tiny)·case13(멀티, data/multi2) 설정으로 300 eps × 3배치,
  **best-of-3 eps/s**가 임계치 미달 시 실패 (실측치 출력)
  - 단일 기준: 로컬 release ~150k eps/s → 임계치 20,000 (약 1/8)
  - 멀티 기준: 로컬 release ~12k eps/s → 임계치 2,000 (약 1/6)
  - 여유 설계: CI 러너가 2~3x 느려도 플레이크 없음, 수 배급 대형 회귀 시 실패
- CI 연결: 워크플로 수정 불필요 — 기존 `cargo test --release` 스텝에서 양쪽
  OS 매트릭스에 자동 실행 (engine-io dev-dependency 추가로 config/bars 로드)
- 게이트 작동 입증: 의도적으로 높은 임계치에서 2개 게이트 모두 실패 확인 후 캘리브레이션
- 검증: cargo test --release **7 passed** (기존 5 + 게이트 2), pytest 40,
  CLI parity 15/15 — 회귀 없음
- **CI 실패·수정 (afcbc49, run 51679144883)**: ubuntu cargo-tests 스텝 실패 —
  mc 처리량이 rayon 워커 수(코어)에 비례하는데 고정 임계치(20k/2k)는 CI 러너
  (2~4 vCPU, 로컬 12코어)를 커버하지 못함 → **코어 스케일링 임계치로 재설계**:
  floor = per-core 기준(단일 12.5k / 멀티 980 eps·core, 12코어 실측) ×
  available_parallelism() × 0.25 마진 (러너 per-core 속도 편차 0.4~0.7x 흡수,
  대형 회귀는 여전히 실패). 게이트 출력에 cores·측정치·floor 표기

### D2 (docs/ 구축) 완료

- `docs/architecture.md` (신규): 듀얼 엔진 패리티 구조, Rust 크레이트 그래프,
  §E3 이벤트 루프(순서 고정), E15/E16 HRL, 라이브 파이프라인 — mermaid 5종 +
  크레이트 책임 표 + 디렉터리 가이드 + 검증 명령 요약
- `docs/spec_map.md` (신규): engine_spec E1~E16·data_spec D1~D5·portfolio 스펙을
  Python/Rust 코드와 검증에 매핑한 표 + 골든 케이스 15종 인벤토리 +
  Rust(7)/Python(40) 테스트 인벤토리
- README: docs 링크 삽입 + 디렉터리 트리 갱신 (E1~E16, docs/)

## 5. 핵심 설계 결정 기록

| 결정 | 이유 |
|---|---|
| 정수 고정소수점 (tick/lot/minor) | 크로스 언어 패리티의 전제 — 부동소수 오차 제거 |
| splitmix64 + Box-Muller 명세 고정 | RNG 스트림의 언어 독립적 재현성 보장 |
| EpisodeRunner 상태머신 | 학습(env)과 평가(run_episode)가 하나의 검증된 엔진 공유 |
| 리스크 레이어 = 행동공간 밖 | 정책이 한도를 학습적으로 우회하는 것 차단 (논문 "휠리바 격리") |
| 기술 분해 + 상태 분포 겹침 | 단일 거대 정책보다 검증·디버깅 용이 (논문 §Discussion) |
