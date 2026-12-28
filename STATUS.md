# 현재 상태 (v1.5, 2026-12-19)

논문 「Heavy Metal Acrobatics」(Science Robotics, 2026)의 sim-to-real RL 레시피를
퀀트 트레이딩에 이식한 **Python(연구) × Rust(검증) 듀얼 완제품**.
상세 진행 기록은 [docs/changelog.md](docs/changelog.md), 아키텍처는
[docs/architecture.md](docs/architecture.md), 스펙↔코드 매핑은 [docs/spec_map.md](docs/spec_map.md).

## 1. 현재 기준선 (v1.5)

| 항목 | 값 |
|---|---|
| 골든 패리티 | **15/15 PASS** (case1~case15, E1~E16 전 영역) |
| cargo test --release | **7 passed** (rng 2, t1, t2 전 케이스, t4, D1 성능 게이트 2) |
| pytest | **40 passed** (9 파일: 재현성·멀티·HRL·라이브·드리프트·브로커 등) |
| 빌드 경고 | 0 (cargo clippy 레벨 + `#![deny(missing_docs)]`) |
| 스펙 | engine_spec **E1~E16 (v1.5)**, data_spec D1~D5, portfolio_spec (v2) |
| CI | Windows + Ubuntu 매트릭스 green (패리티·테스트·데이터 생성·T3) |
| 커밋 | 34 (9500e59 → 8741c0c), 클린 트리 |

## 2. 마일스톤 요약

| 마일스톤 | 커밋 | 요약 |
|---|---|---|
| M0~M5, D1~D9 (초기 완제품) | 9500e59→331dd4a | 명세·듀얼 엔진·PPO→ONNX·MC·실행모델·CI — T2 12/12 |
| Phase 4b (운영 고도화) | a63c25d, 3e9647f | make demo/demo-full, 부하 테스트 12,891 eps/s |
| Phase 4c-1~5 | 42da724→17b23f8 | E14 멀티엔진, 라이브 파이프라인, 성능 최적화, E15 HRL, 온라인 적응 |
| A1 / A2 | ece1706, f874120 | E15 Rust 미러(case14), engine-cli 멀티 simulate/mc |
| B1 / B2 / B3 | 26d1fd0, 642279d, 9209064 | Binance 테스트넷 어댑터, PSI/CUSUM 드리프트, E16 멀티 HRL |
| C1 / C2 | dee0433, a274d86 | Rust/Python 리팩터 (골든 재생성·패리티로 동작 불변 검증) |
| E16 Rust 미러 | 71dc3d4 | golden case15 → **패리티 15/15** |
| D1 | afcbc49 + 1d888e7 | CI 성능 게이트(코어 스케일링 임계치) |
| D2 | 8741c0c | docs/ (아키텍처 mermaid + 스펙↔코드 매핑) |

## 3. 핵심 설계 결정 기록

| 결정 | 이유 |
|---|---|
| 정수 고정소수점 (tick/lot/minor) | 크로스 언어 패리티의 전제 — 부동소수 오차 제거 |
| splitmix64 + Box-Muller 명세 고정 | RNG 스트림의 언어 독립적 재현성 보장 |
| EpisodeRunner 상태머신 | 학습(env)과 평가(run_episode)가 하나의 검증된 엔진 공유 |
| 리스크 레이어 = 행동공간 밖 | 정책이 한도를 학습적으로 우회하는 것 차단 (논문 "휠리바 격리") |
| 기술 분해 + 상태 분포 겹침 | 단일 거대 정책보다 검증·디버깅 용이 (논문 §Discussion) |
| 골든 재생성 대조 검증 | 리팩터는 커밋된 expected를 Python으로 재생성해 diff 0으로 동작 불변 입증 (C2) |
| 성능 게이트 = 코어 스케일링 임계치 | mc 처리량이 rayon 워커 수에 비례 — 러너 코어 수에 자기 보정 (D1) |

## 4. 다음 단계

- ~~D4 스펙 영문화~~ → **완료 (2026-12-27, 아래 D4 섹션)**
- v2 후보: 실측 데이터 연동, 포트폴리오 백테스트 확장, HRL 라우터 재학습 자동화,
  E16 MC 배치 CLI

릴리스 노트: [docs/release_v1.5.md](docs/release_v1.5.md)

## 5. CI 안정화 기록 (2026-12-19)

- D1 성능 게이트가 ubuntu 러너에서 간헐 실패 (8741c0c: 마크다운 전용 커밋인데도
  cargo-tests 스텝 실패, T2 parity는 통과). 동일 코드에서 1d888e7 통과 → 8741c0c
  실패 = 마진 0.25가 러너 간 변동을 커버하지 못한 플레이크.
- 강화: 마진 0.15, 배치 5회, 배치당 에피소드 증가(단일 2,000/멀티 500) —
  동일 머신에서도 측정치가 실행마다 크게 요동(150k→45k eps/s)함을 확인해
  floor-level 스모크 게이트 성격을 명확히 함 (수 배급 회귀 포착용).

### D4 (스펙 영문화 + E15/E16 헤더 정리) 완료

- `specs/engine_spec.md` (315→342줄), `specs/data_spec.md` (95→104줄),
  `specs/portfolio_spec.md` (30→33줄) — **영문 캐노니컬 버전**으로 전환.
  모든 수식·섹션 ID(E1~E16/D1~D5)·코드 참조는 원문 그대로.
- **E15/E16 헤더 정리**: "Python 전용" 표기 제거 → "Rust mirror verified:
  engine-ort/src/hrl.rs·hrl_multi.rs + golden case14/case15" 명시 (E15는 A1,
  E16은 E16 Rust 미러 작업에서 검증됨). 변경 이력에 v1.5.1 추가(번역+상태 갱신).
- 한국어 원본(v1.5 스냅샷, 커밋 87348d1 기준)은 `docs/ko/`에 보존
  (engine_spec 315/ data_spec 95/ portfolio 30줄 + README).
- docs/spec_map.md 비고 갱신 (영문 캐노니컬 안내).
- 검증: 수식·키워드 감사 23/23 (splitmix64 상수, E5 수식, E8 draw 순서, E14
  레버리지 부등식, E16 배치 추론 등), pytest 40 passed, CLI parity 15/15 —
  스펙 .md를 파싱하는 코드가 없어 회귀 없음.

### 실측 데이터 연동 — exec model 재학습 고도화 (v2) 완료

- **소스 인식 재학습**: fill log의 `source` 컬럼(기록만 되고 학습에 미사용이었음)을
  연결 — `ingest.load_fill_rows(sources, window)` 소스·윈도우 필터,
  `train_from_fill_log(sources=, window=)`, CLI `retrain-exec --sources/--window`.
- **가중 학습**: `model.train_exec_model(w=)` — weighted MSE (가중치 mean 1.0
  정규화로 lr 스케일 유지), 기본 None(기존 동작 유지).
- **합성 프리트레이닝 블렌딩**: `model.blend_synthetic(live, syn, weight)` — 라이브
  학습 윈도우에 합성 프리트레이닝 샘플을 상대 가중치로 혼합 (소표본 과적합·망각 방지).
  **홀드아웃/게이트는 실측 전용 유지** (버전 간 게이트 비교 가능성 보존).
  `live-sync --synthetic-npz ... --synthetic-weight ...` (npz는
  `exec-model --save-xy`로 생성). 기본 off — 기존 동작 유지.
- **Provenance**: 배포 exec manifest에 `training: {n_live_train, n_synthetic,
  synthetic_weight, epochs}` 기록, promoted 리포트에도 노출
  (n_train은 실측 학습 수 유지 — 블렌딩 시 n_synthetic 분리 보고).
- **변환기 중복 제거**: `ingest.log_rows_to_xy` 공유 변환기로 pipeline._log_to_xy와
  train_from_fill_log의 중복 제거 (pipeline은 위임).
- 검증: 신규 테스트 5개 (레이블, 소스/윈도우 필터, 블렌드 가중치, weighted 학습+
  manifest provenance, 파이프라인 통합) — **pytest 45 passed**, CLI parity 15/15.

### HRL 라우터 재학습 자동화 (v2) 완료

- `live/router_pipeline.py` (신규): `refresh_router` — E16 라우터 주기 리프레시:
  ① PPO 후보 학습(`train_upper_multi`, seed+router_version으로 탐색 변화)
  ② **동일 결정론 시드**로 현행·후보 라우터 평가 (멀티 에피소드 mean return_bp)
  ③ not-worse 게이트 (cand ≥ cur − tolerance bp) 통과 시 `r<N>/ + current/` 버전 배포
  (첫 사이클은 부트스트랩 무조건 배포), 실패 시 staging 정리 + 유지.
  상태는 `state.json` {router_version, history} — exec 배포와 독립 디렉터리.
- **live-sync 통합**: `--router-config/--router-steps/--router-episodes/--router-interval/--router-tolerance/--router-seed/--router-deploy-dir`
  (steps=0 기본 — 기존 동작 유지; 설정 시 LIVE_SYNC 뒤 ROUTER_SYNC 실행).
- 참고: 라우터 학습은 시뮬레이터 기반(E16 UpperLevelEnvMulti) — 실측 fill은
  exec model 재학습(이전 섹션)이 담당하고 라우터는 주기적 시뮬레이션 리프레시로 갱신.
- 검증: 신규 테스트 2개 (부트스트랩 배포 + 게이트 방향/강제 kept + 상태 일관성)
  — **pytest 47 passed**, CLI parity 15/15.

### 라우터 롤백 명령 (v2) 완료

- `router_pipeline.rollback_router(deploy_dir)`: exec 롤백(pipeline.rollback) 미러링 —
  history의 이전 버전(`r<N>`)을 `current/`로 재배포, state 갱신
  (router_version 감소, history pop). history < 2면 `no_rollback_available`,
  버전 디렉터리 누락 시 `missing_version_dir`.
- CLI: `router-rollback --deploy-dir models/hrl_live` (기본값은 라우터 배포 디렉터리).
- 검증: 신규 테스트 2개 (마커 manifest로 v2→v1 내용 되돌림 검증, no-history 케이스)
  — **pytest 49 passed**, CLI parity 15/15.

### 포트폴리오 백테스트 확장 (v2) 완료

- `run_portfolio` 재구성: 슬리브별 **single/multi 자동 감지** — 설정에 `instruments`
  가 있으면 E14 공유 계좌 MC(`run_monte_carlo_multi`)로 실행하고 자산별 분해
  (`sleeve_i/assets.json` + 슬리브 리포트에 Per-asset 테이블)를 산출.
  포트폴리오 테이블에 `mode` 컬럼 추가 (single/multi).
- plan의 ONNX policy override는 단일 슬리브 전용 (멀티 슬리브는 config 정책 사용 —
  설정 시 명확한 에러). repo root 해석 견고화 (specs/ 조상 탐색 — 상대 경로 plan 지원).
- 스펙(portfolio_spec, 영문 캐노니컬) 갱신: 멀티 슬리브 동작·제한 사항 문서화 (v1.5.1).
- 검증: CLI 스모크 — 혼합 플랜(단일 sim_l0_tiny + 멀티 case15 hrl-multi, 각 30 eps):
  mode 컬럼 확인, 멀티 슬리브 자산별 분해(1: 1,140 / 2: 1,320 trades), 가중 평균
  −9.32 bp, 회귀 없음 (pytest 49, parity 15/15). 산출물: `reports/portfolio_multi/`.

### ONNX 세션 캐시 (v2) 완료

- D7의 스레드 로컬 세션 캐시(`cached_session`, rayon 워커별 세션 1회 로드)를
  **HrlPolicy·MultiHrlPolicy에도 연결** — 기존에는 OnnxPolicy만 캐시를 사용하고
  HRL 정책들은 에피소드마다 router.onnx를 재로드했다.
- MultiHrlPolicy의 세션 필드를 `Arc<OnnxSession>`으로 전환 (HrlPolicy와 동일 패턴),
  로더는 `cached_session` 경유 (키 = 모델 경로).
- **성능**: hrl-multi mc (case15 설정, 12코어 release) — 8 eps 54 → **121 eps/s**,
  100 eps **1,088 eps/s (0.09s)** — 에피소드당 라우터 로드 비용 제거로 배치가
  커져도 처리 시간이 거의 평탄 (스레드당 1회 로드로 상각).
- 검증: 신규 테스트 `session_cache.rs` 2개 (동일 경로 → 동일 Arc 히트 + 동일 추론,
  다른 경로 → 분리 세션 + 동일 가중치 추론 — router.onnx의 **외부 데이터 파일**
  (router.onnx.data)까지 복사해야 로드됨을 확인), 전체 **cargo test --release
  10 passed** (t2 case14/15가 캐시 경유 추론 결과를 검증), CLI parity 15/15.

### E16 MC 배치 CLI (v2) 완료

- `engine-mc::make_multi_policy` 확장: `policy.type = "hrl-multi"` 지원 —
  `engine_ort::hrl_multi::MultiHrlPolicy` (공유 라우터, (N,7) 배치 추론).
  시그니처가 bars_list/insts/model_repo를 받도록 확장 (정책 경로는 repo root
  기준 해석 — `specs/parity/<case>/` 설정도 지원, specs/ 조상 탐색).
- `run_monte_carlo_multi`에 model_repo 전달, CLI `simulate`/`mc` 멀티 브랜치 갱신.
- 검증: 신규 테스트 `e16_hrl_multi_mc_runs_and_is_deterministic` (양 자산 거래 +
  동일 시드 결정론) — **cargo test --release 8 passed**, CLI 스모크
  (`mc --config specs/parity/case15_multi_hrl/sim.toml --episodes 8`):
  82 trades/episode (Python case15 기대치와 일치), 양 자산 분해, 리포트 산출
  (`reports/mc_hrl_multi/`). 참고: 이 설정은 randomization이 없어 에피소드 간
  분산이 없음 (p05=p95) — MC 변동은 randomization.toml에서 온다.
