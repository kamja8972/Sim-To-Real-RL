# 현재 상황 보고 및 미구현 작업 목록 (2026-12-19, 1차 완제품 마무리 이후)

## 1. 현재 상황 — 1차(완제품 마무리) 완료

### 1.1 1차 항목 결과

| 항목 | 결과 |
|---|---|
| A3 `research/pyproject.toml` | ✅ hatchling 패키징 + editable 설치 + `[project.scripts]` |
| A2 `qtresearch` CLI | ✅ prepare/train/export/evaluate/exec-model/t3 — evaluate·t3 스모크 통과 |
| B5 set_mode 훅 복원 | ✅ Python run_episode에 E10 훅 복원(Rust와 동일 순서: act→set_mode) |
| B5 composite 골든 | ✅ **case7_composite_ddswitch(74 trades) Python↔Rust 완전 일치** — Rust 특징 빌더가 Python과 비트 일치함을 검증 |
| A1 Rust MC ONNX 정책 | ✅ ppo_v1 정책으로 1,000 eps 실행(681 eps/s), OnnxPolicy/Composite이 engine-ort에 상주, 특징 빌더 내장 |
| A4 cargo 자동화 테스트 | ✅ `engine-io/tests/parity_golden.rs` — T2 전체(7케이스) + T4 재현성 → `cargo test --release` 4 passed |
| A8 경고·문서 강제 | ✅ 빌드 경고 0개, engine-ort·engine-mc에 `#![deny(missing_docs)]` 적용(전 필드 문서화) |

### 1.2 검증 스코어보드 (전부 최신 재실행)

- RNG known-answer (cargo test): PASS
- **T2 엔진 패리티 7케이스** (L0/L1/L2, 랜덤화, 리스크 절삭, DD 종료, composite 스위칭): PASS — 정수 100%
- **T3 ONNX 정책 패리티** 390행동: PASS (max_abs_diff = 0.0)
- **T4 재현성**: Python 시맨틱 동일 / Rust 바이트 동일 (cargo test 포함): PASS
- pytest 4종: PASS / cargo test 4종: PASS
- 신규 검증: **A1** — Rust 몬테카를로가 학습 ONNX 정책으로 1,000 에피소드 실행 리포트 생성

### 1.3 신규 산출물

- `research/pyproject.toml`, `research/src/qtresearch/cli.py`, `research/src/qtresearch/tools/`
- `engine/crates/engine-ort/src/lib.rs` — OnnxPolicy(특징 빌더)+Composite+전역 ORT Environment 캐시
- `engine/crates/engine-io/tests/parity_golden.rs`
- `models/dummy_base`, `models/dummy_risk_off` (E10 스위칭 테스트용 결정론 ONNX 정책)
- `specs/parity/case7_composite_ddswitch`
- `configs/sim_onnx_tiny.toml`, `reports/mc_ppo_v1`

---

## 2. 미구현 작업 목록 (잔여)

### B. 검증 커버리지 갭 (2차 권장)

| # | 작업 | 비고 |
|---|---|---|
| B1 | bankruptcy 종료 골든 케이스 | 과거 버그 회귀 테스트 |
| B2 | daily-loss flatten 트리거 골든 케이스 | 구현됨, 트리거 케이스만 추가 |
| B3 | gap 이벤트 실발동 골든 케이스 | gu<gap_prob 경로 검증 |
| B4 | T1 독립 자동 테스트 | 동일 parquet 양쪽 파싱 대조 |
| B6 | `#![deny(missing_docs)]`를 engine-core/engine-io로 확장 | 현재 engine-ort/mc만 적용 |

### C. 운영·품질 (2차)

| # | 작업 |
|---|---|
| C1 | Windows용 make 대체 스크립트(scripts/run_all.ps1) |
| C2 | CI 파이프라인(uv sync + cargo build + parity + pytest + t3 게이트) |
| C3 | git 초기화 + 첫 커밋 + lock 파일 커밋 |
| C4 | `make demo` 단일 커맨드 풀사이클 실증 |

### D. 기능 확장 (v2 후보 — 변동 없음)

| # | 작업 |
|---|---|
| D1 | 학습 관측에 히스토리 버퍼(논문 30×stride 3) |
| D2 | 지정가 주문·부분체결·아이스버그 |
| D3 | 멀티에셋 + 포트폴리오 최적화 |
| D4 | 계층형 RL(레짐 상위 정책), distillation |
| D5 | 온라인 적응/호가창 피처 |
| D6 | 소액 실거래 체결 로그 수집기 + 원커맨드 재학습 |
| D7 | 성능 2배 최적화 (100만 eps ≤ 30분) — 현재 ONNX 정책 MC 681 eps/s(에피소드당 세션 로드 포함), 세션 공유 시 대폭 개선 여지 |
| D8 | mc 에피소드 결과 Parquet 출력 (현재 JSON) |
| D9 | `qt-engine report` 독립 서브커맨드 |

### 권장 실행 순서

**2차**: B1→B2→B3→B4 → B6 → C1~C4
**3차**: D1 → D6 → D7(D8 포함) → D4/D5 → D9
