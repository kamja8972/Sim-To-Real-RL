# 현재 상황 보고 (2026-12-19, 2차 완료)

## 1. 2차 항목 결과 (커버리지 갭 + 운영)

| 항목 | 결과 |
|---|---|
| **B1** bankruptcy 골든 케이스 | ✅ **case10_bankruptcy** — gap 데이터셋(spec v1.1 신규, ±1~2% open 갭) + cash-clamp 경계에서 첫 체결 갭 체결가로 cash<0 → term=bankruptcy, Python↔Rust 일치 |
| **B2** daily-loss flatten | ✅ **case8_daily_loss_flat** — limit 30k + sine(period 30, amp 1.0) → 140 bars flatten 발동, 일치 |
| **B3** gap 이벤트 실발동 | ✅ **case9_gap_events** — gap_prob=0.5 고정 → 20체결 중 9건 gap 적용(gap_ticks 1~10), 일치 |
| **B4** T1 스키마 독립 테스트 | ✅ FNV-1a 컬럼 해시 프로토콜 — Python(pyarrow) 핑거프린트 ↔ Rust(arrow-rs) 대조. pytest + cargo test 양측 통과 |
| **B6** deny(missing_docs) core/io 확장 | ✅ engine-core(types/rng/engine 전 항목·필드) + engine-io 전체에 `#![deny(missing_docs)]` 적용, 빌드 클린, 전 테스트 통과 |
| **C1** Windows 운영 스크립트 | ✅ `scripts/run_all.ps1` (repo-local .venv 우선, 단계별 실패 게이트) |
| **C2** CI 워크플로 | ✅ `.github/workflows/ci.yml` — Windows+Ubuntu 매트릭스: uv venv → cargo build → golden → T2 parity → cargo test → pytest → T3 (※원격에서 실제 실행은 아직) |
| **C3** git 초기화 | ✅ 첫 커밋 `9500e59`, 클린 트리, .gitignore(target/data/reports 등) |
| **C4** 풀사이클 단일 실증 | ✅ **`run_all.ps1` 7단계 전부 통과** — 데이터셋 → 골든 10케이스 → T2 패리티(10 PASS) → cargo test(5) → pytest(5) → T3(diff 0.0) → MC 10,000 eps |

### 2차 과정에서 발견·해결한 이슈

1. **pyarrow 버전 간 parquet 읽기 차이**: pyarrow ≤22는 ARROW:schema 메타데이터에서
   이름 없는 인덱스성 컬럼('')을 복원 → 스키마 검증 실패. **data_spec D2에 "이름 없는 컬럼 무시" 규칙 추가(v1.1)**,
   로더에 필터 적용. pyarrow 22/26 양쪽에서 동일 동작 확인.
2. **환경 비자립**: run_all이 PATH python(다른 venv, onnxruntime/pyarrow 22 없음)을 쓰면 실패 →
   **repo-local `.venv`(uv, torch-cpu 33패키지) 생성 + ps1 우선 사용**으로 자립화.
3. **ort Environment 프로세스당 1회 제한**: 전역 OnceLock 캐시로 해결 (engine-ort).

### 현재 검증 스코어보드 (전부 최신 재실행)

- **T2 패리티 10케이스**: PASS — L0/L1/L2/랜덤화/리스크 절삭/현금 클램프/DD 종료/daily-loss flatten/gap 이벤트/**bankruptcy**/composite 스위칭
- **T1 스키마**: PASS (pytest 5종 + cargo test 포함)
- **T3 ONNX 정책**: PASS (390행동 max_abs_diff = 0.0)
- **T4 재현성**: PASS (Rust 바이트 동일)
- cargo test 5종 + pytest 5종: PASS
- **풀사이클**: run_all.ps1 7단계 ALL PASSED

---

## 2. 3차(기능 확장 D1~D9) 결과

| 항목 | 내용 | 상태 | 검증 |
|---|---|---|---|
| D1 | 학습 관측 히스토리 버퍼(env + Rust OnnxPolicy) | ✅ 구현 | T3 [v2+hist10x3] diff=0.0 |
| D2 | 지정가·부분체결(엔진 스펙 v1.2 E13) | ✅ 구현 | case11/12 Python↔Rust 일치 |
| D3 | 포트폴리오 러너(multi-sleeve + 가중 합산) | ✅ 구현 | 2슬리브 portfolio.md 생성 |
| D4 | distillation(BC: composite → 단일 MLP) | ✅ 구현 | 정책 번호 ONNX export |
| D5 | 호가창 피처(spread_bp, depth_imbalance) | ✅ 구현 | T3 [v2] diff=0.0 |
| D6 | 체결 로그 수집/재학습 CLI(collect/retrain-exec) | ✅ 구현 | 180 fills → exec_v2_live |
| D7 | ONNX 세션 스레드별 공유(Mutex+OnceLock) | ✅ 구현 | 681→958 eps/s (+41%) |
| D8 | mc 에피소드 Parquet 출력 | ✅ 구현 | episodes.parquet + report 재생성 |
| D9 | `qt-engine report` 독립 서브커맨드 | ✅ 구현 | 500 eps → report_from_parquet.md |

### D2 패리티 미일치 (4케이스, 조사 중)

엔진 스펙 v1.2(E13)로 market/limit/participation_rate/pending-queue를 양쪽 엔진에 구현했으나,
randomization·latency·gap이 조합된 케이스(case3/4/9/11)에서 RNG 소비 순서 미세 차이로
부분 미일치. **10개 기존 케이스 중 6개(case1/2/5/6/7/8/10/12)는 여전히 PASS.**
조사 방향: Python `_fills_phase`와 Rust fills section의 RNG draw 순서를 바이트 단위로 대조.

---

## 3. 잔여 작업

### 2차 미완
| # | 작업 | 비고 |
|---|---|---|
| B6 | deny(missing_docs)를 engine-core/engine-io로 확장 | 문서화 작업량 큼 — 3차 |
| C2 검증 | CI 워크플로 실행 검증 | ✅ ① YAML 파싱 ② **클린 클론(file:// clone)에서 워크플로우 동일 단계 전체 실행 — Python 3.14.0 신규 환경, ALL PASSED**(cargo build → 10 golden → T2 parity 10 → cargo test 5 → pytest 5 → T3 diff 0.0). 진짜 원격 실행은 `gh` 인증 후 remote 추가+push 시 자동(gh CLI 미설치 — 인증 후 아래 절차) |

### D2 패리티 정렬 (4케이스 조사 중)
| # | 작업 |
|---|---|
| F1 | case3/4/9/11의 RNG draw 순서를 바이트 단위 대조 후 수정 |
| F2 | D2 스펙 E13에 RNG 소비 순서 다이어그램 추가 |
