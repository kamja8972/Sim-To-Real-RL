# Sim-to-Real RL Quant Trading System

[![CI](https://github.com/kamja8972/Sim-To-Real-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/kamja8972/Sim-To-Real-RL/actions/workflows/ci.yml)

> 원천 논문 「Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders」
> (Science Robotics, 2026)의 sim-to-real RL 레시피를 트레이딩에 이식한 듀얼 완제품.
> **Python(연구 스튜디오) × Rust(검증 엔진)** — 공통 데이터 규격 + 거래 엔진 명세 공유.

## 핵심 아이디어

두 언어가 같은 스펙을 독립 구현하고, 정수 고정소수점 원장(tick/lot/minor) + 고정 RNG 스트림
(splitmix64 + Box-Muller)으로 **크로스 언어 패리티를 강제**합니다.
같은 시드 → 같은 체결 → 같은 원장. 현재 **13개 골든 케이스**에서 정수 필드 100% 일치
(float 지표 상대오차 ≤ 1e-9), GitHub Actions(Windows + Ubuntu)에서 매 push 재검증.

## 아키텍처

```
specs/            공유 명세 (원진실): engine_spec.md(E1~E16), data_spec.md, schemas/, parity/
research/         Python 완제품: 데이터 준비, PPO 학습, ONNX export, 실행모델, 라이브 파이프라인
engine/           Rust 완제품: 결정론 엔진(단일/멀티), rayon 몬테카를로, ONNX 추론, parity/mc CLI
configs/          TOML 설정 (sim_config, randomization)
data/             샘플 데이터셋: tiny / standard / stress / gap / multi2 (생성 스크립트 산출물)
models/           정책 번들(policy.onnx+manifest), 실행 모델, 버전별 라이브 배포(models/exec_live/)
reports/          몬테카를로 리포트
scripts/          run_all.ps1 (풀사이클), demo.cmd (make 불필요 진입점)
docs/             아키텍처 다이어그램(mermaid) + 스펙↔코드 매핑
```

두 완제품의 유일한 접점: (a) 공통 파일 규격, (b) `specs/engine_spec.md`, (c) 골든 패리티 테스트.
서로를 import/link하지 않는다.
상세 문서: [docs/architecture.md](docs/architecture.md) (아키텍처 다이어그램) ·
[docs/spec_map.md](docs/spec_map.md) (스펙↔코드 매핑).

## 논문 → 시스템 매핑

| 논문 | 본 시스템 |
|---|---|
| 실측 기반 작동기 모델 (히스토리→t+Δ 휠속) | 체결 로그 기반 실행 모델 (features→slip ticks, L2) |
| 도메인 랜덤라이제이션 | fee/slip/latency/레짐 시나리오 샘플러 (§E8) |
| 보상 커리큘럼 | 턴오버·행동 변화율 페널티 램프 |
| 기술 분해+스위칭 | 베이스/리스크오프 ONNX 정책 + TOML 스위칭 (§E10) |
| 1000개 랜덤 환경 평가 | Rust 몬테카를로 + 생존율/DD 분위수 리포트 |
| 안전장치 학습 격리 | 리스크 레이어 = 행동공간 밖 강제 계층 (§E6) |

## 빠른 시작

전제: Rust toolchain, Python 3.11+, [uv](https://docs.astral.sh/uv/).

```cmd
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e "research[dev]"

scripts\demo.cmd          # 전 파이프라인 데모 (~12s): 데이터 → golden 13케이스 →
                          #   빌드+패리티 13/13 → cargo test → pytest → T3 → MC 10k
scripts\demo.cmd -Full    # + PPO 학습(~30s) 포함 (~96s)
```

Linux/macOS (make):

```bash
make demo          # scripts/run_all.ps1 위임 — Windows는 PowerShell, Linux는 pwsh 필요 없이 동일 단계
make parity && make bench
```

개별 검증:

```cmd
.venv\Scripts\python.exe -m pytest research\tests -q     # 10 tests
cd engine && cargo test --release                         # 5 tests
target\release\qt-engine.exe parity                      # 13/13
```

## 검증 체계 (전부 통과)

- **RNG known-answer**: splitmix64+Box-Muller가 Python/Rust 비트 일치
- **T1 스키마**: 양쪽 리더가 동일 parquet 파싱 (컬럼·타입·불변식 검증)
- **T2 엔진 패리티 — 13 골든 케이스**: L0/L1/L2 체결, 도메인 랜덤화, 리스크 절삭,
  DD/파산 종료, 갭 이벤트, 일일손실 flat, 지정가(GTC), 부분체결(E13),
  **멀티에셋 공유 계좌(E14, 2자산)** — 정수 필드 100%, float ≤ 1e-9
- **T3 정책 패리티**: 학습된 ONNX 정책 390행동 max_abs_diff = 0.0
- **T4 재현성**: 동일 시드 재실행 → 동일 출력
- **멀티에셋 N=1 계약**: 멀티 러너(N=1)는 단일 모드와 바이트 동일 (테스트 강제)

## 라이브 루프 (Phase 4c-2)

```
qtresearch live-sync --broker paper --config configs/sim_l0_tiny.toml
qtresearch live-rollback --deploy-dir models/exec_live
```

- 브로커 어댑터: `paper`(결정론 시뮬레이터, 테스트/데모) · `csv`(범용 내보내기) ·
  실제 API는 동일 `BrokerAdapter` 인터페이스로 플러그인
- 한 번의 sync: 신규 체결 수집(`since_ts` 중복 제거) → 실행모델 재학습(staging) →
  **홀드아웃 MAE 검증 게이트**(staged ≤ current×(1+tol) 아니면 보류) → 버전 승격(vN+1)
  + `current/` 스왑 배포
- `live-rollback`: 이전 버전으로 즉시 복원 (4c-5에서 drift 감지 기반 자동 롤백으로 확장 예정)

## 성능 실측 (레퍼런스 워크스테이션, rayon 병렬)

| 워크로드 | 결과 |
|---|---|
| standard × 20,000 eps | 1.55 s (**12,891 eps/s**, 286 체결/ep) |
| stress × 5,000 eps | 10.0 s (498 eps/s, 3,108 체결/ep — 체결 부하 11배) |
| tiny × 2,000 eps | 293,569 eps/s |
| stress(78,000바) × 100,000 eps | 360 s (278 eps/s) → 100만 eps ≈ 60분 |

## 실행 모델 성능 (M4, 논문 Table S.2 형식)

1,600 샘플(50 에피소드), MLP 3×32 SoftSign: MAE 0.322 tick (val), p95 1.05, max 2.05,
예측-라벨 상관 0.771. 실측 체결 로그 재학습은 `live-sync`가 담당.

## 현재 상태 (2026-12-19)

| 단계 | 내용 |
|---|---|
| M0~M5 | 스펙·데이터·양엔진·PPO/ONNX·몬테카를로·실행모델·문서 ✅ |
| D1~D9 | 히스토리 관측, 지정가+부분체결, 포트폴리오, distill, 호가창 피처, 수집/재학습, 세션 공유, Parquet, report ✅ |
| Phase 4a | 패리티 12/12 (F1: trades 이벤트화 + RNG 이중 드로우 수정) ✅ |
| Phase 4b | 패리티+테스트, make demo, deny(missing_docs), 부하 테스트, GitHub push+CI ✅ |
| Phase 4c-1 | 멀티에셋 엔진 (E14 v1.3, Python+Rust, 패리티 13/13) ✅ |
| Phase 4c-2 | 실거래 연동 라이브 파이프라인 (수집→재학습→게이트→배포→롤백) ✅ |
| 잔여 | 4c-3 성능 최적화 · 4c-4 계층형 RL · 4c-5 온라인 적응(drift 감지·자동 롤백) |

자세한 진행 기록은 `STATUS.md`를 참고.

## 비목표 (v1)

나노초 HFT 틱 재생, 웹 UI, 세금·배당, 실거래 API의 자동 주문 실행(수집·재학습 루프까지만).
