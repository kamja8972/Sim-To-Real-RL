# Sim-to-Real Quant Trading System

> 원천 논문 「Heavy Metal Acrobatics: Learning Dynamic Control for Skid-Steer Loaders」
> (Science Robotics, 2026)의 sim-to-real RL 레시피를 트레이딩에 이식한 듀얼 완제품.
> **Python(연구 스튜디오) × Rust(검증 엔진)** — 공통 데이터 규격 + 거래 엔진 명세 공유.

## 아키텍처

```
specs/            공유 명세 (원진실): data_spec.md, engine_spec.md, schemas/, parity/
research/         Python 완제품: 데이터 준비, 실행모델 학습, PPO 학습, ONNX export
engine/           Rust 완제품: 결정론 엔진, rayon 몬테카를로(10^5~10^6 eps), ONNX 추론
configs/          TOML 설정 (sim_config, randomization)
data/             샘플 데이터셋: tiny(390바) / standard(9,750바) / stress(78,000바)
models/           정책 번들(policy.onnx+manifest) / 실행 모델(exec_model.onnx)
reports/          몬테카를로 리포트
```

두 완제품의 유일한 접점: (a) 공통 파일 규격, (b) `specs/engine_spec.md`, (c) 골든 패리티 테스트.
서로를 import/link하지 않는다.

## 논문 → 시스템 매핑

| 논문 | 본 시스템 |
|---|---|
| 실측 기반 작동기 모델 (히스토리→t+Δ 휠속) | 체결 로그 기반 실행 모델 (features→slip ticks, L2) |
| 도메인 랜덤라이제이션 | fee/slip/latency/레짐 시나리오 샘플러 (§E8) |
| 보상 커리큘럼 | 턴오버·행동 변화율 페널티 램프 |
| 기술 분해+스위칭 | 베이스/리스크오프 정책 + TOML 스위칭 |
| 1000개 랜덤 환경 평가 | Rust 몬테카를로 + 생존율/DD 분위수 리포트 |
| 안전장치 학습 격리 | 리스크 레이어 = 행동공간 밖 강제 계층 (§E6) |

## 빠른 시작

```cmd
make data        # 샘플 데이터셋 생성 (결정론)
make golden      # 골든 패리티 케이스 6종 생성
make parity      # T2: Python 레퍼런스 vs Rust — 6케이스 정수 필드 100% 일치
make train       # PPO(2x128 tanh, 커리큘럼) 학습 → ONNX + manifest
make t3          # T3: ONNX 정책 — Python(onnxruntime) vs Rust(ort) 행동 비트 일치
make exec-model  # 실행 모델 학습 (L1 합성 체결 로그 → NN → L2 플러그인)
make mc          # 몬테카를로 10,000 에피소드 → 리포트
make bench       # 성능 벤치 (stress 78k바 × 100k 에피소드)
make demo        # 위 전체 파이프라인 한 번에
```

## 검증 체계 (현재 상태: 전부 통과)

- **RNG known-answer**: splitmix64+Box-Muller가 Python/Rust 비트 일치 (`cargo test -p engine-core`)
- **T1 스키마**: 양쪽 리더가 동일 parquet 파싱 (컬럼·타입·불변식 검증)
- **T2 엔진 패리티**: 6 골든 케이스(L0/L1/L2, 랜덤화, 리스크 절삭, DD 종료) —
  주문/체결/원장/에쿼티 **정수 필드 100%**, float 지표 상대오차 ≤ 1e-9
- **T3 정책 패리티**: 학습된 ONNX 정책 390행동 max_abs_diff = 0.0
- **T4 재현성**: 동일 시드 재실행 → 동일 출력 (결정론 엔진)

## 성능 실측 (레퍼런스 워크스테이션)

| 워크로드 | 결과 |
|---|---|
| tiny(390바) × 2,000 eps | 0.01 s (293,569 eps/s) |
| stress(78,000바) × 100,000 eps | 360 s (278 eps/s) → 100만 eps ≈ 60분 |

(dummy_chase 최악 케이스: 에피소드당 3,108체결 + 도메인 랜덤화 + 히스토리 계산 포함)

## 실행 모델 성능 (M4, 논문 Table S.2 형식)

1,600 샘플(50 에피소드), MLP 3×32 SoftSign: MAE 0.322 tick (val), p95 1.05, max 2.05,
예측-라벨 상관 0.771.

## 확장 로드맵 (v2 후보)

- Rust 몬테카를로에 ONNX 정책 직접 탑재(현재 더미 정책), 부분체결/지정가 주문,
  멀티에셋, 계층형 RL(레짐 상위 정책), 소액 실거래 체결 로그 재학습 루프 자동화.

## 비목표 (v1)

실거래 브로커 연동, 나노초 HFT 틱 재생, 웹 UI, 세금·배당, 부분체결, 온라인 학습.
