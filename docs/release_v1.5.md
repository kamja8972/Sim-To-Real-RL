# Release v1.5

스펙 engine_spec **v1.5 (E1~E16)** 기준. 크로스언어 패리티 **15/15**.

## 하이라이트

- **E16 멀티에셋 HRL (공유 라우터)**: 라우터 1개로 N 자산 독립 라우팅 —
  자산별 레짐 (N,7) 배치 추론 → 행별 argmax → 자산별 스킬(옵션 리셋).
  Python 학습(`train-upper-multi`) + Rust 미러(`hrl_multi.rs`) + golden case15.
- **E16.4 N=1 동등성 계약**: 같은 라우터로 단일 hrl == hrl-multi(N=1)
  (trades/orders/equity 동일) — 테스트로 검증.
- **실거래 연동**: Binance Spot Testnet 브로커 어댑터 (REST → E11 매핑,
  키는 환경변수로만), `live-sync --broker binance-testnet`.
- **드리프트 감지 고도화**: PSI/CUSUM 피처별 진단 — 매 사이클
  `drift_report.json` 기록, `--psi-gate` 옵션으로 자동 롤백 기여 가능.
- **품질**: engine.rs 분할(Rust), 체결 로직 통합(Python) — 두 리팩터 모두
  골든 재생성 diff 0 / 패리티 15/15로 동작 불변 검증.
- **CI 성능 회귀 게이트**: mc eps/s floor (코어 수 자기 보정) — cargo test에 통합.
- **문서**: docs/architecture.md (mermaid 5종), docs/spec_map.md (E1~E16 매핑).

## 검증

| 항목 | 결과 |
|---|---|
| 골든 패리티 (`qt-engine parity`) | 15/15 PASS |
| cargo test --release | 7 passed (t1/t2×15/t4/rng2/perf_gate2) |
| pytest | 40 passed |
| CI | Windows + Ubuntu green |

## 빠른 시작

```bash
# 골든 패리티
engine/target/release/qt-engine parity

# 전체 테스트 (CI와 동일)
cd engine && cargo test --release
.venv/Scripts/python -m pytest research/tests -q

# 멀티 HRL 학습
.venv/Scripts/python -m qtresearch.cli train-upper-multi --config configs/sim_multi2.toml
```

자세한 내용: README · docs/architecture.md · docs/spec_map.md · docs/changelog.md
