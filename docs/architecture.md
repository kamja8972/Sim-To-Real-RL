# 아키텍처 (Architecture)

Sim-to-Real RL Quant Trading System — 논문 「Heavy Metal Acrobatics」의 RL 레시피를
퀀트 트레이딩에 이식한 **Python(연구 참조) × Rust(검증 엔진) 듀얼 완제품**.
핵심 계약은 **크로스언어 패리티**: 정수 고정소수점 원장 + splitmix64 RNG 스트림으로
같은 시드 = 같은 원장(trades/orders/equity 바이트 동일).

자세한 스펙↔코드 대응은 [spec_map.md](spec_map.md)를 참고.

## 1. 듀얼 엔진 패리티 구조

```mermaid
flowchart LR
    subgraph PY["Python (연구 참조 엔진)"]
        SIM["engine_ref.engine
EpisodeRunner"]
        SIMM["engine_ref.engine_multi
MultiAssetRunner"]
        GEN["dataio.generate
합성 데이터셋"]
        TOOLS["tools/make_golden.py
골든 생성기"]
    end
    subgraph GOLDEN["specs/parity/ (15 케이스)"]
        CASES["sim.toml + expected/
(trades, orders, summary, equity)"]
    end
    subgraph RUST["Rust (검증 엔진)"]
        CORE["engine-core
시뮬레이터"]
        GOL["engine-io::golden
패리티 하니스"]
    end
    GEN --> SIM
    GEN --> SIMM
    SIM --> TOOLS
    SIMM --> TOOLS
    TOOLS --> CASES
    CASES --> GOL
    GOL --> CORE
    GOL -- "1e-9 상대허용 / 원장 정확일치" --> PASS["CLI parity 15/15
+ cargo test t2"]
```

- **패리티 계약**: 정수 고정소수점(minor units, ticks) 원장 + `rng.py`/`rng.rs`의
  splitmix64 스트림(§E8 draw 순서 고정) → 언어 간 부동소수 오차가 원장에 누적되지 않음.
- **안전망**: 스펙 변경 시 골든 expected가 먼저 갱신되고(Python 참조), Rust가 이를
  재현하지 못하면 CI가 실패한다. 리팩터도 같은 원리로 검증한다 (C1/C2에서 실증).

## 2. Rust 크레이트 그래프

```mermaid
flowchart TD
    CLI["engine-cli
simulate | parity | eval-policy
portfolio | report | mc"]
    IO["engine-io
load / output / config
golden (패리티 하니스)"]
    MC["engine-mc
run_monte_carlo(_multi)
aggregate / parquet
perf_gate (D1)"]
    ORT["engine-ort
OnnxSession / OnnxPolicy / Composite
compute_features
hrl (E15) / hrl_multi (E16)"]
    CORE["engine-core
engine (run_episode)
engine/{math,records,obs,policy,scenario}
engine_multi (E14) / rng (E8) / types"]
    CLI --> IO
    CLI --> MC
    CLI --> ORT
    MC --> ORT
    IO --> ORT
    MC --> CORE
    IO --> CORE
    ORT --> CORE
```

| 크레이트 | 책임 | 비고 |
|---|---|---|
| `engine-core` | §E1~E13 시뮬레이터 + E14 멀티 + E8 RNG. `engine.rs`는 run_episode 오케스트레이터, 체결/레코드/관측/정책/시나리오는 하위 모듈 | 패리티 ground truth, `#![deny(missing_docs)]` |
| `engine-io` | parquet/CSV 로드·출력(E11), TOML 설정, 골든 패리티 하니스 | t1(스키마 fingerprint)/t2(전 케이스)/t4(재현성) 테스트 |
| `engine-ort` | ONNX 추론(exec model, PPO, HRL 라우터) + 레짐 피처 Rust 미러 | E15 `hrl.rs`, E16 `hrl_multi.rs` |
| `engine-mc` | rayon 병렬 MC(단일/멀티) + 집계 리포트 + **성능 게이트(D1)** | floor = per-core × `available_parallelism()` × 0.25 |
| `engine-cli` | 위 크레이트를 묶는 CLI | `simulate / parity / eval-policy / portfolio / report / mc` |

## 3. 이벤트 루프 (§E3, 순서 고정)

```mermaid
flowchart LR
    A["1. 데이터
(바 확정)"] --> B["2. vol_switch draw
(§E8, 바당 1 uniform)"]
    B --> C["3. 체결 (§E5)
pending 주문 스캔
latency/gap/noise draw"]
    C --> D["4. 관측 (§E3.3)
8차원 Obs"]
    D --> E["5. 정책 행동
[-1, 1]"]
    E --> F["6. 양자화·주문 (§E4)
keep-pending / replace"]
    F --> G["7. 리스크 (§E6)
레버리지·현금·포지션 클램프"]
    G --> H["8. 메트릭 (§E7)
equity/dd/daily-loss"]
    H --> A
```

- 루프 순서와 RNG 소비 횟수가 곧 패리티 계약이다. E14 멀티는 같은 순서를
  자산 인덱스 순으로 확장한다(§E14.3): data → vol_switch(계좌 1회) →
  fills(자산 순) → policy vector → quantize/order(자산 순) → risk(공유 증거금) → metrics.

## 4. 계층형 정책 (E15 단일 / E16 멀티)

```mermaid
flowchart TD
    subgraph E15["E15: 단일 자산"]
        O1["Obs (8)"] --> RF1["레짐 피처 (7)
compute_features + dd_norm"]
        RF1 --> R1["router.onnx
logits(K)"]
        R1 --> AM1["argmax (first-max)"]
        AM1 --> S1["스킬 1개
sine/chase/flat
(옵션 리셋)"]
    end
    subgraph E16["E16: N 자산 (공유 라우터)"]
        O2["MultiObs"] --> RF2["자산별 레짐 (N, 7)
계좌 dd 공유"]
        RF2 --> R2["router.onnx 1회 배치 추론"]
        R2 --> AM2["행별 argmax"]
        AM2 --> S2["자산별 스킬
→ a_vec (E14 순서)"]
    end
```

- 학습: SB3 PPO 상위 정책(`train_upper` / `train-upper-multi`) → router.onnx + manifest만 배포.
- N=1 동등성 계약(§E16.4): 같은 라우터로 단일 hrl과 hrl-multi(N=1) 결과가 동일.

## 5. 라이브 파이프라인 (4c-2 / B1 / B2)

```mermaid
flowchart LR
    BR["브로커 어댑터
paper | csv | binance-testnet
(B1: REST → E11 매핑)"] --> FS["fills 수집
ingest.collect_fills"]
    FS --> RT["롤링 윈도우 재학습
exec model"]
    RT --> GATE["홀드아웃 MAE 게이트
+ 드리프트 감지(B2)
PSI/CUSUM 피처별 진단"]
    GATE -- "통과" --> DEP["버전 배포
current/ 스왑"]
    GATE -- "MAE drift / psi_drift /
연속 거절" --> RB["자동 롤백
live-rollback"]
    DEP --> STATE["state.json
version / last_sync_ts / history"]
```

- 운영: `qtresearch.cli live-sync` (브로커 어댑터·게이트·배포), `live-rollback`.
- 키는 환경변수(`QT_BINANCE_API_KEY/SECRET`)로만 공급. 진단은 매 사이클
  `drift_report.json`에 기록.

## 6. 디렉터리 가이드

| 경로 | 내용 |
|---|---|
| `engine/crates/engine-core` | 시뮬레이터(E1~E14) + RNG(E8) + 타입. C1에서 모듈 분할 완료 |
| `engine/crates/engine-io` | E11 출력·로드·설정 + 골든 패리티(t1/t2/t4) |
| `engine/crates/engine-ort` | ONNX 정책 + E15/E16 HRL 미러 |
| `engine/crates/engine-mc` | 병렬 MC + 집계 + D1 성능 게이트 |
| `engine/crates/engine-cli` | `qt-engine` CLI |
| `research/src/qtresearch/` | Python 참조 엔진·학습·라이브(위 표 참조) |
| `specs/` | engine_spec(E1~E16)·data_spec(D1~D5)·portfolio_spec·schemas·parity(15 골든) |
| `docs/` | 본 문서 + [spec_map.md](spec_map.md) |

## 7. 검증 명령 요약

```bash
# Rust 전체 (CI와 동일, D1 성능 게이트 포함)
cd engine && cargo test --release

# 골든 패리티 (15/15)
engine/target/release/qt-engine parity

# Python 전체
.venv/Scripts/python -m pytest research/tests -q    # 40 passed
```
