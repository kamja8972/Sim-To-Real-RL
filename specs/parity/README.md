# 패리티 진단 체크리스트 (4분류)

T2 패리티 실패 시 아래 순서로 진단한다. 원인의 95%는 이 4가지다.

## 1. 스키마 (data parsing)
- 양쪽이 같은 parquet을 읽는가? 컬럼 순서·타입·nullable 일치?
- **확인**: `specs/schemas/*.schema.json`과 양쪽 리더의 스키마 검증 로직 비교.

## 2. 양자화 (fixed-point)
- 가격/수량/현금이 전부 정수인가? 부동소수가 주문 경계에 새어들었나?
- trunc/round 규칙(engine_spec E2/E4) 일치? `trunc_toward_zero`, `floor(x+0.5)` 대칭성?

## 3. 난수 순서 (RNG stream)
- §E8 소비 순서(에피소드 시작 드로우 → 매 바 vol switch → 주문별 [latency, gap, z])가
  양쪽에서 동일한가? 조건 분기가 스트림 소비를 바꾸지 않는가?
- **확인**: `rng.py`/`rng.rs` known-answer 테스트(cargo test -p engine-core) 통과 여부.
- 시나리오 드로우 순서는 BTreeMap/dict 조회가 아니라 **고정 키 순서**여야 한다.

## 4. 전처리 (features/normalization)
- ONNX 특징 계산(E5-L2)의 f64 식 순서·f32 캐스팅 시점 일치?
- 정규화 통계가 manifest와 동일한가?

## 절차
1. 첫 불일치 위치(trades? orders? summary?) 확인 → 어느 바부터 어긋나는지 찾기.
2. 어긋난 바의 직전 이벤트(주문 발화/체결/드로우)를 양쪽에서 덤프해 비교.
3. 명세가 모호하면 **명세를 구체화하고 버전 bump**. 구현이 틀렸으면 구현 수정.
