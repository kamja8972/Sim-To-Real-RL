# D3 포트폴리오 러너 (v2 스코프)

`qt-engine portfolio --plan portfolio.toml --out-dir reports/portfolio`

## portfolio.toml
```toml
schema_version = 1

[[sleeve]]
config = "configs/sim_l0_standard.toml"   # 단일 자산 sim config
policy = "models/ppo_v1"                  # ONNX 번들(없으면 config의 policy)
seed = 42
episodes = 1000
weight = 0.5                              # 합산 가중치 (합계 1.0 권장)

[[sleeve]]
config = "configs/sim_l1_rand_tiny.toml"
seed = 43
episodes = 1000
weight = 0.5
```

## 동작
- 각 슬리브를 독립 몬테카를로로 실행(기존 run_monte_carlo 재사용) → episodes.parquet + summary
- 합산: 가중 수익률, 가중 샤프, 결합 생존율, 슬리브 간 수익률 상관(공통 시드 구간)
- 출력: reports/portfolio/portfolio.md + sleeves/<i>/episodes.parquet

## 한계(v2 스코프)
- 단일 자산 엔진을 슬리브 단위로 조합하는 계층. 교차 자산 체결(공유 현금·마진)은 미지원.
- 상관은 동일 시드 수열 간 수익률 상관으로 근사.
