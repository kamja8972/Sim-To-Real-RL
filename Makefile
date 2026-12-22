# Sim-to-Real Quant Trading System (Python research x Rust verification)
# Targets: demo | demo-full | parity | train | t3 | exec-model | mc | bench | data | golden
#
# `demo` runs the full pipeline via scripts/run_all.ps1 (single source of truth):
#   data -> golden -> build+parity (T2) -> cargo tests -> pytest -> T3 -> Monte Carlo
# `demo-full` adds PPO training (~40s) before T3 (equivalent to run_all.ps1 -Full).
# Windows without make: scripts\demo.cmd [-Full]

PY = python
ENGINE = engine\target\release\qt-engine.exe
RUN_ALL = powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_all.ps1

data:
	$(PY) -c "import sys; sys.path.insert(0, 'research/src'); from qtresearch.dataio.generate import write_dataset, DATASETS, GAP_DATASET; [write_dataset('data/'+n, s, d) for n,(s,d) in DATASETS.items()]; n,s,d = GAP_DATASET; write_dataset('data/'+n, s, d, price0=150_000, gap_mode=True)"

golden:
	$(PY) research\tools\make_golden.py

$(ENGINE):
	cargo build --release

parity: $(ENGINE)
	$(PY) research\tools\make_golden.py
	cd engine && ..\engine\target\release\qt-engine.exe parity

train:
	$(PY) -c "import sys; sys.path.insert(0, 'research/src'); from qtresearch.policies.ppo import train, export_onnx; train('configs/sim_l0_tiny.toml', None, 80000, 'models/ppo_v1'); export_onnx('models/ppo_v1', 'models/ppo_v1', 'configs/sim_l0_tiny.toml')"

t3: $(ENGINE)
	$(PY) research\tools\t3_onnx_parity.py models\ppo_v1 configs\sim_l0_tiny.toml

exec-model:
	$(PY) -c "import sys; sys.path.insert(0, 'research/src'); from qtresearch.execmodel.model import collect_training_data, train_exec_model; X,Y,m = collect_training_data('configs/sim_l1_rand_tiny.toml', 'configs/randomization.toml', 50); train_exec_model(X, Y, 'models/exec_v1')"

mc: $(ENGINE)
	cd engine && .\target\release\qt-engine.exe mc --config "..\configs\sim_l0_standard.toml" --seed 42 --episodes 10000 --out-dir ..\reports\mc

bench: $(ENGINE)
	cd engine && .\target\release\qt-engine.exe mc --config "..\configs\sim_l0_stress.toml" --seed 42 --episodes 100000 --out-dir ..\reports\mc_bench_stress

demo:
	$(RUN_ALL)

demo-full:
	$(RUN_ALL) -Full

.PHONY: data golden parity train t3 exec-model mc bench demo demo-full
