"""F1 cross-language step debugger: dump per-bar state for a golden case."""
import sys, os, json
sys.path.insert(0, r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo/research/src")
from qtresearch.engine_ref.engine import EpisodeRunner
from qtresearch.engine_ref.config import SimConfig, Randomization
from qtresearch.engine_ref.policies import build_policy
from qtresearch.dataio import io as dio

case_dir = sys.argv[1]
out_path = sys.argv[2]
repo = os.path.abspath(os.path.join(case_dir, "..", "..", ".."))
sim = SimConfig.from_file(os.path.join(case_dir, "sim.toml"))
rand_path = os.path.join(case_dir, "randomization.toml")
rand = Randomization.from_file(rand_path).raw if os.path.exists(rand_path) else None
data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
bars = dio.load_bars(data_dir, sim.instrument_id)
inst = dio.load_instruments(data_dir)[0]
policy, _ = __import__("qtresearch.engine_ref.policies", fromlist=["build_policy"]).build_policy(
    sim, bars["close"][0], bars=bars, inst=inst)

seed = 321
if os.path.exists(os.path.join(case_dir, "case_meta.json")):
    meta = json.load(open(os.path.join(case_dir, "case_meta.json")))
    seed = meta.get("seed", 321)

sim.episode_seed_used = seed
sim.episode_id_used = 0
r = EpisodeRunner(bars, inst, sim, rand, seed, 0)
states = []
while not r.done:
    obs = r.begin_bar()
    a = policy(obs) if policy else 0.0
    r.end_bar(a)
    states.append(r.dump_bar_state())
res = r.result()
states.append({"summary": res.summary})
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"states": states, "summary": res.summary, "trades": res.trades}, f, indent=2)
print(f"dumped {len(states)-1} bars to {out_path}")
