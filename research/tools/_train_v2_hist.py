import sys
sys.path.insert(0, r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo/research/src")
from qtresearch.policies.ppo import train, export_onnx

stats = train(r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\configs\sim_l0_tiny.toml", None, 80000,
              r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\models\ppo_v2", seed=42, feature_set="v2")
print("V2", stats)
export_onnx(r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\models\ppo_v2", r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\models\ppo_v2",
            r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\configs\sim_l0_tiny.toml", feature_set="v2")
stats2 = train(r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\configs\sim_l0_tiny.toml", None, 80000,
               r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\models\ppo_hist", seed=42, feature_set="v2",
               history_length=10, history_stride=3)
print("HIST", stats2)
export_onnx(r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\models\ppo_hist", r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\models\ppo_hist",
            r"D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo\configs\sim_l0_tiny.toml", feature_set="v2",
            history_length=10, history_stride=3)
print("BOTH_EXPORTED")
