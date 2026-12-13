import numpy as np
import matplotlib.pyplot as plt

from train import train as train_vanilla
from train_moving_baseline import train as train_moving
from train_value_baseline import train as train_value
from train import RESULTS_DIR

seeds = [0, 1, 2, 3, 4]

vanilla_results = []
moving_results = []
value_results = []

for seed in seeds:
    print(f"Running seed {seed}")

    # TODO: 训练 Vanilla REINFORCE
    _, episode_rewards = train_vanilla(seed=seed)
    # TODO: 保存 episode_rewards
    vanilla_results.append(episode_rewards)
    # TODO: 训练 Moving Average Baseline
    _, episode_rewards = train_moving(seed=seed)
    # TODO: 保存 episode_rewards
    moving_results.append(episode_rewards)
    # TODO: 训练 Value Function Baseline
    _, _, episode_rewards, _ = train_value(seed=seed)
    # TODO: 保存 episode_rewards
    value_results.append(episode_rewards)

save_dir = RESULTS_DIR / "comparison"
save_dir.mkdir(parents=True, exist_ok=True)

print(np.array(vanilla_results).shape)
print(np.array(moving_results).shape)
print(np.array(value_results).shape)

np.save(save_dir / "vanilla.npy", vanilla_results)
np.save(save_dir / "moving.npy", moving_results)
np.save(save_dir / "value.npy", value_results)