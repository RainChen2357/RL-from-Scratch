import numpy as np
import matplotlib.pyplot as plt

from train import RESULTS_DIR


def smooth(rewards, window=100):
    moving_avg = []

    for i in range(len(rewards)):
        recent = rewards[max(0, i-window+1):i+1]
        moving_avg.append(np.mean(recent))

    return moving_avg


def plot_curve(results, label, color):
    # 对每个 seed 进行滑动平均
    results = np.array([smooth(r) for r in results])

    # 计算不同 seed 之间的均值和标准差
    mean = np.mean(results, axis=0)
    std = np.std(results, axis=0)

    x = np.arange(1, len(mean) + 1)

    # 绘制平均学习曲线
    plt.plot(x, mean, label=label, color=color, linewidth=2)

    # 绘制标准差区域
    plt.fill_between(
        x,
        mean - std,
        mean + std,
        color=color,
        alpha=0.15
    )


if __name__ == "__main__":
    save_dir = RESULTS_DIR / "comparison"

    vanilla = np.load(save_dir / "vanilla.npy")
    moving = np.load(save_dir / "moving.npy")
    value = np.load(save_dir / "value.npy")

    plt.figure(figsize=(10, 5))

    plot_curve(vanilla, "Vanilla REINFORCE", "tab:blue")
    plot_curve(moving, "Moving Average Baseline", "tab:orange")
    plot_curve(value, "Value Function Baseline", "tab:green")

    plt.xlabel("Episode")
    plt.ylabel("Average Return")
    plt.title("REINFORCE: Comparison of Baselines")

    plt.axhline(475, linestyle="--", color="gray",
                alpha=0.5, label="Target (475)")

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(save_dir / "comparison.png", dpi=300)
    plt.show()

    # 输出最后100轮的统计结果
    for name, results in [
        ("Vanilla", vanilla),
        ("Moving Baseline", moving),
        ("Value Baseline", value)
    ]:
        final_rewards = results[:, -100:].mean(axis=1)

        print(
            f"{name}: "
            f"{final_rewards.mean():.2f} "
            f"± {final_rewards.std():.2f}"
        )