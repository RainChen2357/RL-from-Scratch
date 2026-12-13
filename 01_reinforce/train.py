import gymnasium as gym
import torch
import torch.nn as nn
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        # TODO: 定义神经网络
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, action_dim)

    def forward(self, state):
        # TODO: 返回动作概率分布
        x = torch.relu(self.fc1(state))
        x = torch.softmax(self.fc2(x), dim=-1)
        return x

    def select_action(self, state):
        # TODO: 将 state 转化为 Tensor
        state = torch.as_tensor(state, dtype=torch.float32)
        # TODO: 计算动作概率
        probs = self(state)
        # TODO: 从 Categorical 分布中采样
        dist = Categorical(probs)
        action = dist.sample()
        # TODO: 返回 action 和 log_prob
        log_prob = dist.log_prob(action)
        return action.item(), log_prob
    
def rollout(env, policy):
    rewards = []
    log_probs = []

    state, _ = env.reset()
    done = False

    while not done:
        # TODO: 从当前策略中采样动作
        action, log_prob = policy.select_action(state)
        # TODO: 与环境交互
        next_state, reward, terminated, truncated, _ = env.step(action)
        # TODO: 保存 reward 和 log_prob
        rewards.append(reward)
        log_probs.append(log_prob)
        # TODO: 判断 Episode 是否结束
        done = terminated or truncated
        # TODO: 更新 state
        state = next_state

    return rewards, log_probs

def compute_returns(rewards, gamma=1.0):
    returns = []
    G = 0.0

    # TODO: 从后向前遍历 rewards
    for reward in reversed(rewards):
    # TODO: 利用递推公式计算 G
        G = gamma * G + reward
        returns.append(G)
    # TODO: 恢复 returns 的时间顺序
    returns.reverse()
    return returns

def update_policy(optimizer, log_probs, returns, gamma=1.0):
    # TODO: 初始化 loss
    loss = 0
    # TODO: 遍历 log_probs 和 returns，计算 loss
    for t, (log_prob, G) in enumerate(zip(log_probs, returns)):
        loss -= gamma ** t * log_prob * G
    # TODO: 清空之前的梯度
    optimizer.zero_grad()
    # TODO: 反向传播
    loss.backward()
    # TODO: 更新网络参数
    optimizer.step()
    return loss.item()

def train(num_episodes=2000, gamma=1.0, lr=1e-3, seed=0):
    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)
    policy = PolicyNetwork(4, 2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    episode_rewards = []

    for episode in range(num_episodes):
        # TODO: 采样一条轨迹
        rewards, log_probs = rollout(env, policy)
        # TODO: 计算 returns
        returns = compute_returns(rewards, gamma)
        # TODO: 更新 policy
        update_policy(optimizer, log_probs, returns, gamma)
        # TODO: 记录本轮 Episode 的总奖励
        episode_rewards.append(sum(rewards))
        if (episode + 1) % 100 == 0:
            avg_reward = sum(episode_rewards[-100:]) / 100
            print(f"Episode {episode + 1}: "
                  f"Average reward = {avg_reward:.2f}")

    env.close()
    return policy, episode_rewards

def plot_rewards(episode_rewards, window=100, save_path=None):
    moving_avg = []

    # TODO: 计算滑动平均奖励
    for i in range(len(episode_rewards)):
        recent = episode_rewards[max(0, i - window + 1): i + 1]
        moving_avg.append(sum(recent) / len(recent))

    plt.figure(figsize=(10, 5))
    # TODO: 绘制原始奖励曲线
    plt.plot(episode_rewards, alpha=0.3, label="Raw Rewards")
    plt.plot(moving_avg, linewidth=2, label="Moving Average")
    # TODO: 绘制滑动平均曲线

    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("REINFORCE on CartPole-v1")
    plt.legend()
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
    plt.show()

if __name__ == "__main__":
    save_dir = RESULTS_DIR / "vanilla"
    save_dir.mkdir(parents=True, exist_ok=True)

    policy, episode_rewards = train()

    torch.save(policy.state_dict(), save_dir / "policy.pt")
    plot_rewards(
        episode_rewards,
        save_path=save_dir / "learning_rate_curve.png"
    )