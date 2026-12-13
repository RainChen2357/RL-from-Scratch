import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
from train import (
    PolicyNetwork,
    compute_returns,
    plot_rewards,
    RESULTS_DIR
)

class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super().__init__()

        # TODO: 定义网络
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, state):
        # TODO: 返回状态价值
        x = self.fc1(state)
        x = self.fc2(torch.relu(x))
        return x.squeeze(-1)

def rollout(env, policy):
    states = []
    rewards = []
    log_probs = []

    # TODO: 与环境交互
    state, _ = env.reset()
    done = False

    while not done:
        action, log_prob = policy.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        log_probs.append(log_prob)
        states.append(state)
        done = terminated or truncated
        state = next_state
    return states, rewards, log_probs

def update_networks(policy_optimizer, value_optimizer,
                    critic, states, log_probs, returns,
                    gamma=1.0):

    states = torch.as_tensor(np.array(states), dtype=torch.float32)
    returns = torch.as_tensor(returns, dtype=torch.float32)
    log_probs = torch.stack(log_probs)

    # TODO: 计算 values
    values = critic(states)
    # TODO: 计算 advantages
    advantages = returns - values
    discounts = gamma ** torch.arange(len(returns), dtype=torch.float32)
    # TODO: 计算 policy_loss
    policy_loss = -torch.sum(discounts * advantages.detach() * log_probs)
    # TODO: 计算 value_loss
    value_loss = torch.mean(advantages ** 2)
    # TODO: 更新 Policy Network
    policy_optimizer.zero_grad()
    policy_loss.backward()
    policy_optimizer.step()
    # TODO: 更新 Value Network
    value_optimizer.zero_grad()
    value_loss.backward()
    value_optimizer.step()
    return policy_loss.item(), value_loss.item()

def train(num_episodes=2000, gamma=1.0,
          policy_lr=1e-3, value_lr=1e-3, seed=0):

    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # TODO: 初始化 policy 和 critic
    policy = PolicyNetwork(4, 2)
    critic = ValueNetwork(4)
    # TODO: 初始化两个 optimizer
    policy_optimizer = torch.optim.Adam(
        policy.parameters(), lr=policy_lr
    )
    value_optimizer = torch.optim.Adam(
        critic.parameters(), lr=value_lr
    )
    episode_rewards = []
    value_losses = []

    for episode in range(num_episodes):

        # TODO: 采样完整轨迹
        states, rewards, log_probs = rollout(env, policy)
        # TODO: 计算 returns
        returns = compute_returns(rewards, gamma)
        # TODO: 调用 update_networks()
        _, value_loss = update_networks(policy_optimizer, value_optimizer, critic, states, log_probs, returns, gamma)
        # TODO: 记录总奖励和 value_loss
        episode_rewards.append(sum(rewards))
        value_losses.append(value_loss)
        if (episode + 1) % 100 == 0:
            avg_reward = sum(episode_rewards[-100:]) / 100
            avg_value_loss = sum(value_losses[-100:]) / 100

            print(f"Episode {episode + 1}: "
                  f"Average reward = {avg_reward:.2f}, "
                  f"Value loss = {avg_value_loss:.2f}")

    env.close()

    return policy, critic, episode_rewards, value_losses

if __name__ == "__main__":
    save_dir = RESULTS_DIR / "value_baseline"
    save_dir.mkdir(parents=True, exist_ok=True)

    policy, critic, episode_rewards, value_losses = train()

    torch.save(policy.state_dict(), save_dir / "policy.pt")
    torch.save(critic.state_dict(), save_dir / "critic.pt")

    np.save(save_dir / "episode_rewards.npy", episode_rewards)
    np.save(save_dir / "value_losses.npy", value_losses)

    plot_rewards(
        episode_rewards,
        save_path=save_dir / "learning_curve.png"
    )