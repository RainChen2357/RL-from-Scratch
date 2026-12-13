import gymnasium as gym
import torch

from train import (
    PolicyNetwork,
    rollout,
    compute_returns,
    plot_rewards,
    RESULTS_DIR
)

def update_policy(optimizer, log_probs, returns,
                  baseline, gamma=1.0):

    # TODO: 计算带 Baseline 的 loss
    loss = 0
    for t, (log_prob, G) in enumerate(zip(log_probs, returns)):
        loss -= gamma ** t * log_prob * (G - baseline)
    # TODO: 更新 policy
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def train(num_episodes=2000, gamma=1.0, lr=1e-3, seed=0):
    env = gym.make("CartPole-v1")
    torch.manual_seed(seed)

    policy = PolicyNetwork(4, 2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    episode_rewards = []
    baseline = 0.0
    beta = 0.05

    for episode in range(num_episodes):
        rewards, log_probs = rollout(env, policy)
        returns = compute_returns(rewards, gamma)
        update_policy(optimizer, log_probs, returns, baseline, gamma)
        G_bar = sum(rewards) / len(rewards)
        baseline = (1 - beta) * baseline + beta * G_bar
        
        episode_rewards.append(sum(rewards))
        if (episode + 1) % 100 == 0:
            avg_reward = sum(episode_rewards[-100:]) / 100
            print(f"Episode {episode + 1}: "
                  f"Average reward = {avg_reward:.2f}")

    env.close()
    return policy, episode_rewards

if __name__ == "__main__":
    save_dir = RESULTS_DIR / "moving_baseline"
    save_dir.mkdir(parents=True, exist_ok=True)

    policy, episode_rewards = train()

    torch.save(policy.state_dict(), save_dir / "policy.pt")
    plot_rewards(
        episode_rewards,
        save_path=save_dir / "learning_rate_curve.png"
    )