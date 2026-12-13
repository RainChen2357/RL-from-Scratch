import gymnasium as gym
import torch

from train import PolicyNetwork, RESULTS_DIR


def evaluate(num_episodes=5):
    env = gym.make("CartPole-v1", render_mode="human")

    policy = PolicyNetwork(4, 2)
    policy.load_state_dict(
        torch.load(RESULTS_DIR / "policy.pt", weights_only=True)
    )
    policy.eval()

    with torch.no_grad():
        for episode in range(num_episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0

            while not done:
                action, _ = policy.select_action(state)

                state, reward, terminated, truncated, _ = env.step(action)

                total_reward += reward
                done = terminated or truncated

            print(f"Episode {episode + 1}: Reward = {total_reward}")

    env.close()


if __name__ == "__main__":
    evaluate()