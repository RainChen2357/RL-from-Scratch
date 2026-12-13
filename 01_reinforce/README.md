# REINFOCE

## 1. Paper
- Title: Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning
- Authors: RONALD J. WILLIAMS
- Year: 1992
- Link: https://link.springer.com/article/10.1007/BF00992696#preview

## 2. Motivation
这篇论文提出了policy- based的强化学习方法
之前的方法是value-based的，可能的问题是没有办法获得真正stochastic的策略（就算是epsilon-greedy等也只是一种准deterministic的方法）

## 3. Key Idea
核心思想是构建一个从state到policy的神经网络，以最大化期望奖励为目标，policy为参数来做梯度上升
优化目标：E[r|θ]，论文要解决的就是在不知道E的表达式的情况下，如何求梯度

## 4. Mathematical Derivation
目标函数、核心公式及其推导过程。
优化目标：J(θ) = E[r|θ]
核心公式：
推导过程：
1. immediate REINFORCE
    E[r|theta] = Σ_a π_θ(a) r(a)
    ∇_θ E[r|theta] = Σ_a r(a) ∇_θ π_θ(a)
                   = Σ_a r(a) π_θ(a) ∇_θ log π_θ(a)
                   = E[r ∇_θ log π_θ(a)]
    所以可以每次采样一个 (a, r), 通过 ĝ = r ∇_θ log π_θ(a)作为无偏估计，令 θ ← θ + α⋅ĝ

2. baseline: 保证un-biased, 减少variance
    又E[b ∇_θ  log π ] = b ∑ ∇_θ π =b ∇_θ ∑ π  = b ∇_θ 1 = 0，所以可以采取一个baseline函数，
    则ĝ = (r - b(s)) ∇_θ log π_θ(a)

3. episodic REINFORCE
    考虑一段轨迹 τ, 加入折扣因子 γ, 得到最终公式:
    ∇_θ J(θ) = ∑ᵀ γᵗ (Gₜ - b(s)) ∇_θ log π_θ(aₜ|sₜ)
    其中用 Gₜ 来替代E[r] 体现了利用因果性来删除不必要奖励的思想
    然后我们后面可以用通过critic网络估计的Q(a, s)来替代G_t, 这就是actor-critic方法的思想。这会引入bias, 降低variance



## 5. Algorithm
``` py
initialize policy network

for episode in range(num_episodes):

    states, actions, rewards, log_probs = rollout(policy)

    returns = compute_returns(rewards)

    loss = -sum(G * log_prob
                for G, log_prob in zip(returns, log_probs))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 6. Experiments
这篇论文没做啥实验，草草带过

## 7. Discussion
算法可能过早收敛到错误策略，导致梯度太小，学习过慢。可通过加入Entropy Bonus来缓解
使用最优baseline可能会比较不economical
| 局限性 | 原因 | 常见改进方法 |
| --- | --- | --- |
| High Variance | 使用随机轨迹估计梯度 | Baseline、Critic、GAE |
| Low Sample Efficiency	| 原始算法使用当前策略采样后更新，难以直接重复利用旧数据 |PPO、Importance Sampling |
| Delayed Update | MC 方法需要等待 Episode 结束 | TD Actor-Critic |
| Premature Convergence	| 策略过早失去探索能力 | Entropy Bonus |
| Unstable Update | 单次参数更新可能过大 | TRPO、PPO |
| Local Optima | 目标函数可能非凸 | 不同初始化、探索机制，无法普遍解决 |

## Experimental Results

Three variants of REINFORCE were evaluated on CartPole-v1:

- Vanilla REINFORCE
- REINFORCE with Moving Average Baseline
- REINFORCE with Value Function Baseline

Each algorithm was trained for 2,000 episodes using five random seeds. The solid lines represent the mean of the 100-episode moving average returns, while the shaded regions indicate one standard deviation across seeds.

![Comparison of Baselines](results/comparison/comparison.png)

## Observations

- Vanilla REINFORCE successfully learns the task but exhibits substantial performance fluctuations.
- The moving average baseline improves training stability.
- The value function baseline reaches high returns earlier and maintains more consistent performance across random seeds.

These results suggest that incorporating a state-dependent baseline can improve the learning performance and stability of REINFORCE under the experimental settings.

However, gradient variance and computational efficiency were not directly measured.
