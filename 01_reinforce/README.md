# REINFORCE

## 1. Paper

- **Title:** Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning
- **Author:** Ronald J. Williams
- **Year:** 1992
- **Link:** [Springer](https://link.springer.com/article/10.1007/BF00992696#preview)

## 2. Motivation

这篇论文提出了一类 policy-based 的强化学习算法。

Value-based 方法通常通过学习价值函数间接改进策略，例如根据 $Q(s,a)$ 使用 $\epsilon$-greedy 选择动作。虽然这种策略也是 stochastic 的，但它并不直接优化动作的概率分布。

REINFORCE 则直接优化参数化的随机策略 $\pi_\theta(a\mid s)$。

## 3. Key Idea

核心思想是构建一个从 state 到动作概率分布的神经网络，以最大化期望奖励为目标，对 policy 的参数 $\theta$ 进行梯度上升。

优化目标为：

$$
J(\theta)=\mathbb{E}[r\mid\theta]
$$

论文要解决的问题是：在不知道 $J(\theta)$ 具体表达式的情况下，如何通过采样估计其梯度？

## 4. Mathematical Derivation

### 4.1 Immediate REINFORCE

为了简化推导，暂时忽略状态 $s$，记 $R(a)=\mathbb{E}[r\mid a]$ 为动作 $a$ 的期望奖励。

$$
J(\theta)=\sum_a \pi_\theta(a)R(a)
$$

利用 Log-derivative Trick：

$$
\nabla_\theta\pi_\theta(a)
=\pi_\theta(a)\nabla_\theta\log\pi_\theta(a)
$$

可以得到：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\sum_a R(a)\nabla_\theta\pi_\theta(a)\\
&=\sum_a R(a)\pi_\theta(a)\nabla_\theta\log\pi_\theta(a)\\
&=\mathbb{E}_{a\sim\pi_\theta}
\left[R(a)\nabla_\theta\log\pi_\theta(a)\right]\\
&=\mathbb{E}\left[r\nabla_\theta\log\pi_\theta(a)\right].
\end{aligned}
$$

所以可以每次采样一个 $(a,r)$，构造梯度的无偏估计：

$$
\hat{g}=r\nabla_\theta\log\pi_\theta(a)
$$

然后进行梯度上升：

$$
\boxed{\theta\leftarrow\theta+\alpha\hat{g}}
$$

### 4.2 Baseline

引入 Baseline 的目的是在保持梯度估计无偏性（unbiasedness）的同时，降低其方差（variance）。

对于给定状态 $s$，只要 $b(s)$ 不依赖当前采样的动作，就有：

$$
\begin{aligned}
&\mathbb{E}_{a\sim\pi_\theta(\cdot\mid s)}
\left[b(s)\nabla_\theta\log\pi_\theta(a\mid s)\right]\\
&=b(s)\sum_a\pi_\theta(a\mid s)
\nabla_\theta\log\pi_\theta(a\mid s)\\
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta 1\\
&=0.
\end{aligned}
$$

因此，加入 Baseline 后的梯度估计仍然是无偏的：

$$
\boxed{
\hat{g}=(r-b(s))\nabla_\theta\log\pi_\theta(a\mid s)
}
$$

但并不是任意 Baseline 都能降低方差。令

$$
z=\nabla_\theta\log\pi_\theta(a\mid s)
$$

对于给定状态，使单步梯度估计总方差最小的标量 Baseline 为：

$$
b^*(s)=
\frac{\mathbb{E}[r\lVert z\rVert^2\mid s]}
{\mathbb{E}[\lVert z\rVert^2\mid s]}
$$

### 4.3 Episodic REINFORCE

考虑一段轨迹 $\tau$，其折扣总回报为：

$$
R(\tau)=\sum_{t=0}^{T-1}\gamma^t r_{t+1}
$$

优化目标为：

$$
J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)]
$$

由于初始状态分布和环境转移概率不依赖于 $\theta$，轨迹概率的对数梯度为：

$$
\nabla_\theta\log p_\theta(\tau)
=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)
$$

利用因果性，可以去掉当前动作之前的奖励，只保留 Reward-to-go：

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}
$$

加入折扣因子 $\gamma$ 和 Baseline 后，最终得到：

$$
\boxed{
\nabla_\theta J(\theta)=
\mathbb{E}_{\tau\sim p_\theta}
\left[\sum_{t=0}^{T-1}\gamma^t(G_t-b(s_t))
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right]
}
$$

单条轨迹对应的梯度估计为：

$$
\hat{g}=\sum_{t=0}^{T-1}\gamma^t(G_t-b(s_t))
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
$$

进一步，可以用 $Q^\pi(s_t,a_t)$ 替代 $G_t$，并选择 $V^\pi(s_t)$ 作为 Baseline，从而得到 Advantage Function：

$$
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)
$$

这就是 Actor-Critic 的基本思想之一。使用真实的 $Q^\pi$ 不会引入偏差，并能降低单步梯度估计的方差；但实际使用的是 Critic 估计的 $\hat{Q}_\phi$，因此可能引入 bias，以换取更低的 variance。

## 5. Algorithm

Vanilla REINFORCE 的伪代码（取 $\gamma=1$，不使用 Baseline）：

```python
initialize policy network

for episode in range(num_episodes):
    rewards, log_probs = rollout(env, policy)

    returns = compute_returns(rewards)

    loss = -sum(G * log_prob
                for G, log_prob in zip(returns, log_probs))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 6. Experiments

此处不展开原论文中的实验，主要关注下方在 CartPole-v1 上进行的独立复现实验与 Baseline 对照实验。

## 7. Discussion

算法可能过早收敛到较差的策略，导致探索不足、梯度过小、学习过慢。可以通过加入 Entropy Bonus 来缓解：

$$
\mathcal{H}(\pi_\theta(\cdot\mid s))
=-\sum_a\pi_\theta(a\mid s)\log\pi_\theta(a\mid s)
$$

使用理论上的最优 Baseline 可能不够 economical，因为它需要额外估计逐样本梯度的模长及相关期望。实际算法中通常使用 $V^\pi(s)$ 作为 Baseline，但它并不一定是方差最小的选择。

| 局限性 | 原因 | 常见改进方法 |
| --- | --- | --- |
| High Variance | 使用随机轨迹估计梯度 | Baseline、Critic、GAE |
| Low Sample Efficiency | 原始算法使用当前策略采样后更新，难以直接重复利用旧数据 | PPO、Importance Sampling |
| Delayed Update | MC 方法需要等待 Episode 结束 | TD Actor-Critic |
| Premature Convergence | 策略过早失去探索能力 | Entropy Bonus |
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
- The moving average baseline improves training stability in this experiment.
- The value function baseline reaches high returns earlier and maintains more consistent performance across random seeds.

These results suggest that incorporating a state-dependent baseline can improve the learning performance and stability of REINFORCE under the experimental settings.

However, gradient variance and computational efficiency were not directly measured.
