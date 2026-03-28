from __future__ import annotations

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def choose_action(policy: PolicyNet, obs: list[float]) -> tuple[int, torch.Tensor]:
    obs_tensor = torch.tensor(obs, dtype=torch.float32)
    logits = policy(obs_tensor)
    dist = Categorical(logits=logits)
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)


def compute_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    # G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2}...
    # 给每个动作一个长期评分，让策略知道哪些动作当前看不出区别，但是长期更好
    returns = []
    discounted_sum = 0.0

    for reward in reversed(rewards):
        discounted_sum = reward + gamma * discounted_sum
        returns.append(discounted_sum)

    returns.reverse()
    returns_tensor = torch.tensor(returns, dtype=torch.float32)
    return (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)


def run_episode(env: gym.Env, policy: PolicyNet, gamma: float) -> tuple[torch.Tensor, float, int]:
    obs, info = env.reset()
    del info

    log_probs: list[torch.Tensor] = []
    rewards: list[float] = []
    done = False
    steps = 0

    while not done:
        action, log_prob = choose_action(policy, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        del info

        log_probs.append(log_prob)
        rewards.append(reward)
        done = terminated or truncated
        steps += 1

    returns = compute_returns(rewards, gamma)
    # loss = - 选中动作的对数概率 * 这一步的长期收益
    # torch要最小化loss,但是rl要最大化汇报
    # 如果某个动作return高,就希望这个动作以后更容易被选中,也就是希望log_prob变大
    policy_loss = -(torch.stack(log_probs) * returns).sum()
    total_reward = float(sum(rewards))
    return policy_loss, total_reward, steps


def evaluate(env: gym.Env, policy: PolicyNet, episodes: int = 5) -> None:
    for episode in range(episodes):
        obs, info = env.reset()
        del info
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                logits = policy(obs_tensor)
                action = int(torch.argmax(logits).item())

            obs, reward, terminated, truncated, info = env.step(action)
            del info
            total_reward += reward
            steps += 1
            done = terminated or truncated

        print(f"Eval Episode {episode + 1}: reward={total_reward}, steps={steps}")


def main() -> None:
    env = gym.make("CartPole-v1", render_mode=None)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNet(obs_dim, action_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    gamma = 0.99
    num_episodes = 300

    for episode in range(num_episodes):
        optimizer.zero_grad()
        policy_loss, total_reward, steps = run_episode(env, policy, gamma)
        policy_loss.backward()
        optimizer.step()

        if (episode + 1) % 20 == 0:
            print(
                f"Episode {episode + 1:3d} | reward={total_reward:6.1f} | "
                f"steps={steps:3d} | loss={policy_loss.item():8.3f}"
            )

    print("\n训练结束，开始评估：")
    evaluate(env, policy)
    env.close()


if __name__ == "__main__":
    main()
