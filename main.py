from __future__ import annotations

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical
from models.policynet import PolicyNet
import alg.reinforce as reinforce
from utils.evaluate import evaluate


def main() -> None:
    env = gym.make("CartPole-v1", render_mode=None)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNet(obs_dim, action_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    gamma = 0.99
    num_episodes = 500

    for episode in range(num_episodes):
        optimizer.zero_grad()
        policy_loss, total_reward, steps = reinforce.run_episode(env, policy, gamma)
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
