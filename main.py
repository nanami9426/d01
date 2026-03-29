from __future__ import annotations

import gymnasium as gym
import alg.reinforce as rf
import alg.qlearning as ql

from torch.optim import Adam

from models.policynet import PolicyNet
from models.qnet import QNet

def main() -> None:
    env = gym.make("CartPole-v1", render_mode=None)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    # policy = PolicyNet(obs_dim=obs_dim, action_dim=action_dim)
    # optimizer = Adam(policy.parameters())
    # rf.train(env=env, policy=policy, optimizer=optimizer, episodes=500, gamma=0.99)
    qnet = QNet(obs_dim=obs_dim, action_dim=action_dim)
    optimizer = Adam(qnet.parameters(), lr=1e-3)
    ql.train(env=env, qnet=qnet, optimizer=optimizer, episodes=500, gamma=0.99,
        epsilon=0.3, epsilon_min=0.05, target_update_freq=200, buffer_capacity=10000,
        batch_size=64, learning_starts=256, eval_interval=50, eval_episodes=5,
    )


if __name__ == "__main__":
    main()
