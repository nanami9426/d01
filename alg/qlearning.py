import torch.nn as nn
import torch
from torch.distributions import Categorical
from typing import List, Tuple
import gymnasium as gym
from models.qnet import QNet
import torch.nn.functional as F

from utils.evaluate import evaluate

# Q(s,a) = Q(s,a) + lr * [R(s,a) + gamma * maxQ(s',a') - Q(s,a)]

        
    
def _choose_action(qnet: QNet, obs: List[float], epsilon: float, action_dim: int) -> int:
    # 以epsilon概率随机探索，否则选择Q值最大的动作
    if torch.rand(1).item() < epsilon:
        return int(torch.randint(0, action_dim, (1,)).item())
    obs = torch.tensor(obs, dtype=torch.float32)
    with torch.no_grad():
        q_values = qnet(obs)
    return int(torch.argmax(q_values).item())
    


def _run_episode(env: gym.Env, qnet: QNet, gamma: float, epsilon: float, action_dim: int,
                optimizer: torch.optim.Optimizer) -> Tuple[torch.Tensor, float, int]:
    obs, _ = env.reset()
    steps = 0
    done = False
    episode_reward = 0.
    losses = []
    while not done:
        action = _choose_action(qnet=qnet, obs=obs, epsilon=epsilon, action_dim=action_dim)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward
        steps += 1
        done = terminated or truncated
        obs_tensor = torch.tensor(obs, dtype=torch.float32)
        next_obs_tensor = torch.tensor(next_obs, dtype=torch.float32)
        reward_tensor = torch.tensor(reward, dtype=torch.float32)
        
        # 当前Q(s,a)
        q_values = qnet(obs_tensor)
        q_value = q_values[action]
        
        # R(s,a) + gamma * maxQ(s',a')
        with torch.no_grad():
            next_q_values = qnet(next_obs_tensor)
            max_next_q = torch.max(next_q_values)
            # 如果终止了，就没有未来回报了
            target = reward_tensor if done else reward_tensor + gamma * max_next_q
        loss = F.mse_loss(q_value, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        obs = next_obs
    mean_loss = sum(losses) / len(losses) if losses else 0.
    return mean_loss, episode_reward, steps


def train(env: gym.Env, qnet: QNet, optimizer: torch.optim.Optimizer, episodes: int, gamma: float, epsilon: float):
    action_dim = qnet.action_dim
    for episode in range(episodes):
        mean_loss, episode_reward, steps = _run_episode(env=env, qnet=qnet, gamma=gamma, epsilon=epsilon, action_dim=action_dim, optimizer=optimizer)
        if (episode + 1) % 20 == 0:
            print(
                f"Episode {episode + 1:3d} | reward={episode_reward:6.1f} | "
                f"steps={steps:3d} | loss={mean_loss:8.3f}"
            )
    print("\n训练结束，开始评估：")
    evaluate(env, qnet)
    env.close()