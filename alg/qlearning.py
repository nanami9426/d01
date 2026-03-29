import torch
from typing import List, Tuple
import gymnasium as gym
from models.qnet import QNet
import torch.nn.functional as F
import copy
from utils.evaluate import evaluate
from collections import deque
import random
import numpy as np
from torch.nn.utils import clip_grad_norm_

# Q(s,a) = Q(s,a) + lr * [R(s,a) + gamma * maxQ(s',a') - Q(s,a)]

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        self.global_step = 0

    def add(self, obs, action, reward, next_obs, terminated):
        self.buffer.append((obs, action, reward, next_obs, terminated))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, terminateds = zip(*batch)

        obs = torch.from_numpy(np.array(obs)).float()
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_obs = torch.from_numpy(np.array(next_obs)).float()
        terminateds = torch.tensor(terminateds, dtype=torch.float32)

        return obs, actions, rewards, next_obs, terminateds

    def __len__(self):
        return len(self.buffer)
        
    
def _choose_action(qnet: QNet, obs: List[float], epsilon: float, action_dim: int) -> int:
    # 以epsilon概率随机探索，否则选择Q值最大的动作
    if torch.rand(1).item() < epsilon:
        return int(torch.randint(0, action_dim, (1,)).item())
    obs = torch.tensor(obs, dtype=torch.float32)
    with torch.no_grad():
        q_values = qnet(obs)
    return int(torch.argmax(q_values).item())
    
def _run_episode(env: gym.Env, qnet: QNet, gamma: float, epsilon: float, action_dim: int,
                optimizer: torch.optim.Optimizer, target_qnet: QNet, buffer: ReplayBuffer,
                batch_size: int, target_update_freq: int, learning_starts: int) -> Tuple[torch.Tensor, float, int]:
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
        buffer.global_step += 1
        if buffer.global_step % target_update_freq == 0:
            # target_qnet作为qnet的延迟副本，用于提高训练稳定性
            target_qnet.load_state_dict(qnet.state_dict())
        done = terminated or truncated
        # 对于时间上限截断，仍然保留bootstrap；只有真正终局才切断TD目标
        buffer.add(obs, action, reward, next_obs, terminated)
        
        if len(buffer) >= learning_starts:
            obs_batch, action_batch, reward_batch, next_obs_batch, terminated_batch = buffer.sample(batch_size)
            q_values: torch.Tensor = qnet(obs_batch)
            
            # gather(dim, index) 沿着dim维度取第index个元素的值
            q_value = q_values.gather(1, action_batch.unsqueeze(1)).squeeze(1) # [B]
            
            # R(s,a) + gamma * maxQ(s',a')
            with torch.no_grad():
                next_q_values = target_qnet(next_obs_batch) # [B, action_dim]
                max_next_q = next_q_values.max(dim=1).values # [B]
                target = reward_batch + gamma * max_next_q * (1 - terminated_batch)
            
            loss = F.smooth_l1_loss(q_value, target)
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(qnet.parameters(), max_norm=10.0)
            losses.append(loss.item())
            optimizer.step()

        obs = next_obs
    mean_loss = sum(losses) / len(losses) if losses else 0.
    return mean_loss, episode_reward, steps


def train(env: gym.Env, qnet: QNet, optimizer: torch.optim.Optimizer, episodes: int, gamma: float,
    epsilon: float, target_update_freq: int, buffer_capacity: int, batch_size: int, 
    learning_starts: int = 256,
    epsilon_min: float = 0.05,
    eval_interval: int = 50,
    eval_episodes: int = 5,
):
    buffer = ReplayBuffer(capacity=buffer_capacity)
    target_qnet = copy.deepcopy(qnet)
    target_qnet.eval()
    action_dim = qnet.action_dim
    epsilon_decay = max(0.0, (epsilon - epsilon_min) / max(episodes - 1, 1))
    for episode in range(episodes):
        current_epsilon = max(epsilon_min, epsilon - episode * epsilon_decay)
        mean_loss, episode_reward, steps = _run_episode(
            env=env,
            qnet=qnet,
            gamma=gamma,
            epsilon=current_epsilon,
            action_dim=action_dim,
            optimizer=optimizer,
            target_qnet=target_qnet,
            buffer=buffer,
            batch_size=batch_size,
            target_update_freq=target_update_freq,
            learning_starts=learning_starts,
        )

        if (episode + 1) % 20 == 0:
            print(
                f"Episode {episode + 1:3d} | reward={episode_reward:6.1f} | "
                f"steps={steps:3d} | loss={mean_loss:8.3f} | epsilon={current_epsilon:5.3f}"
            )
        if eval_interval > 0 and (episode + 1) % eval_interval == 0:
            eval_reward = evaluate(env, qnet, episodes=eval_episodes, verbose=False)
            print(f"Greedy Eval {episode + 1:3d} | avg_reward={eval_reward:6.1f}")
    print("\n训练结束，开始评估：")
    evaluate(env, qnet)
    env.close()
