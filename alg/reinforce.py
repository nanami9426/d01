import torch.nn as nn
import torch
from torch.distributions import Categorical
from typing import List, Tuple
import gymnasium as gym
from models.policynet import PolicyNet

def choose_action(policy: nn.Module, obs: List[float]) -> Tuple[int, torch.Tensor]:
    obs = torch.tensor(obs, dtype=torch.float32)
    logits = policy(obs)
    dist = Categorical(logits=logits)
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)

def compute_returns(rewards: List[float], gamma: float=0.99) -> torch.Tensor:
    # G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2}...
    # 给每个动作一个长期评分，让策略知道哪些动作当前看不出区别，但是长期更好
    returns = []
    discounted_sum = 0.
    for reward in reversed(rewards):
        discounted_sum = reward + gamma * discounted_sum
        returns.append(discounted_sum)
    returns.reverse()
    returns = torch.tensor(returns, dtype=torch.float32)
    return (returns - returns.mean()) / (returns.std() + 1e-8)

def compute_loss(log_probs: List[torch.Tensor], rewards: List[float], gamma: float=0.99) -> torch.Tensor:
    returns = compute_returns(rewards, gamma)
    # loss = - 选中动作的对数概率 * 这一步的长期收益
    # torch要最小化loss,但是rl要最大化汇报
    # 如果某个动作return高,就希望这个动作以后更容易被选中,也就是希望log_prob变大
    # 所以要让loss变小，而reward是标量，所以只能让log_prob变大
    policy_loss = -(torch.stack(log_probs) * returns).sum()
    return policy_loss

def run_episode(env: gym.Env, policy: PolicyNet, gamma: float) -> Tuple[torch.Tensor, float, int]:
    obs, _ = env.reset()
    log_probs = []
    rewards = []
    steps = 0
    done = False
    while not done:
        action, log_prob = choose_action(policy=policy, obs=obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        steps += 1
        done = terminated or truncated
    policy_loss = compute_loss(log_probs=log_probs, rewards=rewards, gamma=gamma)
    total_reward = sum(rewards)
    return policy_loss, total_reward, steps
