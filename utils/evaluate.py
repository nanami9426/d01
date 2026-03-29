import gymnasium as gym
import torch
import torch.nn as nn

def evaluate(env: gym.Env, net: nn.Module, episodes: int = 5, verbose: bool = True) -> float:
    total_rewards = []
    for episode in range(1, episodes + 1):
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                logits = net(obs_tensor)
                action = int(torch.argmax(logits).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        total_rewards.append(total_reward)
        if verbose:
            print(f"Eval Episode {episode}: reward={total_reward}, steps={steps}")
    return float(sum(total_rewards) / len(total_rewards))
