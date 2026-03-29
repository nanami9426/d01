import torch
from torch.distributions import Categorical
from typing import List, Tuple
import torch.nn as nn

def choose_action(policy: nn.Module, obs: List[float]) -> Tuple[int, torch.Tensor]:
    obs = torch.tensor(obs, dtype=torch.float32)
    logits = policy(obs)
    dist = Categorical(logits=logits)
    action = dist.sample()
    return int(action.item()), dist.log_prob(action)