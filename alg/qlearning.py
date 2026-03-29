import torch.nn as nn
import torch
from torch.distributions import Categorical
from typing import List, Tuple
import gymnasium as gym
from utils.choose import choose_action

# Q(s,a) = Q(s,a) + lr * [R(s,a) + gamma * maxQ(s',a') - Q(s,a)]

class QAlg:
    def __init__(self, obs_dim, action_dim):
        self.q_table = torch.ones(obs_dim, action_dim)
        
        
def _compute_returns():
    
    return