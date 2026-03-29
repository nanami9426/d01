import torch.nn as nn

class QNet(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        self.obs_dim = obs_dim
        self.action_dim = action_dim
    
    def forward(self, obs):
        return self.net(obs)
    
    