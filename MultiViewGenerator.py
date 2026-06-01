import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiViewGenerator(nn.Module):
    def __init__(self, input_dim, num_views, hidden_dim=512, noise_scale=0.2):
        super(MultiViewGenerator, self).__init__()
        self.num_views = num_views
        self.noise_scale = noise_scale

        self.generators = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
                nn.Tanh()

            ) for _ in range(num_views)
        ])

    def forward(self, x, view_idx):
        delta = self.generators[view_idx](x)
        delta = self.noise_scale * delta
        return x + delta
