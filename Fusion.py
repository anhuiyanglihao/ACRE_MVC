import torch
from torch import nn


class FusionModule(nn.Module):
    def __init__(self, num_views):
        super(FusionModule, self).__init__()
        self.view_weights = nn.Parameter(torch.ones(num_views))

    def forward(self, qs):
        weights = torch.softmax(self.view_weights, dim=0)
        q_fusion = sum(w * q for w, q in zip(weights, qs))
        return q_fusion, weights






