import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import normalize
import torch


class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim)
        )

    def forward(self, x):
        return self.decoder(x)





class Network(nn.Module):
    def __init__(self, view, input_size, feature_dim, high_feature_dim, class_num, device, beta):
        super(Network, self).__init__()
        self.encoders = []
        self.decoders = []

        for v in range(view):
            self.encoders.append(Encoder(input_size[v], feature_dim).to(device))
            self.decoders.append(Decoder(input_size[v], feature_dim).to(device))

        self.encoders = nn.ModuleList(self.encoders)
        self.decoders = nn.ModuleList(self.decoders)

        self.feature_contrastive_module = nn.Sequential(
            nn.Linear(feature_dim, high_feature_dim),

        )
        self.label_contrastive_module = nn.Sequential(
            nn.Linear(feature_dim, class_num),
            nn.Softmax(dim=1)
        )

        self.view = view
        self.beta = beta

    def forward(self, xs):
        hs = []
        qs = []
        xrs = []
        zs = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            h = normalize(self.feature_contrastive_module(z), dim=1)
            q = self.label_contrastive_module(z)
            xr = self.decoders[v](z)
            hs.append(h)
            zs.append(z)
            qs.append(q)
            xrs.append(xr)
        return hs, qs, xrs, zs,

    def forward_plot(self, xs):
        zs = []
        hs = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            zs.append(z)
            h = self.feature_contrastive_module(z)
            hs.append(h)
        return zs, hs

    def forward_cluster(self, xs):
        qs = []
        preds = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            q = self.label_contrastive_module(z)
            pred = torch.argmax(q, dim=1)
            qs.append(q)
            preds.append(pred)
        return qs, preds

    def forward_fusion(self, zs, xhats, xs, eps=1e-6):

        V = len(zs)
        B = zs[0].size(0)
        device = zs[0].device

        errors = []
        for v in range(V):
            x = xs[v].view(B, -1)
            xhat = xhats[v].view(B, -1)
            err_v = ((x - xhat) ** 2).sum(dim=1)
            errors.append(err_v)
        E = torch.stack(errors, dim=1)

        mu = E.mean(dim=1, keepdim=True)
        sigma = E.std(dim=1, keepdim=True).clamp(min=eps)
        E_std = (E - mu) / sigma

        logits = -E_std/self.beta

        alphas = F.softmax(logits, dim=1)

        Z = torch.stack(zs, dim=1)
        alphas_unsq = alphas.unsqueeze(-1)
        z_fusion = (alphas_unsq * Z).sum(dim=1)

        xrs_fusion = []
        for v in range(self.view):  # self.view = V
            xr = self.decoders[v](z_fusion)  # 用视图 v 的解码器重构
            xrs_fusion.append(xr)


        h_fusion = normalize(self.feature_contrastive_module(z_fusion),dim=1)
        q_fusion = self.label_contrastive_module(z_fusion)

        return z_fusion, xrs_fusion, h_fusion, q_fusion


