import torch
from torch import nn
from common import diff
import math


class MLP(nn.Module):
    def __init__(self, inputs, outputs, cfg):
        super().__init__()
        dims = [inputs] + [cfg["width"]] * cfg["hidden_layers"] + [outputs]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layer = nn.Linear(a, b, dtype=torch.float32)
            nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.uniform_(layer.bias, -1.0 / math.sqrt(a), 1.0 / math.sqrt(a))
            layers.extend([layer, nn.Tanh()])
        self.net = nn.Sequential(*layers[:-1])

    def forward(self, x):
        return self.net(x)


def stress_le1(model, x, nu, second=True):
    u = model(x)
    du = diff(u[:, 0:1], x, create_graph=second)
    dv = diff(u[:, 1:2], x, create_graph=second)
    sxx = (du[:, 0:1] + nu * dv[:, 1:2]) / (1 - nu**2)
    syy = (dv[:, 1:2] + nu * du[:, 0:1]) / (1 - nu**2)
    sxy = (du[:, 1:2] + dv[:, 0:1]) / (2 * (1 + nu))
    return u, torch.cat([sxx, syy, sxy], dim=1)


def equilibrium_le1(stress, x, create_graph=True):
    dxx = diff(stress[:, 0:1], x, create_graph=create_graph)
    dyy = diff(stress[:, 1:2], x, create_graph=create_graph)
    dxy = diff(stress[:, 2:3], x, create_graph=create_graph)
    return torch.cat([dxx[:, 0:1] + dxy[:, 1:2], dxy[:, 0:1] + dyy[:, 1:2]], dim=1)


def traction(stress, normal):
    return torch.stack(
        [
            stress[:, 0] * normal[:, 0] + stress[:, 2] * normal[:, 1],
            stress[:, 2] * normal[:, 0] + stress[:, 1] * normal[:, 1],
        ],
        dim=1,
    )
