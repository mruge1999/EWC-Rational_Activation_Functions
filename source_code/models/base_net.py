import torch.nn as nn
import torch.nn.functional as F
from rational.torch import Rational
import torch


class Net(nn.Module):
    def __init__(self, layer_sizes, activations):
        super().__init__()

        assert len(layer_sizes) >= 2
        assert len(activations) == len(layer_sizes) - 2

        self.layers = nn.ModuleList(
            [
                nn.Linear(layer_sizes[i], layer_sizes[i + 1])
                for i in range(len(layer_sizes) - 1)
            ]
        )

        self.activations = activations

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == len(self.layers) - 1:
                x = F.log_softmax(x, dim=1)
            else:
                activation = self.activations[i]
                if isinstance(activation, Rational):
                    x = torch.clamp(x, min=-10.0, max=10.0)
                x = activation(x)
        return x
