"""A small supervised policy for normalized state to normalized action."""
import torch
from torch import nn


class BehaviorCloningMLP(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, bounded=True):
        super().__init__()
        layers = [nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
                  nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                  nn.Linear(hidden_dim, action_dim)]
        if bounded:
            layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    model = BehaviorCloningMLP(42, 4)
    batch = torch.randn(8, 42)
    output = model(batch)
    loss = output.square().mean()
    loss.backward()
    assert output.shape == (8, 4)
    assert all(p.grad is not None for p in model.parameters())
    print(model)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("input:", tuple(batch.shape), "output:", tuple(output.shape), "gradient check: OK")
