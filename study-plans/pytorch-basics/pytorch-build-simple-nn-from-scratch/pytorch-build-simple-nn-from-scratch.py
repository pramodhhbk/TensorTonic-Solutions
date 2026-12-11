import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, out_features: int):
        super().__init__()
        self.linear1 = nn.Linear(in_features,hidden_size)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_size,out_features)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, out_features).
        """
        z = self.linear1(x)
        act = self.relu(z)
        op = self.linear2(act)

        return op
