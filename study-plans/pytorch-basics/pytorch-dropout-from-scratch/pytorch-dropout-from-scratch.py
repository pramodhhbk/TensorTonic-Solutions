import torch
import torch.nn as nn

class Dropout(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training == False or self.p==0.0:
            return x.to(torch.float32)
        elif self.p == 1.0:
            return torch.zeros_like(x,dtype=torch.float32)
        mask = (torch.rand_like(x)>=self.p).to(torch.float32)
        return (x * mask) / (1.0 - self.p)