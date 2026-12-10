import torch

def reshape_tensor(x: torch.Tensor, op: str) -> torch.Tensor:
    """
    Returns the reshaped float32 tensor, including a scalar tensor after a complete squeeze.
    """
    if op == "flatten":
        return torch.flatten(x)
    elif op == "squeeze":
        return torch.squeeze(x)
    elif op == "unsqueeze":
        return torch.unsqueeze(x,0)
    elif op == "transpose":
        return x.transpose(1,0)
    elif op == "permute":
        return torch.permute(x,(1,0,2))
    
