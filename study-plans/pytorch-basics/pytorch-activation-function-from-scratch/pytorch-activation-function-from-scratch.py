import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    if method == "relu":
        return torch.nn.functional.relu(x)

    elif method=="sigmoid":
        return torch.nn.functional.sigmoid(x)

    elif method == "tanh":
        return torch.nn.functional.tanh(x)

    elif method == "leaky_relu":
        return torch.nn.functional.leaky_relu(x)
        
    
