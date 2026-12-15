import torch

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> float:
    """
    Returns the mean loss as a Python float.
    """
    if method == "mse":
        return ((pred-target)**2).mean()

    elif method == "cross_entropy":
        sub = pred - pred.max(dim=-1,keepdim=True).values
        exp_sub = sub.exp()
        lse = exp_sub.sum(dim=1).log()
        final = sub - lse.unsqueeze(-1)
        row_indices = torch.arange(pred.size(0))
        sample = -final[row_indices,target]
        return sample.mean()

    elif method == "huber":
        error = torch.abs(pred - target)
        loss = torch.where(error<=delta, 1/2 * (error ** 2), delta * (error - (1/2 * delta)))
        return loss.mean()
        

    
        
        
        
        
        