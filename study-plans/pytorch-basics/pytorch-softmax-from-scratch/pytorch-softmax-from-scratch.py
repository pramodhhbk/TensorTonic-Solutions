import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    
    shift = torch.exp(logits - torch.max(logits,dim=1,keepdim=True).values)
    return shift / torch.sum(shift,dim=1,keepdim=True)