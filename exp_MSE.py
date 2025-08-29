from torch import nn
import torch

class Expectation_based_MSE(nn.Module):
    def __init__(self, num_classes: int, lamda: float):
        super().__init__()
        self.num_classes = num_classes
        self.lamda = lamda
    
    def params(self, logits: torch.Tensor):
        """     Convert the logits to a discrete probability mass function and compute mean and variance for a discrete categorical distribution    """
        p = torch.softmax(logits, dim=1)  
        indices = torch.arange(logits.shape[1], device=logits.device, dtype=logits.dtype)
        mean = torch.sum(p*indices, dim=1) 
        var = torch.sum(p*(indices - mean.unsqueeze(1)) ** 2, dim=1)
        return mean, var 
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor): 
        """    Compute loss by minimizing variance and mean difference    """
        mu = target.float()
        mean, var = self.params(logits)
        return torch.mean((mu-mean)**2) + self.lamda * torch.mean(var)
