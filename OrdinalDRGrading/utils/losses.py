from torch import nn
import torch
from einops import repeat, rearrange
import torch.nn.functional as F
import numpy as np
from scipy.special import softmax
from torch import Tensor
from torch.nn import CrossEntropyLoss
from torch.nn.functional import one_hot

"""  Our proposed ordinal method  """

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
    
    
"""
Implementation from: https://github.com/Trustworthy-AI-UU-NKI/Federated_Ordinal_Learning 
Publication: Corbetta, V., Beets-Tan, R., Cardoso, J. S., & Silva, W. (2025). Understanding the Impact of Client Heterogeneity on Ordinal Classification in Federated Medical Image Analysis. In Medical Imaging with Deep Learning.
Paper link: https://openreview.net/pdf?id=44K3Ep53Ub

Loss was introduced introduced by Frank, E., & Hall, M. (2001, August). A simple approach to ordinal classification. In European conference on machine learning (pp. 145-156). Berlin, Heidelberg: Springer Berlin Heidelberg.
Paper link: https://www.researchgate.net/publication/226877154_A_Simple_Approach_to_Ordinal_Classification
"""

class OrdinalEncodingLoss(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def to_classes(self, Phat: torch.Tensor):
        mode_class = Phat.argmax(1)
        Pc = torch.cumsum(Phat, 1)
        median_class = torch.sum(Pc < 0.5, 1)
        return mode_class, median_class

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        device = logits.device

        # Create ordinal targets
        num_classes_ = repeat(
            torch.arange(self.num_classes, device=device), "n -> b n", b=target.shape[0]
        )
        target_ = (target[:, None] > num_classes_).float()

        # Compute binary cross-entropy loss
        loss = F.binary_cross_entropy_with_logits(logits, target_)

        # Convert mass distribution into probabilities
        Phat = torch.sigmoid(logits)
        Phat = torch.cat((1 - Phat[:, :1], Phat[:, :-1] - Phat[:, 1:], Phat[:, -1:]), 1)
        Phat = torch.clamp(Phat, 0, 1)
        mode_class, median_class = self.to_classes(Phat=Phat)
        
        return loss, mode_class
    

    
"""
UnimodalNet (UN) and Wasserstein-Unimodal-Wasserstein (WU-Wass):
Code implementation from https://github.com/rpmcruz/unimodal-ordinal-regression/blob/main/losses.py
Publication: J. S. Cardoso, R. P. M. Cruz and T. Albuquerque, "Unimodal Distributions for Ordinal Regression," in IEEE Transactions on Artificial Intelligence, doi: 10.1109/TAI.2025.3549740.

"""
    
def fact(x):
    return torch.exp(torch.lgamma(x+1))

def log_fact(x):
    return torch.lgamma(x+1)

def to_classes(probs, method=None):
    # method can be:
    # "mode" = class with highest probability (argmax) [default]
    # "mean" = expectation average of the probabilities distribution
    # "median" = median weighted by the probabilities distribution
    assert method in (None, 'mode', 'mean', 'median')
    if method == 'mean':  # also called expectation trick by Beckham
        K = probs.shape[1]
        kk = torch.arange(K, device=probs.device, dtype=torch.float32)[None]
        return torch.round(torch.sum(kk * probs, 1)).long()
    elif method == 'median':
        # the weighted median is the value whose cumulative probability is 0.5
        Pc = torch.cumsum(probs, 1)
        return torch.sum(Pc < 0.5, 1)
    else:  # default=mode
        return probs.argmax(1)

# we are using softplus instead of relu since it is smoother to optimize.
# as in http://proceedings.mlr.press/v70/beckham17a/beckham17a.pdf
approx_relu = F.softplus
relu = F.relu
ce = torch.nn.CrossEntropyLoss(reduction='none')


class OrdinalLoss(torch.nn.Module):
    def __init__(self, K):
        super().__init__()
        self.K = K

    def how_many_outputs(self):
        # how many output neurons does this loss require?
        return self.K

    def forward(self, ypred, ytrue):
        # computes the loss
        pass

    def reset_epoch(self):
        # some losses use this method to reset running statistics used, e.g., to
        # compute thresholds
        pass

    def to_proba(self, ypred):
        # output -> probabilities
        pass

    def to_classes(self, ypred, method=None):
        # output -> classes. for an explanation of the 'method' parameter, see
        # the utility function to_classes() above.
        # note: only in rare cases, you need to overload this (e.g., if your
        # loss does not produce probabilities or if it has a special means of
        # computing classes). otherwise, do not overload.
        probs = self.to_proba(ypred)
        classes = to_classes(probs, method)
        return classes

    def to_scores(self, ypred):
        # output -> scalar rank score. by default, the output (if single output)
        # ot the expected value (from the probabilities).
        if self.how_many_outputs() == 1:
            return ypred[:, 0]
        device = ypred.device
        probs = self.to_proba(ypred)
        kk = torch.arange(self.K, device=ypred.device, dtype=torch.float32)[None]
        return torch.sum(kk * probs, 1)

class UnimodalNet(OrdinalLoss):
    def forward(self, ypred, ytrue):
        return ce(self.activation(ypred), ytrue)

    def to_proba(self, ypred):
        return F.softmax(self.activation(ypred), 1)

    def activation(self, ypred):
        # first use relu: we need everything positive
        # for differentiable reasons, we use softplus
        ypred = approx_relu(ypred)
        # if output=[X,Y,Z] => pos_slope=[X,X+Y,X+Y+Z]
        # if output=[X,Y,Z] => neg_slope=[Z,Z+Y,Z+Y+X]
        pos_slope = torch.cumsum(ypred, 1)
        neg_slope = torch.flip(torch.cumsum(torch.flip(ypred, [1]), 1), [1])
        ypred = torch.minimum(pos_slope, neg_slope)
        return ypred

def unimodal_wasserstein(p, mode):
    # Returns the closest unimodal distribution to p with the given mode.
    # Return tuple:
    # 0: total transport cost
    # 1: closest unimodal distribution
    import numpy as np
    from scipy.spatial.distance import squareform, pdist
    from scipy.optimize import linprog
    assert abs(p.sum()-1) < 1e-6, 'Expected normalized probability mass.'
    assert np.any(p >= 0), 'Expected nonnegative probabilities.'
    assert len(p.shape) == 1, 'Probabilities p must be a vector.'
    assert 0 <= mode < p.size, 'Invalid mode value.'
    K = p.size
    C = squareform(pdist(np.arange(K)[:, None]))  # cost matrix
    Ap = [([0]*i + [1] + [0]*(K-i-1))*K for i in range(K)]
    Ai = [[0]*i*K + [1]*K + [-1]*K + [0]*(K-i-2)*K if i < mode else
          [0]*i*K + [-1]*K + [1]*K + [0]*(K-i-2)*K for i in range(K-1)]
    result = linprog(C.ravel(), A_ub=Ai, b_ub=np.zeros(K-1), A_eq=Ap, b_eq=p)
    T = result.x.reshape(K, K)
    return (T*C).sum(), T.sum(1)

def emd(p, q):
    # https://en.wikipedia.org/wiki/Earth_mover%27s_distance
    pp = p.cumsum(1)
    qq = q.cumsum(1)
    return torch.sum(torch.abs(pp-qq), 1)

def is_unimodal(p):
    # checks (true/false) whether the given probability vector is unimodal. this
    # function is not used by the following classes, but it is used in the paper
    # to compute the "% times unimodal" metric
    zero = torch.zeros(1, device=p.device)
    p = torch.sign(torch.round(torch.diff(p, prepend=zero, append=zero), decimals=2))
    p = torch.diff(p[p != 0])
    p = p[p != 0]
    return len(p) <= 1

class WassersteinUnimodal_KLDIV(OrdinalLoss):
    def __init__(self, K, lamda=100.):
        super().__init__(K)
        self.lamda = lamda

    def forward(self, ypred, ytrue):
        probs = F.softmax(ypred, 1)
        probs_log = F.log_softmax(ypred, 1)
        closest_unimodal = torch.stack([
            torch.tensor(unimodal_wasserstein(phat, y)[1], dtype=torch.float32, device=ytrue.device)
            for phat, y in zip(probs.cpu().detach().numpy(), ytrue.cpu().numpy())])
        term = self.distance_loss(probs, probs_log, closest_unimodal)
        return ce(ypred, ytrue) + self.lamda*term

    def distance_loss(self, phat, phat_log, target):
        return torch.sum(F.kl_div(phat_log, target, reduction='none'), 1)

    def to_proba(self, ypred):
        return F.softmax(ypred, 1)

class WassersteinUnimodal_Wass(WassersteinUnimodal_KLDIV):
    def distance_loss(self, phat, phat_log, target):
        # return emd(phat, target) # this is how it was, however this return an error, that the loss is not a scalar, so I apply .mean() here, instead in my code (as the example code from Ricardo does)
        return emd(phat, target) #.mean()




"""
Lp Norm:
Code implementation from: https://github.com/victormvy/ur-exponential-loss/tree/main
Publication: Vargas, V. M., Gutiérrez, P. A., Rosati, R., Romeo, L., Frontoni, E., & Hervás-Martínez, C. (2023). Exponential loss regularisation for encouraging ordinal constraint to shotgun stocks quality assessment. Applied Soft Computing, 138, 110191.
Paper linked here: https://doi.org/10.1016/j.asoc.2023.110191
"""

class UnimodalCrossEntropyLoss(CrossEntropyLoss):
    def __init__(self, num_classes: int = 5, eta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.eta = eta

        # Default class probs initialized to ones
        self.register_buffer('cls_probs', torch.ones(
            num_classes, num_classes).float())

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        y_prob = self.get_buffer('cls_probs')[target]
        target_oh = one_hot(target, self.num_classes)

        y_true = (1.0 - self.eta) * target_oh + self.eta * y_prob

        return super().forward(input, y_true)

def get_exponential_probabilities(n, p = 1.0):
	probs = []

	for true_class in range(0, n):
		probs.append(-np.abs(np.arange(0, n) - true_class)**p)

	return softmax(np.array(probs), axis=1)

class ExponentialCrossEntropyLoss(UnimodalCrossEntropyLoss):
    def __init__(self, num_classes: int = 5, eta: float = 1.0, p = 1.0, **kwargs): #__init__(self, num_classes: int = 5, eta: float = 0.85, p = 1.0, **kwargs):
        super().__init__(num_classes, eta, **kwargs)

        if p < 1.0 or p > 2.0:
            # raise ValueError('p must be in the range [1.0, 2.0]')
            Warning("p must be in the range [1.0, 2.0]! Are you using the L_p loss?")

        self.p = p

        self.cls_probs = torch.tensor(
            get_exponential_probabilities(num_classes, p=self.p)).float()
 
 
"""
Mean-Variance Loss (MVL):
Publication: H. Pan, H. Han, S. Shan, and X. Chen. “Mean-variance loss for deep age estimation from a face”. In: Proceedings of the IEEE conference on computer vision and pattern recognition. 2018, pp. 5285–5294. doi: 10.1109/CVPR.2018.00554.
Paper linked here: https://openaccess.thecvf.com/content_cvpr_2018/papers/Pan_Mean-Variance_Loss_for_CVPR_2018_paper.pdf
"""       
class MVL(nn.Module):
    def __init__(self, num_classes: int, alpha_1: float, alpha_2: float):
        super().__init__()
        self.num_classes = num_classes
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
    
    def params(self, logits: torch.Tensor):
        # Convert logits to valid probabilities
        p = torch.softmax(logits, dim=1) 
        indices = torch.arange(logits.shape[1], device=logits.device, dtype=logits.dtype)  # Index positions
        mean = torch.sum(p * indices, dim=1)  # Compute mean per row
        var = torch.sum(p * (indices - mean.unsqueeze(1)) ** 2, dim=1)  # Compute variance per row
        return mean, var
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor): # when using MSE 
        """Compute loss by minimizing variance and mean difference"""
        mu = target.float()  # Convert target class to float for computations
        mean, var = self.params(logits)
        mean_loss = 1/(2*logits.shape[0]) * torch.sum((mu - mean) ** 2)  
        variance_loss = 1/logits.shape[0] * torch.sum(var)
        ce_loss = F.cross_entropy(logits, target, reduction="mean") 
        loss = ce_loss + self.alpha_1 * mean_loss + self.alpha_2 * variance_loss
        return loss