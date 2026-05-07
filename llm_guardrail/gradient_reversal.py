import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """Gradient Reversal Layer (Ganin & Lempitsky 2015).

    Forward: identity
    Backward: multiply gradient by -eta
    """

    @staticmethod
    def forward(ctx, x, eta):
        ctx.eta = eta
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.eta, None


class GradientReversal(nn.Module):
    """Wrapper module for GradientReversalFunction."""

    def __init__(self, eta: float = 0.1):
        super().__init__()
        self.eta = eta

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.eta)
