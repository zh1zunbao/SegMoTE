import math

import torch
from torch import nn
from torch.nn import functional as F


class DirichletFusionHead(nn.Module):
    """Map expert mask logits to background and foreground concentrations."""

    def __init__(self, num_experts):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(num_experts, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 2, kernel_size=1),
        )

    def forward(self, expert_logits):
        logits = self.layers(expert_logits.to(self.layers[0].weight.dtype))
        return F.softplus(logits.float()) + 1.0


def dirichlet_log_odds(alpha):
    """Convert binary Dirichlet concentrations to foreground log-odds."""
    return alpha[:, 1:2].log() - alpha[:, :1].log()


def dirichlet_statistics(alpha):
    """Return foreground log-odds, vacuity in [0, 1], and expected entropy in nats."""
    alpha = alpha.float()
    strength = alpha.sum(dim=1, keepdim=True)
    probabilities = alpha / strength
    uncertainty = 2.0 / strength
    expected_entropy = (
        probabilities * ((strength + 1.0).digamma() - (alpha + 1.0).digamma())
    ).sum(dim=1, keepdim=True).clamp(0.0, math.log(2.0))
    return dirichlet_log_odds(alpha), uncertainty, expected_entropy


def evidential_loss(alpha, target, *, kl_weight=0.0):
    """Combine foreground Dice, expected cross-entropy and annealed masked KL.

    Alpha has background and foreground channels. Target contains binary 0/1
    values with shape [B, H, W] or [B, 1, H, W].
    """
    if alpha.ndim != 4 or alpha.shape[1] != 2:
        raise ValueError("alpha must have shape [B, 2, H, W]")
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if target.shape != alpha[:, 1:2].shape:
        raise ValueError("target must match alpha's batch and spatial dimensions")
    if not torch.all((target == 0) | (target == 1)):
        raise ValueError("target must contain binary 0/1 values")

    alpha = alpha.float()
    target = target.float()
    class_target = torch.cat((1.0 - target, target), dim=1)
    strength = alpha.sum(dim=1, keepdim=True)
    foreground = alpha[:, 1:2] / strength
    intersection = (foreground * target).sum(dim=(1, 2, 3))
    total = (foreground + target).sum(dim=(1, 2, 3))
    dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (total + 1e-6)).mean()
    expected_cross_entropy = (class_target * (strength.digamma() - alpha.digamma())).sum(dim=1).mean()

    # Masking the true class gives Beta(1, a) up to swapping channels.
    # KL to Beta(1, 1) then reduces to log(a) - (a - 1) / a.
    wrong_evidence = ((alpha - 1.0) * (1.0 - class_target)).sum(dim=1)
    kl = wrong_evidence.log1p() - wrong_evidence / (1.0 + wrong_evidence)
    return dice_loss + expected_cross_entropy + kl_weight * kl.mean()
