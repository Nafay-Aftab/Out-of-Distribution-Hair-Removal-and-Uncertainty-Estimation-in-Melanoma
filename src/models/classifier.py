"""Melanoma classification backbone with MC Dropout inference support."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


class MelanomaMCDropoutNet(nn.Module):
    """Transfer-learning ResNet-50 (or EfficientNet-B0) with MC Dropout head.

    Includes an optional feature-level dropout before the classifier projection
    and a two-layer MC Dropout head so test-time stochastic forward passes sample
    both high-level spatial representations and classifier weights while keeping
    BatchNorm running statistics frozen in eval mode.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        dropout_p: float = 0.3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.dropout_p = dropout_p

        if backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
            self.target_layer = self.encoder.layer4[-1]
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            net.classifier = nn.Identity()
            self.encoder = net
            self.target_layer = self.encoder.features[-1]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, 1),
        )
        # Encoder contains no Dropout layers when only the classification head is stochastic;
        # caching deterministic encoder features avoids redundant backbone passes during MC sampling.
        self._encoder_has_dropout = any(
            isinstance(m, (nn.Dropout, nn.Dropout2d)) for m in self.encoder.modules()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        logits = self.head(features).squeeze(-1)
        return logits

    def enable_mc_dropout(self) -> None:
        """Set model to eval mode (freezing BatchNorm), then activate Dropout layers only."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    @torch.no_grad()
    def predict_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """Single deterministic forward pass returning probability P(y=1 | x)."""
        self.eval()
        logits = self.forward(x).float()
        return torch.sigmoid(logits)

    @torch.no_grad()
    def predict_mc(self, x: torch.Tensor, num_passes: int = 50) -> torch.Tensor:
        """Run T stochastic MC Dropout passes returning tensor of shape (T, B)."""
        self.enable_mc_dropout()
        if not self._encoder_has_dropout:
            features = self.encoder(x)
            bsz = features.shape[0]
            rep_features = features.unsqueeze(0).expand(num_passes, bsz, -1).reshape(num_passes * bsz, -1)
            logits = self.head(rep_features).squeeze(-1).reshape(num_passes, bsz).float()
            return torch.sigmoid(logits)
        probs = []
        for _ in range(num_passes):
            logits = self.forward(x).float()
            probs.append(torch.sigmoid(logits))
        return torch.stack(probs, dim=0)

    @torch.no_grad()
    def predict_det_and_mc(self, x: torch.Tensor, num_passes: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute deterministic probability (B,) and T MC probabilities (T, B) sharing encoder pass."""
        if not self._encoder_has_dropout:
            self.eval()
            features = self.encoder(x)
            det_prob = torch.sigmoid(self.head(features).squeeze(-1).float())
            self.enable_mc_dropout()
            bsz = features.shape[0]
            rep_features = features.unsqueeze(0).expand(num_passes, bsz, -1).reshape(num_passes * bsz, -1)
            mc_probs = torch.sigmoid(self.head(rep_features).squeeze(-1).reshape(num_passes, bsz).float())
            return det_prob, mc_probs
        return self.predict_deterministic(x), self.predict_mc(x, num_passes=num_passes)
