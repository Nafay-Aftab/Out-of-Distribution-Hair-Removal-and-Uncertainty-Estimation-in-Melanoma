"""Grad-CAM visual explainability for melanoma classification models."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Gradient-weighted Class Activation Mapping on the final convolutional block."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_inp, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, input_tensor: torch.Tensor) -> Tuple[np.ndarray, float]:
        """Compute normalized Grad-CAM heatmap in [0, 1] and melanoma probability.

        Args:
            input_tensor: Normalized tensor of shape (1, 3, H, W).
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logit = self.model(input_tensor)
        prob = float(torch.sigmoid(logit).item())
        logit.sum().backward()

        assert self.activations is not None and self.gradients is not None
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np.astype(np.float32), prob


def overlay_gradcam(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a [0, 1] Grad-CAM heatmap onto a uint8 RGB image."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
