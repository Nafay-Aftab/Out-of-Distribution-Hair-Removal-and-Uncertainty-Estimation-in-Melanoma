"""DullRazor morphological hair removal and synthetic hair perturbation utilities.

Reference:
    T. Lee, V. Ng, R. Gallagher, A. Coldman, and D. McLean,
    "Dullrazor: A software approach to hair removal from images,"
    Computers in Biology and Medicine, vol. 27, no. 6, pp. 533-543, 1997.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DullRazorConfig:
    """Configuration parameters for directional morphological hair removal."""

    kernel_length: int = 13
    num_orientations: int = 4  # 0, 45, 90, 135 degrees
    blackhat_threshold: int = 22
    min_component_area: int = 14
    min_aspect_ratio: float = 2.4
    max_fill_ratio: float = 0.35
    vignette_gray_threshold: int = 30
    border_margin: int = 8
    dilate_kernel_size: int = 3
    dilate_iterations: int = 1
    inpaint_radius: int = 3
    inpaint_method: str = "telea"  # "telea" or "ns"


def _create_line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Create a 1-pixel-wide binary linear structuring element at a given angle."""
    k = np.zeros((length, length), dtype=np.uint8)
    center = length // 2
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad)
    dy = np.sin(rad)
    half = length / 2.0
    x0 = int(round(center - half * dx))
    y0 = int(round(center - half * dy))
    x1 = int(round(center + half * dx))
    y1 = int(round(center + half * dy))
    x0, x1 = np.clip([x0, x1], 0, length - 1)
    y0, y1 = np.clip([y0, y1], 0, length - 1)
    cv2.line(k, (int(x0), int(y0)), (int(x1), int(y1)), 1, thickness=1)
    return k


def detect_hair_mask(
    image_rgb: np.ndarray,
    config: DullRazorConfig = DullRazorConfig(),
) -> Tuple[np.ndarray, float]:
    """Detect dark linear hair structures via multi-directional morphological closing.

    Excludes dark circular dermoscope vignette borders and compact pigment globules
    to minimize false removal of diagnostic lesion structures.
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Exclude dark circular dermoscope vignette & image frame borders
    valid_fov = (gray > config.vignette_gray_threshold).astype(np.uint8)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    valid_fov = cv2.erode(valid_fov, erode_k)
    m = config.border_margin
    if m > 0:
        valid_fov[:m, :] = 0
        valid_fov[-m:, :] = 0
        valid_fov[:, :m] = 0
        valid_fov[:, -m:] = 0

    angles = np.linspace(0.0, 180.0, config.num_orientations, endpoint=False)
    responses = []
    for angle in angles:
        kernel = _create_line_kernel(config.kernel_length, float(angle))
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        responses.append(cv2.subtract(closed, gray))

    max_response = np.max(np.stack(responses, axis=0), axis=0) * valid_fov

    _, raw_mask = cv2.threshold(
        max_response, config.blackhat_threshold, 255, cv2.THRESH_BINARY
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_mask, connectivity=8
    )
    filtered_mask = np.zeros_like(raw_mask)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        w = max(int(stats[label_id, cv2.CC_STAT_WIDTH]), 1)
        h = max(int(stats[label_id, cv2.CC_STAT_HEIGHT]), 1)
        aspect = max(w / h, h / w)
        fill_ratio = area / float(w * h)
        if area >= config.min_component_area and (
            aspect >= config.min_aspect_ratio or fill_ratio <= config.max_fill_ratio
        ):
            filtered_mask[labels == label_id] = 255

    if config.dilate_iterations > 0 and np.any(filtered_mask):
        dil_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.dilate_kernel_size, config.dilate_kernel_size)
        )
        filtered_mask = cv2.dilate(
            filtered_mask, dil_kernel, iterations=config.dilate_iterations
        )

    hair_fraction = float(np.count_nonzero(filtered_mask)) / float(filtered_mask.size)
    return filtered_mask, hair_fraction


def apply_dullrazor(
    image_rgb: np.ndarray,
    config: DullRazorConfig = DullRazorConfig(),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply DullRazor morphological hair detection and inpainting."""
    mask, hair_fraction = detect_hair_mask(image_rgb, config=config)
    if not np.any(mask):
        return image_rgb.copy(), mask, 0.0

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    flag = cv2.INPAINT_TELEA if config.inpaint_method == "telea" else cv2.INPAINT_NS
    inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=config.inpaint_radius, flags=flag)
    cleaned_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    return cleaned_rgb, mask, hair_fraction


def add_synthetic_hairs(
    image_rgb: np.ndarray,
    num_hairs: int = 20,
    seed: int = 42,
    thickness_range: Tuple[int, int] = (1, 2),
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlay realistic curved dark hair strands onto a dermoscopic image for stress testing."""
    rng = np.random.default_rng(seed)
    h, w = image_rgb.shape[:2]
    occluded = image_rgb.copy().astype(np.float32)
    gt_mask = np.zeros((h, w), dtype=np.uint8)

    for _ in range(num_hairs):
        p0 = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.35 * min(h, w), 0.95 * max(h, w))
        p2 = p0 + np.array([np.cos(angle), np.sin(angle)]) * length
        mid = 0.5 * (p0 + p2)
        perp = np.array([-np.sin(angle), np.cos(angle)]) * rng.uniform(-0.25 * length, 0.25 * length)
        p1 = mid + perp

        ts = np.linspace(0.0, 1.0, 40)[:, None]
        pts = ((1 - ts) ** 2) * p0 + 2 * (1 - ts) * ts * p1 + (ts ** 2) * p2
        pts_int = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        thick = int(rng.integers(thickness_range[0], thickness_range[1] + 1))

        cv2.polylines(gt_mask, [pts_int], isClosed=False, color=255, thickness=thick, lineType=cv2.LINE_AA)

        hair_color = np.array([rng.uniform(15, 45), rng.uniform(10, 35), rng.uniform(8, 28)], dtype=np.float32)
        strand_layer = np.zeros_like(occluded)
        alpha_layer = np.zeros((h, w), dtype=np.float32)
        cv2.polylines(strand_layer, [pts_int], isClosed=False, color=hair_color.tolist(), thickness=thick, lineType=cv2.LINE_AA)
        cv2.polylines(alpha_layer, [pts_int], isClosed=False, color=float(rng.uniform(0.75, 0.95)), thickness=thick, lineType=cv2.LINE_AA)
        alpha_3 = alpha_layer[..., None]
        occluded = occluded * (1.0 - alpha_3) + strand_layer * alpha_3

    return np.clip(occluded, 0, 255).astype(np.uint8), gt_mask
