"""Reusable image preprocessing operations.

Each function accepts a BGR image (``numpy.ndarray`` of ``uint8``) or a
grayscale image and returns the processed image with the same shape and
channel count. These are standalone building blocks reused by the adaptive
decision engine.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config

__all__ = [
    "apply_median_filter",
    "apply_clahe",
    "apply_sharpening",
    "apply_deskew",
    "apply_brightness_enhancement",
]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_median_filter(
    image: np.ndarray, ksize: int = config.MEDIAN_FILTER_KSIZE
) -> np.ndarray:
    """Median filter: removes salt-and-pepper / impulse noise."""
    return cv2.medianBlur(image, ksize)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = config.CLAHE_CLIP_LIMIT,
    tile_grid: tuple = config.CLAHE_GRID_SIZE,
) -> np.ndarray:
    """CLAHE: enhances local contrast.

    For color images the contrast is enhanced on the lightness channel of
    the LAB color space and the image is reassembled.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    if image.ndim == 2:
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def apply_sharpening(
    image: np.ndarray,
    strength: float = config.SHARPEN_STRENGTH,
    sigma: float = config.SHARPEN_SIGMA,
) -> np.ndarray:
    """Sharpening via unsharp masking (original + weighted high-pass)."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_deskew(
    image: np.ndarray,
    angle: float,
    border_value: int = config.DESKEW_BORDER_VALUE,
) -> np.ndarray:
    """Deskew: rotate the image by ``angle`` degrees around its center.

    The detected skew angle is used directly: a positive detected angle
    (measured by the Hough-based analyzer) is cancelled by the same-signed
    rotation. Missing corner pixels are filled with white.
    """
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def apply_brightness_enhancement(
    image: np.ndarray, gamma: float = config.BRIGHTNESS_GAMMA
) -> np.ndarray:
    """Brightness enhancement via gamma correction (gamma < 1 brightens).

    ``gamma`` is applied to the [0, 1] normalized intensity. For color images
    the same mapping is applied per channel, which brightens dark pages
    without shifting hue.
    """
    look_up = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, look_up)
