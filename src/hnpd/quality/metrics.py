"""Image quality metric computations.

Each function takes a grayscale image (``numpy.ndarray`` of ``uint8``) and
returns a single scalar metric. No image is modified or saved here.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

__all__ = [
    "variance_of_laplacian",
    "estimate_noise",
    "contrast",
    "brightness",
    "skew_angle",
]


def variance_of_laplacian(gray: np.ndarray) -> float:
    """Blur score: variance of the Laplacian.

    Higher values indicate more high-frequency content (sharper image),
    lower values indicate a blurrier image.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def estimate_noise(gray: np.ndarray) -> float:
    """Noise level: estimated Gaussian noise standard deviation.

    Implements J. Immerkær, "Fast Noise Variance Estimation",
    Computer Vision and Image Understanding, 64(2), pp. 300-302, 1996.

    sigma = sqrt(pi/2) / (6*(W-2)*(H-2)) * sum(|I * F|)

    where F is a difference-of-Laplacians high-pass mask.
    """
    height, width = gray.shape
    kernel = np.array(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]]
    )
    convolved = cv2.filter2D(gray, cv2.CV_64F, kernel)
    scale = math.sqrt(math.pi / 2.0) / (6.0 * (width - 2) * (height - 2))
    return float(scale * np.sum(np.abs(convolved)))


def contrast(gray: np.ndarray) -> float:
    """Contrast: standard deviation of grayscale intensity (0-255 scale)."""
    return float(np.std(gray.astype(np.float64)))


def brightness(gray: np.ndarray) -> float:
    """Brightness: mean grayscale intensity (0-255 scale)."""
    return float(np.mean(gray.astype(np.float64)))


def skew_angle(gray: np.ndarray) -> float:
    """Skew angle in degrees.

    Edge detection is followed by a Hough line transform; the median of the
    detected line angles (normalised into the range [-45, 45] degrees) is
    returned. Returns 0.0 when no line can be reliably estimated.
    """
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_line_length = max(30, int(gray.shape[1] * 0.05))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=math.pi / 180.0,
        threshold=100,
        minLineLength=min_line_length,
        maxLineGap=20,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    # Normalize to (N, 4): OpenCV 4.x -> (N, 1, 4), OpenCV 5.x -> (N, 4).
    line_coords = np.asarray(lines, dtype=np.float64).reshape(-1, 4).tolist()

    angles: list[float] = []
    for x1, y1, x2, y2 in line_coords:
        if x2 == x1:
            continue
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        # Normalise any line direction into the near-horizontal range.
        while angle > 45.0:
            angle -= 90.0
        while angle < -45.0:
            angle += 90.0
        angles.append(angle)

    if not angles:
        return 0.0
    return float(np.median(angles))
