"""Experimental motion deblurring; user-estimated point-spread function (PSF).

An inaccurate PSF may produce ringing or amplify noise. This is NOT an
automatic or guaranteed restoration algorithm.
"""
from __future__ import annotations

import cv2
import numpy as np


def motion_psf(length: int = 11, angle: float = 0.0) -> np.ndarray:
    """A centered, normalized line-segment PSF."""
    if not isinstance(length, (int, np.integer)) or not 3 <= length <= 45:
        raise ValueError("length must be an integer between 3 and 45")
    if not np.isfinite(angle):
        raise ValueError("angle must be finite")
    n = int(length) if int(length) % 2 else int(length)+1
    kernel = np.zeros((n, n), dtype=np.float32)
    kernel[n//2, :] = 1.0
    matrix = cv2.getRotationMatrix2D((n//2,n//2), float(angle), 1.0)
    kernel = cv2.warpAffine(kernel, matrix, (n,n), flags=cv2.INTER_LINEAR)
    kernel = np.maximum(kernel, 0)
    kernel /= np.sum(kernel)
    return kernel


def richardson_lucy_luma(image: np.ndarray, length: int = 11,
                         angle: float = 0.0, iterations: int = 8,
                         blend: float = 0.8) -> np.ndarray:
    """Known/user-estimated PSF Richardson-Lucy on LAB luminance.

    The image is BGR uint8. This does not infer blur direction or restore
    information that has been fully lost.
    """
    if (image is None or not isinstance(image, np.ndarray) or
            image.dtype != np.uint8 or image.ndim != 3 or
            image.shape[2] != 3 or image.size == 0):
        raise ValueError("Expected nonempty BGR uint8 image")
    if not isinstance(iterations, (int, np.integer)) or not 1 <= iterations <= 25:
        raise ValueError("iterations must be in [1,25]")
    if not np.isfinite(blend) or not 0 <= blend <= 1:
        raise ValueError("blend must be in [0,1]")
    if blend == 0:
        return image.copy()
    psf = motion_psf(length, angle)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lum = lab[:,:,0].astype(np.float32)/255.0
    pad = max(psf.shape)//2 + 4
    observation = cv2.copyMakeBorder(lum,pad,pad,pad,pad,cv2.BORDER_REFLECT_101)
    estimate = np.clip(observation.copy(),0.001,1)
    flipped = cv2.flip(psf,-1)
    for _ in range(int(iterations)):
        prediction = cv2.filter2D(estimate,-1,psf,borderType=cv2.BORDER_REFLECT_101)
        ratio = observation/np.maximum(prediction,1e-3)
        correction = cv2.filter2D(ratio,-1,flipped,borderType=cv2.BORDER_REFLECT_101)
        estimate = np.clip(estimate*correction,0,1)
    restored = estimate[pad:-pad,pad:-pad]
    mixed = (1-blend)*lum + blend*restored
    lab[:,:,0] = np.uint8(np.rint(np.clip(mixed,0,1)*255))
    return cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
