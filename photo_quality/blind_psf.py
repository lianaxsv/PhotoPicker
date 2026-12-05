"""Experimental blind motion-kernel estimation using spectral notches.

This is research code, NOT enabled by default in PhotoPick's user interface.
It estimates a single spatially uniform linear-motion point-spread function
from 192x192 image patches. The confidence score is a heuristic normalized
spectral correlation, NOT a calibrated probability of success. A low score
returns an unchanged copy. Real-world spatially varying blur, subject motion,
camera rotation and saturated content may defeat these assumptions.
"""
from __future__ import annotations

from functools import lru_cache
import cv2
import numpy as np

from photo_quality.deblur import motion_psf, richardson_lucy_luma

_PATCH=192
_LENGTHS=tuple(range(7,24,2))
_ANGLES=tuple(range(-90,91,15))
_DEFAULT_GATE=0.5


def _radial_features(frequency_magnitude: np.ndarray,
                     rings: np.ndarray, mask: np.ndarray) -> np.ndarray:
    log_power=np.log(np.maximum(frequency_magnitude,1.e-4))
    summation=np.bincount(rings.ravel(),weights=log_power.ravel(),minlength=_PATCH+1)
    counts=np.bincount(rings.ravel(),minlength=_PATCH+1)
    mean_ring=summation/np.maximum(counts,1)
    residual=log_power-mean_ring[rings]
    return residual[mask]


@lru_cache(maxsize=1)
def _templates():
    yy,xx=np.indices((_PATCH,_PATCH),dtype=np.float64)
    radius=np.hypot(xx-_PATCH//2,yy-_PATCH//2)
    rings=np.minimum(radius.astype(int),_PATCH)
    mask=(radius>16)&(radius<76)
    keys=[]
    templates=[]
    for length in _LENGTHS:
        for angle in _ANGLES:
            kernel=motion_psf(length,angle)
            h,w=kernel.shape
            canvas=np.zeros((_PATCH,_PATCH),dtype=np.float32)
            canvas[_PATCH//2-h//2:_PATCH//2-h//2+h,
                   _PATCH//2-w//2:_PATCH//2-w//2+w]=kernel
            spectrum=np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(canvas))))
            feature=_radial_features(spectrum,rings,mask)
            feature=(feature-feature.mean())/(feature.std()+1.e-6)
            keys.append((length,angle))
            templates.append(feature.astype(np.float32))
    return keys,np.stack(templates,axis=0),rings,mask


def _candidate_patches(image: np.ndarray, maximum: int = 4):
    height,width=image.shape[:2]
    if min(height,width)<_PATCH:
        return []
    xs=np.linspace(0,width-_PATCH,min(6,max(2,width//_PATCH+2)),dtype=int)
    ys=np.linspace(0,height-_PATCH,min(6,max(2,height//_PATCH+2)),dtype=int)
    candidate=[]
    for y in ys:
        for x in xs:
            patch=image[y:y+_PATCH,x:x+_PATCH]
            gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
            detail=float(cv2.Laplacian(gray,cv2.CV_64F).var())
            candidate.append((detail,patch))
    candidate.sort(key=lambda p:-p[0])
    return [patch for _,patch in candidate[:maximum]]


def estimate_motion_psf(image: np.ndarray, gate: float = _DEFAULT_GATE) -> dict:
    """Estimate motion PSF candidate from the source's native pixel scale.

    Returns an abstention if the source lacks sufficient texture, is too
    small, or does not match the precomputed spectral templates. The PSF
    angle is ambiguous modulo 180 degrees.
    """
    if (image is None or not isinstance(image,np.ndarray) or image.ndim!=3
            or image.shape[2]!=3 or image.dtype!=np.uint8 or image.size==0):
        raise ValueError('Expected nonempty BGR uint8 image')
    if not np.isfinite(gate) or not -1<=gate<=1:
        raise ValueError('gate must be a finite score in [-1,1]')
    default={'length':None,'angle':None,'confidence_score':0.0,
             'accepted':False,'reason':'insufficient spectral evidence'}
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if min(gray.shape)<_PATCH or gray.std()<3.0:
        return default
    patches=_candidate_patches(image)
    if not patches:
        return default
    keys,template,rings,mask=_templates()
    hann=cv2.createHanningWindow((_PATCH,_PATCH),cv2.CV_32F)
    summed=np.zeros(len(keys),dtype=np.float64)
    for patch in patches:
        lum=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.float32)
        spectrum=np.abs(np.fft.fftshift(np.fft.fft2(lum*hann)))
        feature=_radial_features(spectrum,rings,mask)
        feature=(feature-feature.mean())/(feature.std()+1.e-6)
        summed+=(template @ feature.astype(np.float32))/feature.size
    scores=summed/len(patches)
    best=int(np.argmax(scores))
    length,angle=keys[best]
    confidence=float(scores[best])
    return {'length':int(length),'angle':int(angle),
            'confidence_score':round(confidence,4),
            'accepted':bool(confidence>=gate),
            'reason':'experimental spectral match' if confidence>=gate
                     else 'spectral confidence below safety gate'}


def try_blind_motion_deblur(image: np.ndarray, gate: float = _DEFAULT_GATE,
                           iterations: int = 8, blend: float = 0.8) -> tuple[np.ndarray,dict]:
    """Experimental opt-in attempt. Returns original unchanged when uncertain."""
    metadata=estimate_motion_psf(image,gate=gate)
    if not metadata['accepted']:
        return image.copy(),metadata
    result=richardson_lucy_luma(image,metadata['length'],metadata['angle'],
                               iterations=iterations,blend=blend)
    return result,metadata
