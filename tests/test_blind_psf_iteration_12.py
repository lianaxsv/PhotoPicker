"""Iteration 12: experimental blind PSF confidence-gating tests.

No production Streamlit path uses this method by default.
"""
import cv2
import numpy as np
import pytest
from skimage import data

from photo_quality.blind_psf import estimate_motion_psf, try_blind_motion_deblur
from photo_quality.deblur import motion_psf


def _reference():
    return cv2.cvtColor(cv2.resize(data.astronaut(),(320,320)),cv2.COLOR_RGB2BGR)


def test_flat_image_is_not_deblurred():
    image=np.full((320,320,3),100,dtype=np.uint8)
    result,meta=try_blind_motion_deblur(image)
    assert not meta['accepted']
    assert np.array_equal(result,image)


def test_known_horizontal_blur_can_be_estimated():
    img=_reference()
    blurry=cv2.filter2D(img,-1,motion_psf(9,0),borderType=cv2.BORDER_REFLECT_101)
    result=estimate_motion_psf(blurry)
    assert result['length'] in range(7,24,2)
    assert result['angle'] in range(-90,91,15)
    assert -1 <= result['confidence_score'] <= 1
    assert result['accepted'] is True
    assert result['angle']==0


def test_accepted_deblur_is_image_shaped_and_separate_from_input():
    img=_reference()
    blurry=cv2.filter2D(img,-1,motion_psf(9,0),borderType=cv2.BORDER_REFLECT_101)
    edited,meta=try_blind_motion_deblur(blurry)
    assert edited.shape==blurry.shape and edited.dtype==np.uint8
    assert meta['accepted']
    assert not np.array_equal(edited,blurry)


def test_invalid_image_is_rejected():
    with pytest.raises(ValueError):
        estimate_motion_psf(None)
    with pytest.raises(ValueError):
        estimate_motion_psf(np.zeros((80,80,3),dtype=np.float32))


def test_unblurred_reference_is_rejected_by_gate():
    img=_reference()
    meta=estimate_motion_psf(img)
    assert meta['accepted'] is False
    result,meta=try_blind_motion_deblur(img)
    assert np.array_equal(result,img)
