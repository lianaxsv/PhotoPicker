"""Regression tests for conservative blur handling and experimental deconvolution."""
import cv2
import numpy as np
import pytest
from photo_quality.core import analyze_image, enhance_studio
from photo_quality.deblur import motion_psf, richardson_lucy_luma

def photo_pattern():
    y, x = np.mgrid[:192, :192]
    a = np.uint8(((x//12 + y//12) % 2)*165 + 42)
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)

def test_psf_is_normalized():
    for angle in (-90,-30,0,45,90):
        psf=motion_psf(13,angle)
        assert psf.shape==(13,13) and np.isfinite(psf).all()
        assert abs(float(psf.sum())-1)<1e-5

def test_deblur_reconstructs_known_motion():
    ref=photo_pattern()
    blurred=cv2.filter2D(ref,-1,motion_psf(11,0),borderType=cv2.BORDER_REFLECT_101)
    restored=richardson_lucy_luma(blurred,11,0,iterations=10,blend=.85)
    mae=lambda x:float(np.mean(np.abs(x.astype(float)-ref.astype(float))))
    assert mae(restored)<mae(blurred)

def test_zero_blend_is_identical():
    src=photo_pattern()
    assert np.array_equal(src,richardson_lucy_luma(src,11,blend=0))

def test_deblur_preserves_size_type():
    src=photo_pattern()
    result=richardson_lucy_luma(src,9,15,5,.5)
    assert result.shape==src.shape and result.dtype==src.dtype

@pytest.mark.parametrize("kwargs",[
    {"length":2},{"length":48},{"iterations":0},{"iterations":30},
    {"blend":-0.1},{"blend":1.2}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        richardson_lucy_luma(photo_pattern(),**kwargs)

def test_blurred_presets_default_to_unchanged():
    src=np.full((128,128,3),85,np.uint8)
    cv2.circle(src,(64,64),40,(105,105,105),-1)
    blurry=cv2.GaussianBlur(src,(0,0),6)
    assert "possibly_blurry" in analyze_image(blurry)["issues"]
    for mode in ("Balanced","Vivid","Natural"):
        edited,meta=enhance_studio(blurry,style=mode,intensity=.8)
        assert np.array_equal(edited,blurry)
        assert meta.get("severe_blur_safeguard") is True
    edited,_=enhance_studio(blurry,style="Vivid",intensity=.8,allow_severe_blur_edit=True)
    assert not np.array_equal(edited,blurry)

def test_clearer_photo_not_blocked():
    src=photo_pattern()
    assert "possibly_blurry" not in analyze_image(src)["issues"]
    edited,meta=enhance_studio(src,style="Balanced",intensity=.8)
    assert not meta.get("severe_blur_safeguard",False)
    assert edited.shape==src.shape
