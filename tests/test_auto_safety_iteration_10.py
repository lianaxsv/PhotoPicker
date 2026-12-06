"""Iteration 10 regression: Auto must not use tone/contrast as fake blur repair."""
import cv2
import numpy as np
from photo_quality.core import analyze_image, enhance_image, enhance_studio
from photo_quality.deblur import motion_psf


def _blurred_dark_scene():
    image=np.full((160,160,3),20,dtype=np.uint8)
    cv2.rectangle(image,(28,25),(135,130),(95,110,125),-1)
    cv2.circle(image,(80,75),22,(160,140,100),-1)
    return cv2.filter2D(image,-1,motion_psf(19,25),borderType=cv2.BORDER_REFLECT_101)


def test_auto_preserves_blur_with_multiple_defects():
    image=_blurred_dark_scene()
    issues=analyze_image(image)['issues']
    assert 'possibly_blurry' in issues
    assert 'underexposed' in issues
    output,meta=enhance_image(image,mode='auto')
    assert np.array_equal(output,image)
    assert meta['after']==meta['before']
    assert meta.get('detail_safeguard') is True


def _flat_scene(blur_sigma=0.0):
    image=np.full((160,160,3),120,dtype=np.uint8)
    cv2.rectangle(image,(25,25),(130,130),(145,145,145),-1)
    return cv2.GaussianBlur(image,(0,0),blur_sigma) if blur_sigma else image


def test_auto_preserves_blurred_low_contrast_photo():
    image=_flat_scene(blur_sigma=6)
    issues=analyze_image(image)['issues']
    assert 'low_contrast' in issues and 'possibly_blurry' in issues
    output,meta=enhance_image(image,'auto')
    assert np.array_equal(output,image)
    assert meta.get('detail_safeguard') is True


def test_auto_edits_sharp_low_contrast_photo():
    # Low contrast alone is the defect CLAHE exists to fix, not a sign of lost
    # detail. (Iteration 10 preserved these; see docs/iterations/iteration_17.)
    image=_flat_scene()
    analysis=analyze_image(image)
    assert 'low_contrast' in analysis['issues']
    assert 'possibly_blurry' not in analysis['issues']
    output,meta=enhance_image(image,'auto')
    assert not meta.get('detail_safeguard',False)
    assert 'CLAHE' in meta['applied']
    assert not np.array_equal(output,image)


def test_manual_gamma_remains_opt_in():
    image=_blurred_dark_scene()
    output,meta=enhance_image(image,mode='gamma')
    assert not np.array_equal(output,image)
    assert any('gamma' in a for a in meta['applied'])


def test_studio_preserves_blurred_low_contrast_but_edits_sharp_one():
    blurred=_flat_scene(blur_sigma=6)
    result,meta=enhance_studio(blurred,intensity=.8,style='Balanced')
    assert np.array_equal(result,blurred)
    assert meta.get('severe_blur_safeguard') is True
    explicit,_=enhance_studio(blurred,intensity=.8,style='Balanced',allow_severe_blur_edit=True)
    assert not np.array_equal(explicit,blurred)
    sharp=_flat_scene()
    edited,meta=enhance_studio(sharp,intensity=.8,style='Balanced')
    assert not meta.get('severe_blur_safeguard',False)
    assert not np.array_equal(edited,sharp)


def test_auto_can_still_correct_clear_underexposure():
    rng=np.random.default_rng(101)
    image=np.uint8(((np.indices((160,160)).sum(axis=0)%2)*140))
    image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    analysis=analyze_image(image)
    assert 'underexposed' in analysis['issues']
    assert 'possibly_blurry' not in analysis['issues']
    assert 'low_contrast' not in analysis['issues']
    output,meta=enhance_image(image,mode='auto')
    assert output.shape==image.shape
    assert meta['after']['brightness']>analysis['brightness']


def test_motion_blur_below_edit_risk_but_above_detection_cutoff():
    # Deliberately show different intents: 'blur classification' remains 75;
    # 'should we risk enhancement?' is conservatively protected below 150.
    from skimage import data
    from photo_quality.core import DEFAULT_THRESHOLDS, DETAIL_RISK_SHARPNESS
    photo=cv2.cvtColor(cv2.resize(data.astronaut(),(320,320)),cv2.COLOR_RGB2BGR)
    motion=cv2.filter2D(photo,-1,motion_psf(9,0),borderType=cv2.BORDER_REFLECT_101)
    metrics=analyze_image(motion)
    assert DEFAULT_THRESHOLDS['blur']==75.0
    assert DEFAULT_THRESHOLDS['blur'] < metrics['sharpness'] < DETAIL_RISK_SHARPNESS
    assert 'possibly_blurry' not in metrics['issues']
    preview,meta=enhance_studio(motion,intensity=.8,style='Balanced')
    assert np.array_equal(preview,motion)
    assert meta['severe_blur_safeguard']


def test_clean_high_detail_photo_can_still_use_balanced_preset():
    from skimage import data
    image=cv2.cvtColor(cv2.resize(data.astronaut(),(320,320)),cv2.COLOR_RGB2BGR)
    original=analyze_image(image)
    assert original['sharpness']>=150
    assert 'low_contrast' not in original['issues']
    edited,meta=enhance_studio(image,intensity=.8,style='Balanced')
    assert not meta.get('severe_blur_safeguard',False)
    assert not np.array_equal(image,edited)
