"""Iteration 17: contrast/resolution-calibrated sharpness, blur-aware ranking,
dark-photo Studio edits, and the generated restaurant demo session."""
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import data

from photo_quality.core import (
    ANALYSIS_MAX_SIDE, DETAIL_RISK_SHARPNESS, analyze_image, enhance_image,
    enhance_studio, estimate_noise_sigma, rank_images,
)

DEMO = Path(__file__).resolve().parents[1] / "demo_photos" / "restaurant"


def astronaut(size=320):
    return cv2.cvtColor(cv2.resize(data.astronaut(), (size, size), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2BGR)


def darken(image, factor):
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def test_dark_sharp_photo_is_not_called_blurry():
    dark = darken(astronaut(), 0.3)
    result = analyze_image(dark)
    assert 'underexposed' in result['issues']
    assert 'possibly_blurry' not in result['issues']
    assert result['sharpness'] >= DETAIL_RISK_SHARPNESS
    assert result['raw_sharpness'] < result['sharpness']


def test_contrast_compensation_never_lowers_sharpness():
    result = analyze_image(astronaut())
    assert result['contrast'] > 50
    assert result['sharpness'] == result['raw_sharpness']


def test_studio_and_auto_brighten_dark_sharp_photo():
    dark = darken(astronaut(), 0.3)
    studio, meta = enhance_studio(dark, intensity=.8, style='Balanced')
    assert not meta.get('severe_blur_safeguard', False)
    assert meta['after']['brightness'] > meta['before']['brightness'] + 30
    auto, auto_meta = enhance_image(dark, 'auto')
    assert not auto_meta.get('detail_safeguard', False)
    assert auto_meta['after']['brightness'] > auto_meta['before']['brightness']


def test_strong_lift_restores_colour_and_skips_sharpening():
    original = astronaut()
    dark = darken(original, 0.25)
    out, meta = enhance_studio(dark, intensity=.8, style='Balanced')
    assert 'selective sharpening' not in meta['applied']
    assert any(step.startswith('colour restored') for step in meta['applied'])
    assert 'shadow noise reduction' in meta['applied']
    sat = lambda im: float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    # Brightening alone desaturates in LAB; compensation keeps colour near the original.
    assert sat(out) > 0.8 * sat(original)


def test_well_exposed_photo_still_sharpened():
    _, meta = enhance_studio(astronaut(), intensity=.8, style='Balanced')
    assert 'selective sharpening' in meta['applied']


def test_sharpness_is_measured_at_standard_size():
    rng = np.random.default_rng(17)
    small = np.uint8(rng.integers(0, 2, (90, 120)) * 170 + 40)
    small = cv2.resize(small, (ANALYSIS_MAX_SIDE, ANALYSIS_MAX_SIDE * 3 // 4), interpolation=cv2.INTER_NEAREST)
    small = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), (0, 0), 1.0)
    big = cv2.resize(small, (small.shape[1] * 3, small.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
    a, b = analyze_image(small), analyze_image(big)
    assert b['width'] == big.shape[1] and b['height'] == big.shape[0]
    # Without the standard size the 3x upscale scores ~50x lower and is "blurry".
    assert abs(a['sharpness'] - b['sharpness']) < 0.25 * a['sharpness']
    assert 'possibly_blurry' not in b['issues']


def test_blurred_shot_ranks_below_sharp_shot_of_same_scene():
    for name in ('astronaut', 'coffee', 'chelsea'):
        sharp = cv2.cvtColor(getattr(data, name)(), cv2.COLOR_RGB2BGR)
        soft = cv2.GaussianBlur(sharp, (0, 0), 2.0)
        ranked = rank_images({'soft': soft, 'sharp': sharp})
        assert ranked[0]['filename'] == 'sharp', name


def test_noise_estimate_tracks_added_noise():
    flat = np.full((200, 200), 120, np.uint8)
    rng = np.random.default_rng(3)
    noisy = np.clip(flat + rng.normal(0, 8, flat.shape), 0, 255).astype(np.uint8)
    assert estimate_noise_sigma(flat) < 0.5
    assert 6 < estimate_noise_sigma(noisy) < 10


def _demo_session():
    if not (DEMO / "ground_truth.csv").exists():
        pytest.skip("demo photos not generated")
    from photo_quality.ingest import decode_upload
    rows = list(csv.DictReader((DEMO / "ground_truth.csv").open()))
    return rows, {r['file']: decode_upload((DEMO / r['file']).read_bytes()) for r in rows}


def test_demo_session_blur_detection_and_guard():
    rows, images = _demo_session()
    for row in rows:
        blurry = row['condition'].startswith('blurry')
        # Shallow depth of field has little fine detail overall, so a sharp shot
        # can land in the cautious 75-150 band: not flagged, but not auto-edited.
        borderline = row['condition'].startswith('borderline')
        analysis = analyze_image(images[row['file']])
        _, meta = enhance_studio(images[row['file']], intensity=.8, style='Balanced')
        assert ('possibly_blurry' in analysis['issues']) == blurry, row
        assert bool(meta.get('severe_blur_safeguard')) == (blurry or borderline), row


def test_demo_session_dark_photos_are_brightened():
    rows, images = _demo_session()
    for row in rows:
        if row['condition'].startswith('too dark'):
            _, meta = enhance_studio(images[row['file']], intensity=.8, style='Balanced')
            assert 'underexposed' in meta['before']['issues'], row
            assert meta['after']['brightness'] > meta['before']['brightness'] + 25, row


def test_demo_session_ranking_puts_good_shots_first():
    rows, images = _demo_session()
    condition = {r['file']: r['condition'] for r in rows}
    ranked = [r['filename'] for r in rank_images(images)]
    assert condition[ranked[0]].startswith('good')
    good = [i for i, f in enumerate(ranked) if condition[f].startswith('good')]
    bad = [i for i, f in enumerate(ranked) if condition[f].startswith(('blurry', 'too dark'))]
    assert max(good) < min(bad)


def test_cli_reads_heic_and_skips_bad_files(tmp_path):
    import subprocess
    import sys
    from PIL import Image
    from pillow_heif import register_heif_opener
    register_heif_opener()
    src = tmp_path / "in"
    src.mkdir()
    Image.fromarray(data.astronaut()).save(src / "phone.heic")
    (src / "broken.jpg").write_bytes(b"not an image")
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, str(root / "cli.py"), str(src), str(tmp_path / "out")],
                         capture_output=True, text=True, cwd=root)
    assert run.returncode == 0, run.stderr
    assert "Skipping broken.jpg" in run.stdout and "Processed 1 images" in run.stdout
    assert (tmp_path / "out" / "phone_enhanced.jpg").exists()
    missing = subprocess.run([sys.executable, str(root / "cli.py"), str(tmp_path / "nope"), str(tmp_path / "o")],
                             capture_output=True, text=True, cwd=root)
    assert missing.returncode != 0 and "input folder not found" in missing.stderr


def test_low_key_night_scene_is_not_flattened():
    from photo_quality.core import LOW_KEY_MIN_GAMMA, is_low_key
    rocket = cv2.cvtColor(data.rocket(), cv2.COLOR_RGB2BGR)
    assert is_low_key(rocket)
    assert not is_low_key(darken(astronaut(), 0.45))  # underexposed: highlights dim too
    auto, meta = enhance_image(rocket, 'auto')
    assert np.array_equal(auto, rocket)
    assert any('low-key' in step for step in meta['applied'])
    _, studio = enhance_studio(rocket, intensity=1.0, style='Balanced')
    assert any('low-key' in step for step in studio['applied'])
    gamma = float(studio['applied'][0].split('gamma ')[1].rstrip(')'))
    assert gamma >= LOW_KEY_MIN_GAMMA
