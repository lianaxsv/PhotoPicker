"""OpenCV photo-quality metrics and conservative automatic corrections."""
from __future__ import annotations
import cv2
import numpy as np

DETAIL_RISK_SHARPNESS = 150.0  # Edit safety only, not blur classification

DEFAULT_THRESHOLDS = {
    'blur': 75.0,
    'dark': 75.0,
    'bright': 205.0,
    'low_contrast': 38.0,
    'clipping_fraction': 0.18,
}

# Blown highlights (grey >= 243). Well-exposed photos measured <= 2% unless the
# scene is dark with lamps in frame (up to 5%); a phone photo 1.5 stops over
# measured 7.8% at mean brightness 135.
BLOWN_HIGHLIGHT_FRACTION = 0.05
BLOWN_MIN_BRIGHTNESS = 110.0
BLOWN_PENALTY_WEIGHT = 3.0
BLOWN_ALLOWANCE = 0.01  # specular highlights and small lamps are normal
OVEREXPOSED_TARGET = 118  # Studio target LAB lightness for overexposed photos

# Exposure gets full credit across normal scene brightness (mean grey 80-170):
# a correctly exposed night shot (~88) should not lose to a washed-out copy.
EXPOSURE_FULL = (80.0, 170.0)
EXPOSURE_ZERO = (20.0, 240.0)
# Haze: flagged above 2% veil when contrast is not high; penalised above 1%.
HAZE_FLAG_VEIL = 0.02
HAZE_FLAG_MAX_CONTRAST = 60.0
HAZE_PENALTY_WEIGHT = 2.5
HAZE_PENALTY_MAX = 0.12
# Noise: penalty per unit of pixel-noise sigma (measured at DETAIL_SIDE) above 1.
NOISE_SIGMA_WEIGHT = 0.03
NOISE_SIGMA_MAX_PENALTY = 0.15
# Session comparison. Fine detail is measured at this size, where a 4-8 px
# phone blur is still visible (at 800 px it shrinks to ~2 px).
DETAIL_SIDE = 1200
DETAIL_NOISE_WEIGHT = 20.0  # Laplacian of white noise has variance 20 sigma^2
SIMILAR_SHOT_CORRELATION = 0.85
# Detail is normalised by contrast, which over-corrects dark or flat frames, so a
# reference must be about as contrasty as the group's best.
REFERENCE_MIN_CONTRAST_SHARE = 0.8
# A photo whose detail is below this share of the sharpest well-exposed similar
# shot is flagged. Phone test set: blurry copies <= 0.35, sharp ones >= 0.50.
RELATIVE_BLUR_FLAG = 0.42
RELATIVE_SHARPNESS_FULL = 0.75  # full sharpness credit at or above this share
RELATIVE_SHARPNESS_ZERO = 0.1

# Haze / veiling glare adds grey light, lifting the black level and washing out
# colour. Clean photos and night shots have true blacks (darkest 0.5% of the
# min-RGB channel ~0 in linear light); a tester's hazy photo measured 0.047.
VEIL_MIN = 0.01
VEIL_REMOVAL = 0.95

# Metrics are measured at a standard working size. Laplacian variance is a
# per-pixel measure, so the same scene scores far lower as a 12 MP phone photo
# than as a 1000 px image; images at or below this size are measured as-is.
ANALYSIS_MAX_SIDE = 800
# Laplacian variance grows with the square of image contrast, so a sharp but
# dark or flat photo would otherwise look "blurry". Low-contrast images are
# scaled up to this reference standard deviation before measuring sharpness
# (never scaled down, and by at most MAX_CONTRAST_GAIN to limit noise boost).
CONTRAST_REFERENCE = 50.0
MAX_CONTRAST_GAIN = 16.0
# Studio: a luminance gamma below this counts as a strong lift of a dark photo,
# which gets noise reduction and saturation compensation instead of sharpening.
STRONG_LIFT_GAMMA = 0.8
MAX_CHROMA_GAIN = 2.5
# Grain level (on the brightened luminance) above which a strong lift gets
# non-local-means denoising. Clean dark photos measure <= 3.3, dark phone shots
# with sensor noise 5.8-14.
GRAIN_DENOISE_FLOOR = 1.5
GRAIN_DENOISE_GAIN = 1.6
GRAIN_DENOISE_MIN_H = 3.0
GRAIN_DENOISE_MAX_H = 14.0
# Share of fine detail added back after denoising so faces and fabric look like
# fine film grain rather than plastic.
GRAIN_KEEP = 0.3
# Low-key scenes (night sky, candle-lit table, a launch at night) are dark on
# purpose: the exposure was set for their bright parts, so their highlights
# are already near full scale. Genuinely underexposed photos have dim
# highlights too. Low-key photos only get a gentle lift.
LOW_KEY_HIGHLIGHT = 200      # 99.5th percentile of LAB lightness (0-255)
LOW_KEY_MAX_MEAN = 100       # mean LAB lightness: dark overall
LOW_KEY_MIN_GAMMA = 0.85

def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError('Image must be a nonempty NumPy array')
    if image.dtype != np.uint8:
        raise ValueError('Expected an 8-bit image (uint8)')
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError('Expected grayscale, BGR, or BGRA image')

def _analysis_gray(bgr: np.ndarray, max_side: int = ANALYSIS_MAX_SIDE) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = max_side / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))),
                          interpolation=cv2.INTER_AREA)
    return gray


def is_low_key(image: np.ndarray) -> bool:
    """Dark overall but with near-full-scale highlights: probably dark on purpose."""
    lum = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2LAB)[:, :, 0]
    return bool(lum.mean() < LOW_KEY_MAX_MEAN and np.percentile(lum, 99.5) >= LOW_KEY_HIGHLIGHT)


def contrast_gain(contrast: float) -> float:
    """Factor that puts a low-contrast image's Laplacian variance on a common scale."""
    return float(np.clip((CONTRAST_REFERENCE / max(contrast, 1e-6)) ** 2, 1.0, MAX_CONTRAST_GAIN))


_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast estimate of additive pixel-noise standard deviation.

    Fine texture also raises this estimate, so treat it as an upper bound.
    """
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    response = cv2.filter2D(gray.astype(np.float64), -1, _IMMERKAER)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(response).sum() / (6 * (w - 2) * (h - 2)))


def estimate_grain_sigma(gray: np.ndarray) -> float:
    """Noise level that also catches coarse grain.

    JPEG compression and phone noise reduction smear sensor noise into 2-3 px
    blobs that a per-pixel estimate underrates; the same estimate on a
    half-size copy sees them.
    """
    half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return max(estimate_noise_sigma(gray), estimate_noise_sigma(half))


# Ranking sharpness is mapped to [0, 1] on a log scale between these values.
RANKING_SHARPNESS_RANGE = (10.0, 300.0)
NOISE_VARIANCE_WEIGHT = 6.0


def _detail_variance(gray: np.ndarray) -> float:
    """Variance of the Laplacian (classic blur measure) at the working size."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _ranking_sharpness(gray: np.ndarray, gain: float) -> float:
    """Ranking-only sharpness that keeps fine detail but discounts pixel noise.

    A 3x3 median keeps edges (unlike the earlier sigma=2 Gaussian, which erased
    the fine detail that separates sharp from slightly blurry shots), and the
    estimated noise variance is subtracted so grain is not rewarded as detail.
    """
    filtered = float(cv2.Laplacian(cv2.medianBlur(gray, 3), cv2.CV_64F).var())
    noise = NOISE_VARIANCE_WEIGHT * estimate_noise_sigma(gray) ** 2
    return max(filtered - noise, 0.0) * gain


def _sharpness_score(ranking_sharpness: float) -> float:
    lo, hi = RANKING_SHARPNESS_RANGE
    value = np.log(max(ranking_sharpness, 1e-6))
    return float(np.clip((value - np.log(lo)) / (np.log(hi) - np.log(lo)), 0, 1))


def analyze_image(image: np.ndarray, thresholds: dict | None = None) -> dict:
    """Return explainable quality metrics and flags. Heuristic score is not a universal aesthetic judgment.

    'sharpness' is the variance of the Laplacian measured at the standard working
    size and compensated for low contrast; 'raw_sharpness' is the uncompensated
    variance at the same size.
    """
    p = DEFAULT_THRESHOLDS | (thresholds or {})
    bgr = _as_bgr(image)
    gray = _analysis_gray(bgr)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    gain = contrast_gain(contrast)
    raw_sharpness = _detail_variance(gray)
    sharpness = raw_sharpness * gain
    dark_fraction = float(np.mean(gray <= 12))
    bright_fraction = float(np.mean(gray >= 243))
    flags = []
    if sharpness < p['blur']:
        flags.append('possibly_blurry')
    if brightness < p['dark']:
        flags.append('underexposed')
    # Two-tone images may contain intentional white regions, not exposure errors.
    midtone_fraction = float(np.mean((gray > 25) & (gray < 230)))
    two_tone_scene = (dark_fraction > 0.18 and bright_fraction > p['clipping_fraction']
                      and midtone_fraction < 0.08)
    # A mid-bright photo can still be overexposed: phones meter to mid-grey, so
    # blown highlights are the clearer sign.
    blown = bright_fraction > BLOWN_HIGHLIGHT_FRACTION and brightness > BLOWN_MIN_BRIGHTNESS
    if (brightness > p['bright'] or (bright_fraction > p['clipping_fraction'] and not two_tone_scene)
            or (blown and not two_tone_scene)):
        flags.append('overexposed')
    if contrast < p['low_contrast']:
        flags.append('low_contrast')
    if dark_fraction > p['clipping_fraction']:
        flags.append('shadow_clipping')
    if bright_fraction > p['clipping_fraction']:
        flags.append('highlight_clipping')
    ranking_sharpness = _ranking_sharpness(gray, gain)
    sharp_score = _sharpness_score(ranking_sharpness)
    # Proxy can also respond to real texture: treat this score as heuristic.
    median_image = cv2.medianBlur(gray, 3)
    noise_proxy = float(np.median(np.abs(gray.astype(np.float32) - median_image.astype(np.float32))))
    # Fine detail for comparing similar shots: noise-corrected Laplacian variance
    # relative to the photo's contrast, at a size where phone blur still shows.
    detail_gray = _analysis_gray(bgr, DETAIL_SIDE)
    noise_sigma = estimate_noise_sigma(detail_gray)
    detail = (max(_detail_variance(detail_gray) - DETAIL_NOISE_WEIGHT * noise_sigma ** 2, 0.0)
              / max(float(detail_gray.std()) ** 2, 1.0))
    veil = estimate_veil(bgr)
    # Overexposure also lifts the darkest pixels; that is not haze.
    if veil > HAZE_FLAG_VEIL and contrast < HAZE_FLAG_MAX_CONTRAST and 'overexposed' not in flags:
        flags.append('hazy')
    lo0, hi0 = EXPOSURE_ZERO
    lo1, hi1 = EXPOSURE_FULL
    exposure_score = float(np.clip(min((brightness - lo0) / (lo1 - lo0), (hi0 - brightness) / (hi0 - hi1)), 0, 1))
    contrast_score = float(np.clip(contrast / 65, 0, 1))
    clipping_penalty = float(np.clip((dark_fraction + bright_fraction) * 0.5, 0, 0.4))
    # Mean brightness near mid-grey earns full exposure credit even when a photo
    # is washed out with blown highlights; penalise those in brighter scenes
    # (lamps in a night shot are fine).
    clipping_penalty += float(np.clip(BLOWN_PENALTY_WEIGHT * (bright_fraction - BLOWN_ALLOWANCE), 0, 0.3)
                              * np.clip((brightness - 90) / 40, 0, 1))
    noise_penalty = noise_proxy / 255.0 + float(np.clip(NOISE_SIGMA_WEIGHT * (noise_sigma - 1.0), 0, NOISE_SIGMA_MAX_PENALTY))
    haze_penalty = float(np.clip(HAZE_PENALTY_WEIGHT * (veil - 0.01), 0, HAZE_PENALTY_MAX))
    raw_score = (0.4 * sharp_score + 0.35 * exposure_score + 0.25 * contrast_score
                 - clipping_penalty - noise_penalty - haze_penalty)
    quality_score = float(100 * np.clip(raw_score, 0, 1))
    return {
        'sharpness': round(sharpness, 3), 'raw_sharpness': round(raw_sharpness, 3),
        'brightness': round(brightness, 3),
        'contrast': round(contrast, 3), 'shadow_fraction': round(dark_fraction, 4),
        'highlight_fraction': round(bright_fraction, 4),
        'quality_score': round(quality_score, 2), 'issues': flags,
        'ranking_sharpness': round(ranking_sharpness, 3),
        'noise_proxy': round(noise_proxy, 3),
        'noise_sigma': round(noise_sigma, 3), 'veil': round(veil, 4), 'detail': round(detail, 5),
        'sharpness_component': round(0.4 * sharp_score, 5), 'raw_score': round(raw_score, 5),
        'width': int(bgr.shape[1]), 'height': int(bgr.shape[0]),
    }

def gamma_correct(image: np.ndarray, gamma: float) -> np.ndarray:
    """gamma<1 lightens; gamma>1 darkens when output=255*(input/255)^gamma."""
    if gamma <= 0:
        raise ValueError('gamma must be > 0')
    lut = np.round(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(_as_bgr(image), lut)

def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def estimate_veil(image: np.ndarray) -> float:
    """Grey light added over the whole photo (linear units), from its darkest pixels."""
    small = cv2.resize(image, None, fx=min(1.0, ANALYSIS_MAX_SIDE / max(image.shape[:2])),
                       fy=min(1.0, ANALYSIS_MAX_SIDE / max(image.shape[:2])), interpolation=cv2.INTER_AREA)
    dark = _srgb_to_linear(small.astype(np.float32) / 255.0).min(axis=2)
    return float(np.percentile(dark, 0.5))


def remove_veil(image: np.ndarray, veil: float) -> np.ndarray:
    """Invert I = J(1 - v) + v in linear light: restores contrast and colour together."""
    lin = _srgb_to_linear(image.astype(np.float32) / 255.0)
    return np.round(_linear_to_srgb((lin - veil) / (1 - veil)) * 255).astype(np.uint8)


def adaptive_gamma(image: np.ndarray, target_brightness: float = 125.0) -> tuple[np.ndarray, float]:
    """Choose bounded gamma based on mean grayscale brightness."""
    bgr = _as_bgr(image)
    mean = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
    normalized = max(mean / 255.0, 0.02)
    target = np.clip(target_brightness / 255.0, 0.05, 0.95)
    gamma = float(np.clip(np.log(target) / np.log(normalized), 0.45, 1.8))
    return gamma_correct(bgr, gamma), gamma

def clahe_luminance(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    bgr = _as_bgr(image)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((eq, a, b)), cv2.COLOR_LAB2BGR)

def unsharp_mask(image: np.ndarray, strength: float = 0.65) -> np.ndarray:
    bgr = _as_bgr(image)
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(bgr, 1 + strength, blurred, -strength, 0)

def enhance_image(image: np.ndarray, mode: str = 'auto') -> tuple[np.ndarray, dict]:
    """Conservatively improve exposure, contrast and mild softness; severe blur may be unrecoverable."""
    out = _as_bgr(image).copy()
    before = analyze_image(out)
    applied: list[str] = []
    if mode not in {'auto', 'gamma', 'clahe', 'sharpen', 'none'}:
        raise ValueError(f'Unknown enhancement mode: {mode}')
    # Contrast-compensated sharpness below the edit-risk level suggests defocus
    # or motion blur, which tone/contrast filters cannot repair and tend to make
    # more visible. Never silently run gamma/CLAHE/sharpen on such photos.
    # Low contrast alone is not a risk signal: it is what CLAHE is for.
    # Explicit modes retain opt-in behavior for users who want the filters.
    if mode == 'auto' and before['sharpness'] < DETAIL_RISK_SHARPNESS:
        return out, {'before': before, 'after': before,
                     'applied': ['Uncertain detail: original preserved; manual filters available'],
                     'detail_safeguard': True}

    low_key = mode == 'auto' and 'underexposed' in before['issues'] and is_low_key(out)
    if low_key:
        # Lifting or locally equalising a deliberately dark scene mostly turns
        # black sky into grey noise.
        applied.append('low-key scene: left as shot')
    elif mode in {'auto', 'gamma'} and (mode == 'gamma' or 'underexposed' in before['issues'] or 'overexposed' in before['issues']):
        out, gamma = adaptive_gamma(out, 110.0 if 'overexposed' in before['issues'] else 125.0)
        applied.append(f'adaptive_gamma({gamma:.2f})')
    if mode in {'auto', 'clahe'} and not low_key and (mode == 'clahe' or 'low_contrast' in analyze_image(out)['issues']):
        out = clahe_luminance(out)
        applied.append('CLAHE')
    if mode in {'auto', 'sharpen'} and (mode == 'sharpen' or (25 <= before['sharpness'] < DEFAULT_THRESHOLDS['blur'])):
        out = unsharp_mask(out)
        applied.append('unsharp_mask')
    return out, {'before': before, 'after': analyze_image(out), 'applied': applied}

def _scene_thumbnail(image: np.ndarray) -> np.ndarray:
    """Exposure- and blur-tolerant 32x32 fingerprint for finding similar shots."""
    g = cv2.resize(cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2GRAY), (32, 32),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    g -= g.mean()
    return g / (float(np.linalg.norm(g)) + 1e-6)


def group_similar_shots(images: dict[str, np.ndarray]) -> dict[str, int]:
    """Assign each photo a group id; photos of the same scene share one."""
    thumbs = {name: _scene_thumbnail(img) for name, img in images.items()}
    seeds: list[np.ndarray] = []
    groups = {}
    for name, thumb in thumbs.items():
        for gid, seed in enumerate(seeds):
            if float((thumb * seed).sum()) >= SIMILAR_SHOT_CORRELATION:
                groups[name] = gid
                break
        else:
            groups[name] = len(seeds)
            seeds.append(thumb)
    return groups


def rank_images(images: dict[str, np.ndarray]) -> list[dict]:
    """Sort labeled photos by quality_score descending.

    Sharpness is also judged against similar shots in the session: blur that
    cannot be told from a soft scene in a single photo is clear next to a
    sharper frame of the same scene.
    """
    records = [{'filename': name, **analyze_image(img)} for name, img in images.items()]
    groups = group_similar_shots(images)
    unreliable = ('overexposed', 'underexposed', 'possibly_blurry')
    for record in records:
        record['similar_group'] = groups[record['filename']]
        record['relative_sharpness'] = None
        record['sharper_similar_shot'] = None
    for gid in set(groups.values()):
        members = [r for r in records if r['similar_group'] == gid]
        # Badly exposed frames make poor references: blown highlights add hard edges.
        candidates = [r for r in members if not any(i in r['issues'] for i in unreliable)]
        if len(members) < 2 or not candidates:
            continue
        top_contrast = max(r['contrast'] for r in candidates)
        reference = max((r for r in candidates if r['contrast'] >= REFERENCE_MIN_CONTRAST_SHARE * top_contrast),
                        key=lambda r: r['detail'])
        best = reference['detail']
        if best <= 0:
            continue
        for r in members:
            relative = min(r['detail'] / best, 1.0)
            r['relative_sharpness'] = round(relative, 3)
            if relative < RELATIVE_BLUR_FLAG and 'possibly_blurry' not in r['issues']:
                r['issues'].append('blurrier_than_similar_shot')
            credit = float(np.clip((relative - RELATIVE_SHARPNESS_ZERO)
                                   / (RELATIVE_SHARPNESS_FULL - RELATIVE_SHARPNESS_ZERO), 0, 1))
            r['quality_score'] = round(float(100 * np.clip(
                r['raw_score'] - r['sharpness_component'] * (1 - credit), 0, 1)), 2)
        # Suggest the best-scoring sharp frame (not merely the one with the most
        # measured detail, which noise can inflate).
        sharp = [r for r in members if (r['relative_sharpness'] or 0) >= RELATIVE_SHARPNESS_FULL
                 and not any(i in r['issues'] for i in unreliable)] or [reference]
        suggestion = max(sharp, key=lambda r: r['quality_score'])['filename']
        for r in members:
            # Also for photos already flagged blurry on their own: point to a better frame.
            if r['relative_sharpness'] < RELATIVE_BLUR_FLAG and r['filename'] != suggestion:
                r['sharper_similar_shot'] = suggestion
    return sorted(records, key=lambda r: r['quality_score'], reverse=True)

def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Not a valid supported image')
    return img

def encode_jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    ok, encoded = cv2.imencode('.jpg', _as_bgr(image), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('Failed to encode JPEG')
    return encoded.tobytes()

def enhance_studio(image: np.ndarray, intensity: float = 0.75, style: str = 'Balanced',
                   allow_severe_blur_edit: bool = False) -> tuple[np.ndarray, dict]:
    """Strength-controlled photo enhancement using tone mapping, CLAHE and selective sharpening."""
    if not 0 <= intensity <= 1:
        raise ValueError('intensity must be in [0,1]')
    if style not in {'Natural', 'Balanced', 'Vivid'}:
        raise ValueError('Unknown style')
    source = _as_bgr(image)
    before = analyze_image(source)
    if intensity == 0:
        return source.copy(), {'before': before, 'after': before, 'applied': [], 'mean_absolute_change': 0.0}
    # Blur flags are heuristic. Default to preserving the original instead of
    # applying contrast/sharpness that can make motion blur more objectionable.
    # Sharpness is contrast-compensated, so dark or flat photos with intact
    # detail are still edited.
    if before['sharpness'] < DETAIL_RISK_SHARPNESS and not allow_severe_blur_edit:
        return source.copy(), {'before': before, 'after': before,
            'applied': ['Possible blur (lost detail): keeping original unless user overrides'],
            'mean_absolute_change': 0.0, 'severe_blur_safeguard': True}

    working = source
    haze_note = None
    if 'low_contrast' in before['issues'] or 'hazy' in before['issues']:
        veil = before['veil']
        if veil > VEIL_MIN:
            # Stretching lightness alone leaves hazy colours grey (they read as cool).
            working = remove_veil(source, veil * VEIL_REMOVAL * intensity)
            haze_note = f'haze removed (veil {veil * 100:.1f}%)'
    lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
    lum, a, b = cv2.split(lab)
    mean = float(lum.mean())
    spread = float(lum.std())
    target = 137 if style == 'Vivid' else 132 if style == 'Balanced' else 125
    overexposed = 'overexposed' in before['issues']
    if overexposed:
        # Darken midtones to bring back detail and colour; blown areas stay white.
        target = min(target, OVEREXPOSED_TARGET)
    gamma = float(np.clip(np.log(target/255) / np.log(max(mean/255, 0.015)), 0.40, 1.75))
    if 95 < mean < 165 and not overexposed:
        gamma = 1 + (gamma - 1) * 0.4
    low_key = mean < LOW_KEY_MAX_MEAN and float(np.percentile(lum, 99.5)) >= LOW_KEY_HIGHLIGHT
    if low_key:
        gamma = max(gamma, LOW_KEY_MIN_GAMMA)
    gamma = 1 + (gamma - 1) * intensity
    lut = np.clip(np.round(255 * (np.arange(256)/255.0)**gamma),0,255).astype('uint8')
    corrected = cv2.LUT(lum, lut)
    applied = [f'adaptive luminance (gamma {gamma:.2f})']
    if haze_note:
        applied.append(haze_note)
    if low_key:
        applied.append('low-key scene: gentle lift only')
    if overexposed:
        applied.append('overexposed: midtones darkened (blown highlights cannot be recovered)')
    # Strongly brightening an underexposed photo also brightens its sensor noise
    # and, in LAB, leaves colour at its old saturation so the result looks grey.
    strong_lift = gamma < STRONG_LIFT_GAMMA
    if strong_lift:
        grain = estimate_grain_sigma(corrected)
        h = float(min(GRAIN_DENOISE_GAIN * (grain - GRAIN_DENOISE_FLOOR), GRAIN_DENOISE_MAX_H))
        if h >= GRAIN_DENOISE_MIN_H:
            # Visible grain: the 3x3 median removes the near-black specks that clipped
            # shadow noise leaves (non-local means keeps unique pixels), then NLM
            # denoising with strength following the measured noise.
            despeckled = cv2.medianBlur(corrected, 3)
            denoised = cv2.fastNlMeansDenoising(despeckled, None, h=h, templateWindowSize=7, searchWindowSize=15)
            corrected = cv2.addWeighted(denoised, 1 - GRAIN_KEEP, despeckled, GRAIN_KEEP, 0)
            applied.append(f'grain reduction (strength {h:.1f})')
        else:
            sigma = 8 + 24 * (STRONG_LIFT_GAMMA - gamma)
            corrected = cv2.bilateralFilter(corrected, 5, sigma, 5)
            applied.append('shadow noise reduction')
        lift = float(corrected.mean()) / max(mean, 1.0)
        # LAB chroma must grow with lightness to keep the original saturation.
        chroma = float(np.clip(lift, 1.0, MAX_CHROMA_GAIN))
        # Colour noise shows as green/magenta blotches, so smooth chroma more when grainy.
        chroma_blur = 1.2 + min(max(grain - 2.0, 0.0) * 0.3, 1.8)
        a, b = (np.clip((cv2.GaussianBlur(ch, (0, 0), chroma_blur).astype(np.float32) - 128) * chroma + 128, 0, 255)
                .astype(np.uint8) for ch in (a, b))
        applied.append(f'colour restored (x{chroma:.2f})')
    clip = {'Natural': 1.35, 'Balanced': 2.2, 'Vivid': 3.1}[style]
    contrast = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(corrected)
    contrast_blend = intensity * (0.33 if style == 'Natural' else 0.62 if style == 'Balanced' else 0.86)
    if low_key:
        contrast_blend *= 0.5
    lum_out = cv2.addWeighted(contrast, contrast_blend, corrected, 1-contrast_blend, 0)
    if spread < 55:
        multiplier = 1 + intensity * min((55-spread)/80, 0.23)
        lum_out = np.clip((lum_out.astype('float32') - 127.5)*multiplier+127.5, 0,255).astype('uint8')
    corrected_bgr = cv2.cvtColor(cv2.merge([lum_out,a,b]), cv2.COLOR_LAB2BGR)
    if style == 'Vivid':
        hsv = cv2.cvtColor(corrected_bgr, cv2.COLOR_BGR2HSV)
        hsv[:,:,1] = np.clip(hsv[:,:,1].astype('float32')*(1+0.12*intensity),0,255).astype('uint8')
        corrected_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    applied.append('local contrast (CLAHE)')
    # Sharpening a heavily brightened photo mostly sharpens its noise.
    if before['sharpness'] >= 25 and style != 'Natural' and not strong_lift:
        sharp = unsharp_mask(corrected_bgr, strength=0.25 * intensity)
        corrected_bgr = cv2.addWeighted(sharp, 0.65, corrected_bgr, 0.35, 0)
        applied.append('selective sharpening')
    difference = float(np.mean(np.abs(corrected_bgr.astype('float32')-source.astype('float32'))))
    return corrected_bgr, {
        'before': before, 'after': analyze_image(corrected_bgr),
        'applied': applied,
        'mean_absolute_change': round(difference, 2)}
