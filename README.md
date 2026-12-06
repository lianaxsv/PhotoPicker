# PhotoPick — Bad Photo Detector + Enhancer

CIS 5810, Group 46. PhotoPick ranks image quality, identifies common defects, and applies adjustable enhancement filters.

## Features

- Three-column image gallery with selectable photos and quality scores.
- Detection for likely blur (variance of Laplacian), exposure (brightness and clipping), and contrast (standard deviation).
- Side-by-side, reveal-slider, and difference-map before/after comparisons.
- Three enhancement styles: Natural, Balanced, and Vivid, with strength control.
- Adaptive gamma correction, CLAHE on LAB luminance, and selective unsharp masking.
- **Blur safety:** if a photo looks blurry, Studio presets keep the original by default (brightening can't restore lost detail); the user can explicitly override. Dark or low-contrast photos with intact detail are edited.
- **Hazy photos:** veiling glare is detected from lifted blacks; the Studio removes the veil in linear light, restoring contrast and colour together.
- **Overexposed photos:** flagged from blown highlights even when average brightness looks normal; the Studio darkens midtones to restore colour (pure-white areas cannot be recovered).
- **Dark photos:** strong brightening adds noise reduction (stronger, grain-adaptive denoising when the brightened photo is grainy) and restores colour saturation; deliberately dark low-key scenes (night sky, candle light) only get a gentle lift.
- **Experimental motion deblur:** opt-in Richardson–Lucy with manual estimated blur length/direction, iterations, and strength. Not automatic or guaranteed recovery.
- Batch downloads and ranking CSV export.
- CLI image processing and tests.

## Run locally

Requires Python 3.11+.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The sample gallery is a **computer-generated restaurant photo session** (`demo_photos/restaurant`, 16 frames: good shots, hand-shake and missed-focus blur, too dark, too bright, hazy). The frames are rendered and passed through a simulated phone camera; they are not real photographs. `ground_truth.csv` lists what each frame is meant to show. Choose **Upload photos** to analyze your own photos.

Regenerate the session with `python scripts/generate_restaurant_demo.py` (about 40 seconds).

## Run tests

```bash
python -m pip install -r requirements-dev.txt scikit-image matplotlib
pytest -q
python scripts/evaluate_iteration_09.py results/iteration_09
```

GitHub Actions runs the Python suite, a Streamlit sample-gallery smoke test, and the controlled motion-blur benchmark on feature-branch pushes. The smoke test does not cover every mobile/browser interaction.

## Batch CLI

```bash
python cli.py path/to/photos path/to/results --mode auto
```

## Evaluation

```bash
python evaluate.py /path/to/reference.jpg /path/to/output.csv
```

The evaluation script creates controlled underexposures and compares fixed and adaptive gamma using MAE and PSNR. It is not a substitute for evaluation on a broad real-world dataset.

The quality ranking is **heuristic**, not a learned aesthetic rating: 40% noise-aware sharpness, 35% exposure (full credit across normal scene brightness), 25% contrast, less penalties for blown highlights, haze and noise. Metrics are measured at a standard size (long side at most 800 px) and sharpness is compensated for low contrast. Absolute blur thresholds depend on scene content, so the ranking also compares **similar shots in the session**: a frame with much less fine detail (measured at 1200 px) than a sharp, well-exposed frame of the same scene is flagged `blurrier_than_similar_shot` and ranked lower.

The project's original proposal includes measured gamma correction values on a controlled illustration. Later example journal results and AI-generated visual demonstrations should **not** be interpreted as measured benchmarks without reproducing the experiments. See `docs/README.md`.

## Structure

- `app.py` — Streamlit gallery and enhancement studio
- `photo_quality/core.py` — detection, ranking, filtering
- `cli.py` — batch processing
- `evaluate.py` — reproducible reference-based experiment
- `demo_photos/restaurant/` — generated sample session used by the app's sample gallery
- `scripts/generate_restaurant_demo.py` — renders that session with a simulated phone camera
- `tests/` — automated tests
- `docs/README.md` — methodological and iteration notes

## Latest development (December 5, 2026)

Michael Ren's additive blur-threshold calibration study was merged without changing the production blur cutoff. See `docs/iterations/iteration_08_blur_threshold_calibration_michael.md`.

Iteration 9 compared 24 **controlled synthetic motion-blur conditions from eight source photos**. With the exact synthetic blur PSF supplied, the experimental deconvolution lowered average reference-image MAE from 9.92 to 8.50, but these numbers do **not** show blind restoration on real phone photos. The blur safeguard lowered average MAE of Balanced processing from 21.29 to 11.97, although doing nothing on the blurry inputs averaged 9.92. See `docs/iterations/iteration_09_safe_blur_and_manual_deblur.md`.

## Remaining limitations

Real motion PSFs are unknown, blur detection is imperfect and sensitive to scene texture, and user-perceived photo quality has not been validated on a large genuinely independent set. Future work includes camera-photo/human-rating evaluation, automatic kernel estimation or a licensed restoration model, and comprehensive manual mobile UI testing. Never interpret larger Laplacian scores as proof of recovered detail. Dark *and* blurry noisy photos are not reliably detected as blurry (pixel noise dominates the Laplacian), shallow depth of field can read as possible blur, and the Iteration 17 working size, contrast compensation and low-key rule were tuned partly on generated images.


## Iteration 10 — safer default enhancement

Automatic filters no longer run if **potential detail loss** is detected: Laplacian variance below an *editing risk* threshold of 150, or a low-contrast warning. This safeguard is intentionally separate from the unchanged blur *classification* threshold of 75. Explicit manual filters and the Streamlit override remain available.

On 24 controlled synthetic-motion cases derived from eight photographs, previous Auto had mean reference-image MAE 25.76 (worsening 12/24); guarded Auto preserved the input and retained MAE 9.92 (0/24 worsened). Guarded Balanced also preserved 24/24 cases. Four of eight unblurred reference photographs were conservatively left unedited, which may be overly cautious. These are **not real-world deblurring wins**: the rule keeps original pixels rather than recovering lost detail.

Run the reproducible evaluation with `python scripts/evaluate_iteration_10.py results/iteration_10`. See `docs/iterations/iteration_10_auto_safety.md` for the protocol, results, limitations, and commits.


## Iteration 11 — download consistency

The selected photo in the gallery ZIP now matches the current on-screen preview, including an optional manually configured motion-deblur result. Other gallery images use the selected Studio preset, not the selected photo's blur kernel. ZIP filenames are sanitized and disambiguated, and `export_manifest.csv` records how each output was created. See `docs/iterations/iteration_11_export_consistency.md` and run `pytest -q tests/test_export_iteration_11.py`.


## Iteration 12 — research-only blind motion kernel estimation

`photo_quality/blind_psf.py` includes an **experimental, opt-in Python-only** Fourier-spectral estimator for uniform motion-blur angle/length and an abstention gate. It is **not enabled** in the normal Streamlit workflow. On 24 artificial motion-blur cases derived from eight reused source photos, in GitHub CI the ungated candidate improved reconstruction MAE on 19/24; the heuristic confidence gate attempted 16/24 and worsened one case. The same gate declined to alter the original user-supplied real cake photograph (confidence 0.142, threshold 0.5). These are limited, non-independent exploratory results—not evidence of dependable smartphone restoration. The user photo was not pushed to GitHub. See `docs/iterations/iteration_12_blind_psf_estimation.md` and run `python scripts/evaluate_iteration_12.py results/iteration_12`.


## Iteration 13 — dependable phone-photo uploads

Streamlit uploads now use EXIF-aware image decoding, explicit alpha compositing, safe duplicate-name handling, and per-file errors instead of dropping other uploads. JPEG, PNG and WebP files are supported up to 25 MiB and 24 megapixels each; rejected files are reported to the user. See `docs/iterations/iteration_13_upload_robustness.md`. These improvements address ingestion correctness, **not perceived photo quality**.


## Iteration 14 — Native iPhone HEIC support

The Streamlit uploader accepts JPEG, PNG, WebP and HEIC/HEIF photos using the maintained `pillow-heif` decoder. This lets iPhone users upload supported camera images without manual conversion. Photos are processed as 8-bit BGR and exported as JPEG; this is not an HDR-preserving photo editor. See `docs/iterations/iteration_14_iphone_heic.md` and `tests/test_heic_iteration_14.py`.


## Iteration 15 — per-photo edit safety

Manual motion-deblur and risky contrast overrides automatically reset when changing the selected photograph; an override chosen for one photo is never silently applied to the rest of a gallery ZIP. A new end-to-end regression test covers EXIF-oriented and duplicate uploads through ranking, preview, and safe ZIP export, plus a Streamlit interaction test. See `docs/iterations/iteration_15_photo_specific_safety.md`.


## Iteration 17 — edit the photos that need it; restaurant demo session

End-to-end testing found that the Studio and Auto almost never edited dark or low-contrast photos. The Iteration 10 guard treated low contrast as "lost detail", and Laplacian variance falls with the square of contrast, so dark photos also looked blurry. Sharpness is now measured at a standard size (long side ≤ 800 px) and compensated for low contrast. The guard withholds edits only for low sharpness, and low-key scenes get a gentle lift. Strong brightening restores saturation and reduces shadow noise instead of sharpening. Ranking now penalises blur (median-filtered, noise-compensated sharpness).

On the generated restaurant session all 4 blurry shots are flagged and left unedited, and 11/12 others are edited (`main`: 4/12). The ranking puts no blurry shot in the top four (`main` ranked one #2). Noisy copies outrank clean originals in 6/69 cases (was 19/69). Trade-offs: the guard now protects 17/24 synthetic motion-blur cases (was 24/24, missing highly textured scenes), and clean or noisy low-contrast photos are now contrast-boosted. The app no longer uses Streamlit APIs scheduled for removal (`streamlit>=1.52,<2`), caches analysis, and builds the ZIP only on demand. The CLI reads HEIC with EXIF rotation. iPhone JPEGs with an embedded HDR gain map (reported as MPO) are now accepted, and the upload limit is 50 MP (iPhone 24 and 48 MP photos). See `docs/iterations/iteration_17_demo_readiness.md` for the full before/after table and limitations, including that dark *and* blurry noisy photos are still not detected as blurry.
