# Iteration 17 — Edit the photos that need it, and a restaurant demo session (December 5, 2026)

## Problems found in end-to-end testing

A full test pass (unit tests, all benchmark scripts, a scripted walk through every Streamlit control, and a real-browser run with phone-style uploads) found no crashes, but the editing was mostly switched off:

1. **The Studio refused to edit most photos.** Iteration 10's guard preserved any photo flagged `low_contrast` or with Laplacian variance below 150. Underexposed photos are almost always low contrast, and Laplacian variance scales with the square of contrast, so dark photos also looked "blurry". On six scikit-image photos (`data.cat` duplicates `chelsea`), the Studio left 7/7 of the ×0.4-darkened and 7/7 of the hazy versions untouched, although overriding the guard moved all 14 closer to the original. All five images in the old synthetic sample gallery were preserved, including the clean reference.
2. **Sharp but dark or flat photos were flagged `possibly_blurry`.**
3. **Sharpness depended on resolution.** The same scene scores far lower as a 12 MP phone photo than as a 600 px image, and the thresholds were calibrated on 128–600 px images.
4. **Ranking barely penalised blur.** The ranking's σ=2-smoothed Laplacian removes the fine detail that separates sharp from slightly blurry shots (a missed-focus pizza scored 7.3, the sharp pasta 5.9), so blurry shots ranked near the top.
5. **The app used `use_container_width`**, which Streamlit scheduled for removal after 2025-12-31, while `requirements.txt` allowed any future Streamlit.
6. Every rerun (each slider move) re-ranked all photos and rebuilt the whole ZIP.
7. The CLI silently skipped HEIC files, ignored EXIF rotation, and crashed with a traceback on a missing folder.

## Changes

**Detection (`photo_quality/core.py: analyze_image`)**
- Metrics are measured on a copy whose long side is at most `ANALYSIS_MAX_SIDE = 800` px. Smaller images are unchanged, so the earlier 128–512 px calibration studies are unaffected. 800 was chosen on the generated restaurant set (blurry shots ≤ 42, sharp shots ≥ 159; at 640 px one sharp shot fell to 111, at 1024 px sharp shots fell to 89).
- `sharpness` is now contrast-compensated: Laplacian variance × `min(max((50 / contrast)², 1), 16)`. It is never scaled down, so normal-contrast photos keep their previous values. The uncompensated value is reported as `raw_sharpness`. The blur cutoff (75) and edit-risk cutoff (150) are unchanged.

**Safety guard (`enhance_studio`, `enhance_image(mode='auto')`)**
- Edits are withheld only for low (compensated) sharpness. Low contrast alone no longer blocks an edit, because it is what CLAHE is for.
- **Low-key scenes:** dark overall (mean LAB L < 100) but with highlights already near full scale (99.5th-percentile L ≥ 200), as in a night launch or a candle flame. These are usually dark on purpose, while underexposed photos have dim highlights too (≤ 190 in every case measured). The Studio applies only a gentle lift (gamma ≥ 0.85, half the CLAHE blend), and Auto leaves them as shot.

**Studio quality for dark photos.** When the luminance gamma is below 0.8 (a strong lift):
- an edge-preserving bilateral filter is applied to luminance and the colour channels are lightly blurred (shadow noise reduction);
- if the brightened photo is visibly grainy, non-local-means denoising replaces the bilateral filter ("grain reduction" in the Applied list). Grain is measured at full and half size, because JPEG and phone processing smear sensor noise into 2–3 px blobs that a per-pixel estimate misses. Clean dark photos measured ≤ 3.3 and grainy ones 5.8–14. Strength is 1.6 × (grain − 1.5), capped at 14, and applied only from 3 up. A 3×3 median runs first to remove near-black specks from clipped shadow noise, 30% of the median-filtered detail is added back so surfaces don't look plastic, and colour is blurred more as grain rises. A tester's iPhone photo darkened 2 stops with sensor noise went from heavy grain and dark specks to fine grain, in 0.35 s at 3.7 MP;
- LAB chroma is scaled with the brightness lift (capped at 2.5×). Brightening L alone leaves colours grey; with compensation, edited dark shots reach 0.87–0.98 of the saturation of a properly exposed shot of the same scene;
- selective sharpening is skipped, because it would mainly sharpen noise.

The "Applied" list in the UI names each of these steps.

**Overexposure.** Testers' phone photos pushed 1.5 stops over were not flagged and ranked *first*. Phones meter toward mid-grey, so an overexposed photo can average about 135, which the exposure score treats as ideal, while its 7.8% blown highlights were below the 18% clipping threshold. A photo is now also `overexposed` when more than 5% of pixels are blown (grey ≥ 243) and mean brightness is above 110. Well-exposed photos measured ≤ 2%, and up to 5% only in dark scenes with lamps. The score subtracts 3 × (blown fraction − 1%), capped at 0.3, scaled up from 0 at brightness 90 to full at 130, so lamps in night shots are not penalised. For overexposed photos, the Studio darkens midtones toward LAB lightness 118 and Auto toward grey 110. The Applied list says that blown highlights cannot be recovered.

**Ranking.** Ranking sharpness is the Laplacian variance of a 3×3 median-filtered image minus 6× the Immerkær noise-variance estimate, contrast-compensated, and mapped to [0, 1] on a log scale from 10 to 300. Weights are unchanged (40/35/25 with clipping and noise penalties). Results were stable for noise weights 3–8 and nearby log ranges.

**App**
- The sample gallery is now `demo_photos/restaurant`: 16 computer-generated photos from a restaurant meal (see below). The UI says they are generated.
- Analysis is cached per set of files. The ZIP is built only when its download button is clicked (Streamlit's deferred `data` callable).
- `use_container_width` is replaced with `width="stretch"`, and `requirements.txt` now pins `streamlit>=1.52,<2` (1.50 added `width` for images; 1.52 added deferred downloads).
- Guard messages are specific: "looks blurry" (score < 75) or "borderline" (75–150, with a note that shallow focus often scores low). The override is labelled "Edit anyway, even if the photo may be blurry".

**Uploads.** Testing with real iPhone JPEGs found every one rejected as "unsupported format". Recent iPhone JPEGs embed an HDR gain map, so Pillow reports them as `MPO` rather than `JPEG`. `MPO` is now accepted (the first frame is the photo). The pixel limit rose from 24 to 50 MP: iPhone "24 MP" photos are 5712×4284 (24.5 MP) and were just over the old limit, and 48 MP ones are 8064×6048. Enhancing a 48.8 MP photo takes about 1.9 s. On-screen previews are downscaled to 1600 px; edits and downloads stay full resolution. Five real phone photos (four iPhone MPO JPEGs at 12 and 24 MP, one Sony JPEG) now load upright, and none is flagged.

**CLI.** Uses the app's decoder (HEIC, EXIF rotation, size limits), reports skipped files, and exits with a usage error when the input folder is missing.

## Second round: testing with degraded copies of real phone photos

Testers made degraded copies of their own photos with a script that simulates camera problems in linear light: −2 stop underexposure with sensor noise, +1–1.5 stop overexposure, veiling glare, high-ISO noise, curved hand-shake (10–25 px), defocus (radius 4–8 px), slight softness (radius ~2 px), and combinations. We ran the same script on five more real photos (four iPhone, one Sony), for 6 photos × 10 versions.

**Problems found.** In a tester's set, the ranking put the too-bright copy first and the hazy and slightly soft copies above the original. Neither blurry copy was flagged. The edits also had problems: the too-dark copy came out grainy, the too-bright one was barely darkened, and the hazy one looked grey and cool.

Causes:
- Exposure credit peaked at mean grey 128, so a correctly exposed night shot (88) lost to brighter, damaged copies.
- Ranking sharpness gave full credit from 300, which the originals and the hazy and soft copies all exceeded.
- Measured at 800 px, a 5 px blur on a 2576 px photo shrinks to ~1.6 px. Across different scenes, no absolute blur threshold separates the softest sharp original (114 at 1600 px) from the sharpest blurry copy (157).
- Strong brightening only applied a light bilateral filter.
- The edits worked on lightness only, which could neither darken an overexposed photo nor restore colour lost to haze.

**Changes**
- **Similar-shot comparison (`rank_images`).** Photos are grouped by a 32×32 blurred, normalised thumbnail (correlation ≥ 0.85). Same scenes measured ≥ 0.81 even when badly exposed; unrelated scenes ≤ 0.75. Within a group, fine detail is measured at 1200 px as (Laplacian variance − 20σ̂²) / grey variance and compared with the most detailed reference frame. References exclude over- or underexposed and blurry frames, and frames with less than 80% of the group's best contrast, because contrast normalisation over-corrects dark or flat frames. A photo below 42% of the reference is flagged `blurrier_than_similar_shot`. Sharpness credit scales from 0 at 10% to full at 75%. On the phone set, blurry copies measured ≤ 0.35 and sharp ones ≥ 0.50. The Studio warns on such photos and offers to switch to the best-scoring sharp frame in the group.
- **Exposure** gets full credit for mean grey 80–170, falling to 0 at 20 and 240. Blown highlights are handled separately (see Overexposure above).
- **Haze.** The veil is the darkest 0.5% of the min-RGB channel in linear light: ≤ 0.001 on every original and 0.028–0.048 on hazy copies. The score subtracts 2.5 × (veil − 1%), capped at 0.12. The `hazy` flag needs veil > 2%, contrast < 60, and no overexposure (blown photos have lifted blacks too). The Studio removes the veil by inverting I = J(1 − v) + v in linear light, before the lightness edits. On a tester's hazy photo, colour went from 14.6 to 18.0 chroma (original: 23.7) and warmth from +10.9 to +13.7 b* (original: +17.8). Previously the edit left colour unchanged.
- **Noise penalty.** 0.03 per unit of pixel-noise σ above 1 (measured at 1200 px), capped at 0.15.

**Results on the 6 × 10 phone set**
- The original ranks first in 6/6 groups (before: 1/6 in the tester's set) and beats its degraded copies in 54/54 pairs.
- Blurry copies are flagged 12/12; originals and other non-blur versions 0/36; slightly soft copies 1/6.
- Ranked as one 60-photo session, the top five are the five originals.
- Mean rank: original 1.0, noisy 2.7, slightly soft 3.3, dark and flat 4.2, hazy 4.8, everything 5.3, shake 7.8, too bright 8.2, too dark 8.5, defocus 9.2.
- Analysis of a 24 MP photo takes 0.14 s.

Earlier benchmarks: noisy copies outranking the clean original fell from 6/69 to 0/69 (Iteration 3). Iteration 5 Balanced MAE: low contrast 45.24 → 41.14, bright 46.00 → 43.54, noise 26.69 → 24.34, dark 22.47 → 22.55. Iteration 10 (17/24) and Michael's blur split (77.8%) are unchanged. The restaurant session still ranks all good shots first.

Thresholds were tuned on this phone set, the restaurant set and their degradations, so these results are not an independent test.

## Generated restaurant session

`scripts/generate_restaurant_demo.py` renders six scenes procedurally in linear light: dining room, pasta, wine and candle, pizza, dessert, and latte art. It then "photographs" each one with a simple phone-camera model:

- exposure
- hand-shake trajectory or focus-disk blur
- shot and read noise scaled by ISO
- vignetting and lens haze
- tone curve with a midtone S-curve
- non-local-means noise reduction, in-camera sharpening, and JPEG (one HEIC)

`ground_truth.csv` records the intended condition of each frame: 6 good, 4 blurry, 3 too dark, 2 too bright, 1 hazy, and 1 borderline. **These are rendered images, not real photographs.** The thresholds above were tuned partly on them, so they are not an independent test.

Result with the final code:
- all 4 blurry shots are flagged and left unedited;
- the borderline shot (sharp, a little dark, mostly out-of-focus background) scores 91 and is held for confirmation;
- the other 11 shots are edited by default;
- the ranking puts the good shots first and the blurry and too-dark shots last.

## Measurements (same scripts, `main` vs this branch)

| Benchmark | main | this branch |
|---|---:|---:|
| Restaurant set: blurry shots flagged | 4/4 | 4/4 |
| Restaurant set: non-blurry shots not flagged blurry | 8/12 | 12/12 |
| Restaurant set: non-blurry shots edited by default | 4/12 | 11/12 |
| Restaurant set: blurry shots in the top 4 of the ranking | 1 (ranked #2) | 0 |
| scikit-image degradations edited by default (Studio) — ×0.4 dark / hazy | 0/7, 0/7 | 7/7, 7/7 |
| Iteration 3: noisy copy outranks clean original | 19/69 | 6/69 |
| Iteration 8 (Michael) evaluation split, current threshold: sensitivity / specificity / balanced accuracy | 69.4% / 83.3% / 76.4% | 55.6% / 100% / 77.8% |
| Iteration 10: synthetic motion-blur cases protected by the guard | 24/24 | 17/24 |
| Iteration 10: mean MAE of guarded Balanced on those cases (doing nothing: 9.92) | 9.92 | 14.61 |
| Iteration 5 real photos, mean MAE to reference, dark ×0.45, Balanced | 53.79 | 22.47 |
| Iteration 5, low contrast, Balanced | 48.54 | 45.24 |
| Iteration 5, bright ×1.5+25, Balanced | 47.41 | 46.00 |
| Iteration 5, unchanged originals, Auto / Balanced | 0.00 / 8.74 | 9.30 / 12.31 |
| Iteration 5, noise σ=18, Auto / Balanced (input 13.45) | 13.45 / 21.10 | 23.98 / 26.69 |

The trade-offs are deliberate and visible in the last rows:
- **Weaker motion-blur protection.** The 7 motion-blur cases no longer protected are highly textured scenes (grass, the Hubble deep field) that keep high Laplacian energy when blurred. The old guard caught them mainly because they are also low contrast.
- **Clean and noisy low-contrast photos are now edited.** MAE to a reference penalises any change to an already good photo, and CLAHE amplifies existing noise. Most of the remaining "unchanged" cost comes from the naturally low-contrast cat (now contrast-boosted) and the Hubble image. In the Hubble image, downscaling averages away the tiny stars, so it is not recognised as low-key.

## Known limitations

- **Dark *and* blurry noisy photos are not detected as blurry.** Pixel noise dominates the Laplacian. Neither the old raw measure nor noise-variance subtraction separated them from dark sharp photos in our tests. This needs a multi-scale blur measure.
- **Shallow depth of field reads as possible blur.** A mostly out-of-focus background scores low.
- **A single photo's blur is judged only against fixed thresholds at 800 px.** Blur on a large photo is caught only when the session has a sharper similar shot.
- Similar shots are grouped by overall layout. A burst with large reframing may not be grouped. Two different subjects photographed against the same background will be grouped, which is harmless unless one is much more detailed.
- The Studio's "Heuristic score" judges the photo alone, so it can differ from the gallery score, which includes the similar-shot comparison.
- The low-key rule is a single heuristic. Its 200 threshold sits between 190 (the brightest highlight of an underexposed case) and 208 (the dimmest intentional one), a narrow margin.
- No human ratings were used. The only real photos were six phone photos and their synthetic degradations. Treat all numbers as development measurements.

## Reproduce

```bash
python scripts/generate_restaurant_demo.py          # regenerates demo_photos/restaurant (about 40 s)
python -m pytest -q tests/test_detail_calibration_iteration_17.py
python -m pytest -q
python scripts/evaluate_iteration_10.py results/iteration_10
python scripts/evaluate_ranking_iteration_03.py
python scripts/evaluate_real_photos_iteration_05.py
```
