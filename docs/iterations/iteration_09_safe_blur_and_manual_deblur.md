# Iteration 9 — Safe blur preview and experimental deconvolution (December 5, 2026)

## Motivation and user feedback

The previous real-photo human evaluation found that increasing Balanced contrast made the blurry birthday-cake photo visually worse. The PhotoPick quality score had increased despite a negative preference. Preserve the original by default when blur is detected; allow an opt-in classical deblurring experiment instead of treating sharpening as restoration.

## Separate commits

1. `a42a9f2` — regression tests for blur-preserving presets and deconvolution
2. `5db99e8` — experimental Richardson–Lucy motion deblur module
3. `de6c301` — default preservation when `possibly_blurry` is detected
4. `773a71d` — manual motion angle/length/iterations/blend controls in Streamlit
5. `5df1aed` — automated GitHub Actions tests + Streamlit smoke test
6. `9a36ea5` — reproducible eight-source known-kernel benchmark
7. This documentation commit — results, trade-offs and limitations

Michael Ren's additive evaluation PR #2 was merged separately in commit `37ec1ca`; the production blur threshold stays at 75.

## Implementation

Preserve source pixels for Natural, Balanced, and Vivid when the existing `possibly_blurry` classifier fires (Laplacian variance < 75), unless the user explicitly checks an override. The user may opt in to Richardson–Lucy deconvolution on LAB luminance with an estimated **line blur** PSF and adjustable length (3–41 px), angle (−90° to +90°), iterations (1–20), and blend (0–100%). A wrong PSF may introduce ringing or noise; the app labels this as *experimental*. Auto-mode image detection and ranking logic are otherwise unchanged.

## Controlled benchmark

Eight existing scikit-image photographs: astronaut, coffee, chelsea, camera, rocket, grass, Hubble Deep Field, and retina. Three PSFs per source, (9 px, 0°), (15 px, 35°), (21 px, −45°), 24 **correlated synthetic degradations** from only eight photographs. Resize preserving aspect ratio to 320 px maximum. For each image, compare unprocessed blur, former Balanced 80% (safeguard overridden), newly guarded Balanced 80%, and Richardson–Lucy (8 iterations, 80% blend) using the **exact generating kernel**. MAE and PSNR are computed relative to the reference photo.

| Method | Cases | Average MAE ↓ | Average PSNR ↑ |
| --- | ---: | ---: | ---: |
| Blurry input | 24 | 9.92 | 23.98 dB |
| Former Balanced 80% | 24 | 21.29 | 19.97 dB |
| Guarded Balanced 80% | 24 | 11.97 | 23.24 dB |
| RL with true PSF | 24 | **8.50** | **25.65 dB** |

- Known-kernel Richardson–Lucy reduced MAE in **24/24** cases, approximately 14.3% lower aggregate mean than blurry inputs.
- Guarded Balanced improved mean MAE compared with old Balanced, but remained worse than doing nothing (11.97 versus 9.92).
- The blur flag triggered the safeguard on **16/24** synthetic blurred cases; 8 remained unprotected. Improving blur detection or adding an explicit 'original-first' default is future work.
- This is an **oracle-PSF experiment**. It does not show that PhotoPick can infer blur kernels from phone photos, and source images are reused from prior studies.
- The eight-source split is not genuinely unseen or representative. These metrics assess pixel fidelity, not human preference.

## Verification and demo photo

The local original-plus-new Python suite passed 19/19 tests. GitHub Actions commit `9a36ea5` passed the combined automated suite, Streamlit default-gallery smoke test, and benchmark. Personal image previously supplied by the user (birthday cake with camera motion) had Laplacian sharpness 9.355. Guarded Balanced produced **zero pixel change**. The personal image was NOT committed, and the experimental Richardson–Lucy preview has not been human-rated.

## Next work and honest limitations

- Capture real blurry/sharp camera pairs or user-rated blur cases (not just synthetic blur).
- Build a reliable *blind* motion-kernel estimator, or integrate a properly licensed restoration network with benchmarks.
- Measure blind human preference and failure rate. Increasing a numerical 'sharpness' score is not proof of restoration.
- The on-device/mobile browser experience and every interactive Streamlit path have not been manually verified; CI checked the sample gallery.
- Do not present the exact-kernel reconstruction results as automatic real-world deblurring.

### Reproduce

```bash
python -m pip install -r requirements-dev.txt scikit-image matplotlib
python -m pytest -q
python scripts/evaluate_iteration_09.py results/iteration_09
streamlit run app.py
```

The local cumulative report through Iteration 9 retains historical results and appends these findings, while raw benchmark rows are saved in `results/iteration_09/results.csv`.
