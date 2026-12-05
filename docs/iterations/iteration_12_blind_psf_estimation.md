# Iteration 12 — Experimental blind motion-PSF estimation (December 5, 2026)

**Status: experiment only; no default app integration.**

## Problem and proposed method

Our earlier Richardson–Lucy experiments used the exact synthetic point-spread function (PSF), unavailable for real phone photos. A new estimator in `photo_quality/blind_psf.py` searches candidate line-blur kernels from **7–23 pixels** and angles **−90° to +90° in 15° steps**. It scores how well their Fourier-magnitude notch patterns match the radial-whitened spectra from several 192×192 image patches selected for texture. A heuristic normalized correlation score of at least **0.5** is required before attempting Richardson–Lucy; otherwise the image is returned unchanged.

This confidence score is **not a probability**, and the candidate is restricted to spatially uniform, approximately linear camera motion. Subject motion, variable depth, defocus, rotation, noise and inaccurate blur direction may violate the model.

## Evaluation protocol

Eight real photographic/scientific sources bundled with scikit-image, **reused from earlier iterations**, each subjected to three *artificial* line-motion kernels (9 px/0°, 15 px/35°, 21 px/−45°), for 24 **correlated** test cases. Four original source photos were assigned a development cohort (astronaut, coffee, Chelsea, camera); four were grouped as a secondary cohort (rocket, grass, Hubble Deep Field, retina). We also ran the estimator on the eight unblurred originals.

For each blurred case, compare:
- Input photo with synthetic blur.
- Blind, ungated kernel estimation followed by 8 Richardson–Lucy iterations at 80% blend.
- Same blind candidate applied only when correlation ≥0.5; otherwise no-op.
- Exact generating PSF as an optimistic *oracle baseline*, for reference only.

This is NOT evaluation on independently captured blurry/sharp photo pairs. The 0.5 gate was selected after inspecting results from some of these same sources, including the secondary cohort, so those secondary findings **are not independent calibration validation**. We do not claim a genuine blind held-out success rate.

## Measured outcomes from GitHub Actions CI (source of record)

The earlier local run gave slightly more favorable numbers (20/24 raw wins, 14 gated attempts, no gated harms). Re-execution on GitHub Actions with the actual committed implementation measured the values below, which supersede those preliminary figures.

| Condition / cohort | N | Input MAE | Blind candidate MAE | Gated candidate MAE |
|---|---:|---:|---:|---:|
| Development sources | 12 | 10.062 | 8.933 | 8.897 |
| Secondary sources | 12 | 9.768 | 9.262 | 9.097 |
| Combined | 24 | **9.915** | **9.098** | **8.997** |

- The raw blind-kernel candidate lowered MAE in **19/24** cases but worsened **5/24**.
- The confidence gate attempted 16 of 24 controlled cases and withheld the other 8. **One accepted case increased MAE.** These results are exploratory and the confidence gate was tuned with visibility into some evaluation examples.
- The gate rejected all **8/8 unblurred original sources** in the tested set.
- The user's previously supplied real motion-blurred birthday-cake photo was evaluated **locally only**, without storing it in GitHub. The model's top candidate had score **0.142**, below 0.5; it correctly abstained and left the photo unchanged. Without an aligned sharp reference there is no quantitative evidence that the inferred PSF would improve it.

## Decision

**Do not enable automatic blind deblurring in the normal app pipeline.** The estimate is encouraging on injected uniform camera motion but has no verified success on the authentic phone photo that motivated this work. The algorithm and data-generation benchmark live in an experimental module and can be studied or revised without breaking the production app.

Future work: obtain independently sourced and appropriately licensed naturally blurred/sharp paired photos; split source scenes strictly before calibrating any confidence threshold; collect blind human ratings on actual phone photos; compare against a pretrained restoration model with verified redistribution/license; profile large-image latency and memory.

## Reproduction and Git history

```bash
pip install -r requirements-dev.txt scikit-image matplotlib
pytest -q tests/test_blind_psf_iteration_12.py
python scripts/evaluate_iteration_12.py results/iteration_12
```

Commits are separated into test, implementation, intact-photo regression, benchmark, CI and this documentation. No private user photos were committed. MAE is a **pixel-fidelity** metric, not a subjective judgment.
