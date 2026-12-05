# Iteration 10 — Conservative Auto and Studio detail-risk safeguards (December 5, 2026)

## Why this iteration was necessary

After Iteration 9, a manually configured known-PSF deblur option was available, but the regular Auto enhancement path still applied gamma correction/CLAHE/unsharp masking to blurry photos. On the previous eight-source, 24-condition controlled set, **Auto increased average reference-image MAE from 9.92 (blurry input) to approximately 25.76**; 12/24 conditions became less faithful to the sharp source. Iteration 9's studio-only protection missed 8/24 cases.

These are controlled synthetic-motion degradations of eight reused photographs—not new independently captured blurry photos, human ratings, or proof of perceived quality.

## Method

Keep the actual blur-detection cutoff at **75 Laplacian variance** (Michael's evaluation and the production blur flag remain unchanged). Introduce a *separate, conservative edit-risk cutoff* of **150**, evaluated alongside the existing `low_contrast` flag. The thresholds have different purposes:

- **Classifier, 75:** report `possibly_blurry`.
- **Editing safeguard, 150 or low contrast:** avoid automatically altering photos when detail may be unreliable, including some motion-blurred cases the classifier misses.

`enhance_image(..., mode='auto')` now preserves input pixels under this detail-risk condition. Specific user-invoked modes (`gamma`, `clahe`, `sharpen`) remain available, and `enhance_studio(..., allow_severe_blur_edit=True)` still permits intentional contrast changes. The Streamlit sidebar labels the override as an explicit decision rather than implying the image must be blurry. No changes to ranking, threshold 75, or manually configured Richardson–Lucy deconvolution.

## Actual measured results — same controlled cohort

Eight previously used scikit-image source photographs × three motion kernels per source = **24 correlated synthetic blur conditions**. Mean absolute error (MAE) is relative to each source photograph; lower means greater *pixel fidelity*, not necessarily higher perceived image quality.

| Condition or pipeline | Mean MAE | Worsened compared with blurred input |
|---|---:|---:|
| Unedited blur | 9.92 | — |
| Previous Auto | 25.76 | 12/24 |
| New guarded Auto | **9.92** | **0/24** |
| Previous Balanced with override | 21.29 | Not counted in this iteration |
| New guarded Balanced | **9.92** | **0/24** |

The new conservative risk rule protected 24/24 synthetic blurred conditions in this particular cohort, compared to 16/24 for the original studio-only safeguard. These results are **no-op preservation**, not restored detail. A no-op necessarily matches the input's reference MAE, so do not report it as a deblurring improvement.

**Trade-off checked on the eight unblurred originals:** 4/8 original source images (Chelsea, rocket, grass and Hubble Deep Field) were also protected from preset edits due to low contrast. These are not independently human-annotated as needing enhancement; the safeguard may unnecessarily withhold useful corrections on low-contrast but otherwise acceptable photos.

### Evaluation procedure

`scripts/evaluate_iteration_10.py` produces row-level metrics for old/new Auto and Studio behavior plus unblurred controls. It reconstructs the prior Auto sequence from the same helper functions, without modifying production code to rerun old behavior. New tests cover co-occurring low exposure and blur, low contrast, manual gamma opt-in, the old-detector-miss case, and unchanged clear-photo editing.

## Commits, verification, and limitations

- `f0062e9` — regression tests for the unsafe Auto path
- `d2f0a05` — prevent automatic filter application on flagged uncertain detail
- `0f14427` — repair the deterministic test fixtures
- `95d5073` — distinguish conservative edit-risk threshold from blur classification
- `b5c6703` — test boundary case below safety threshold but above blur threshold
- `eaf05a7` — reproducible benchmark and unblurred control measurements
- `0c749e9` — clear user-facing risk warnings
- This documentation commit — measured outcomes and explicit limitations

Risks: 150 is a precautionary cutoff selected after inspecting controlled outcomes; it has **not** been calibrated on an independent human-labeled set. Low contrast is not necessarily blur. Photos that evade both conditions can still receive harmful edits. This iteration favors avoiding unrequested damage over aggressively correcting every questionable image. Performance on naturally blurred smartphone images and perceptual preference remain unvalidated.

Reproduce:
```bash
pip install -r requirements-dev.txt scikit-image matplotlib
pytest -q
python scripts/evaluate_iteration_10.py results/iteration_10
```
