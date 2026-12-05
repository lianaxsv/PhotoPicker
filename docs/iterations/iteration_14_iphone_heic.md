# Iteration 14 — Native iPhone HEIC / HEIF uploads (December 5, 2026)

## User-facing defect

PhotoPick accepted JPEG, PNG and WebP, but not Apple's commonly used HEIC/HEIF still-photo format. A user had to manually convert iPhone photos before uploading, and simple extension changes would not decode actual HEIC containers.

## Change

Add the maintained `pillow-heif` Pillow decoder plugin, registered with `register_heif_opener(thumbnails=False)`. Accept HEIC/HEIF in the Streamlit upload field and in `photo_quality.ingest`. The existing path still corrects EXIF orientation, composites alpha on white, bounds input size and decoded pixels, and isolates invalid files. The analyzer, ranking weights, and deblurring algorithms are unchanged.

The project now recommends Python **3.11+** to support current Pillow and pillow-heif versions. HEIC input is converted to BGR uint8 for OpenCV processing; exported edits remain JPEG. Higher bit depth / HDR dynamic range may be compressed to 8-bit by the imaging pipeline; do not claim HDR preservation.

## Tests

`tests/test_heic_iteration_14.py` creates an actual HEIF container using `pillow_heif.from_pillow`, decodes it through the production ingestion function, verifies pixel dimensions/color within lossy tolerance, and checks mixed HEIC/JPEG uploads and invalid input rejection.

These are deterministic file-compatibility tests, not benchmarks of photo quality. Native iPhone camera capture, Safari upload UI and live deployment still require hands-on testing.

## Reproduction

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/test_heic_iteration_14.py
streamlit run app.py
```
