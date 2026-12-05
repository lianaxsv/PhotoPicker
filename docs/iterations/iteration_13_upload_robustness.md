# Iteration 13 — Real phone-photo upload robustness (December 5, 2026)

## Reproducible defects

PhotoPick's original Streamlit upload handler decoded bytes through OpenCV without explicitly applying JPEG EXIF orientation. Portrait photos from cameras using EXIF rotation could appear sideways. It also stored images in a dictionary keyed only by `file.name`, so two uploads with the same name overwrote one another silently. Transparent PNGs were decoded to three-channel BGR with default transparency handling rather than explicit compositing. Corrupt/oversized images were not consistently bounded before decoding.

## Fix

Added `photo_quality/ingest.py`, using Pillow (already a production dependency) to decode JPEG/PNG/WebP, apply `ImageOps.exif_transpose`, and composite alpha against white. Reject uploads larger than 25 MiB and decoded images larger than 24 million pixels before full conversion. Normalize display filenames and disambiguate collisions using `_2`, `_3`, etc. Decode files independently so a malformed image produces a warning while good uploads continue.

The Streamlit UI now uses this shared function, rather than directly indexing by supplied filename. The existing quality analyzer, ranking rules, tone filters, and manual deblurring algorithm are unchanged.

## Verification

New `tests/test_ingest_iteration_13.py` uses generated test images with EXIF orientation 6, alpha transparency, colliding names, unsafe path strings, invalid bytes, pixel-limit controls and valid images. All tests run in GitHub CI as part of the full Python suite and via an explicit ingestion test command.

These are deterministic robustness tests; they do **not** quantify aesthetic photo quality or prove restored sharpness. End-to-end uploading from iPhone Safari is still a separate manual acceptance requirement.

## Reproduce

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/test_ingest_iteration_13.py
streamlit run app.py
```

Do not treat newly uploaded photos as persisted to the repo or to a shared library; the module processes the uploaded bytes in memory. Streamlit's own upload and process hosting policies still apply.
