# Iteration 11 — Consistent image exports and safe filenames (December 5, 2026)

## Observed problem

The Streamlit app displayed and offered a single-photo download for `corrected`, which could come from manually configured Richardson–Lucy deblurring. However, the "Download complete gallery" ZIP independently recomputed `enhance_studio` for **all** images, so the selected ZIP output could differ from the image the user saw and downloaded individually. ZIP output names were formed from `Path(name).stem + "_enhanced.jpg"`; uploads named e.g. `birthday.jpg` and `birthday.png` both became `birthday_enhanced.jpg`, producing duplicate ZIP members. These are deterministic source-code bugs; this iteration does not change the photo-quality algorithms.

## Implementation

New pure export function `photo_quality/export.py:build_export_zip` takes the actual selected output pixels, original image mapping, Studio settings, ranking CSV and selected processing metadata. It:
- Stores the **exact selected UI preview**, including opt-in manual deblur settings.
- Applies the selected Studio style independently to other photos. It never silently reuses a blur-kernel estimate chosen for one photograph on others.
- Normalizes uploaded names to safe, collision-free archive filenames. Distinct uploads with the same stem are suffixed `_2`, `_3`, etc.
- Adds `export_manifest.csv` with original name, export filename, processing source and operations; keeps `rankings.csv`.
- Preserves original input arrays. Rejects selected images absent from the gallery and mismatched preview dimensions.
- Leaves manual single-photo download behavior unchanged.

## Tests and scope

New `tests/test_export_iteration_11.py` checks:
1. Byte-for-byte equality of the JPEG bytes for the selected ZIP output and the JPEG-encoded preview displayed by the app.
2. Unique output names for differing extensions with the same stem.
3. Path sanitization, including directory traversal and Windows separators in filenames.
4. No mutation of original pixel arrays.
5. Invalid selected names raise `ValueError`.

These are deterministic functional tests, not subjective image quality evaluations. Test cases use generated arrays and no private photos. CI runs this suite alongside the existing application and benchmark tests. Once CI passes, merge through a dedicated GitHub pull request; keep the code commits separate.

## Remaining limitations

ZIP generation is synchronous and still encodes every image in memory; very large photo collections may consume significant RAM. There is no claim of automatic real-world image deblurring. End-user manual testing on iPhone Safari remains necessary.

Reproduce: `python -m pytest -q tests/test_export_iteration_11.py`
