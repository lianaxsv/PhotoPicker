# Iteration 15 — Per-photo editing safety and upload-to-export verification (December 5, 2026)

## Bugs addressed

The Streamlit manual Richardson–Lucy preview checkbox and risky-contrast override were global widget values. Changing the selected gallery photo could carry those settings over to a different photo without explicit consent. In addition, the ZIP export applied the currently enabled risky override to **all** other gallery photos, even if the user intended to edit only the selected one.

## Implementation

- Introduced pure `photo_quality/session.py:photo_selection_state` to track selection changes and reset `motion_deblur_enabled` and `allow_risky_edits` only when selecting a new photo.
- Streamlit gallery thumbnail buttons now use a callback, executed before the next script rerun, so widget state changes occur safely before control rendering.
- When an entirely new upload gallery invalidates the selected filename, Streamlit schedules a one-time reset at the start of the next script pass.
- Gallery ZIP exports use the **exact selected preview** and conservative/default Studio safeguards on unselected images; experimental PSF parameters and risky overrides are not propagated.

## Verification

`tests/test_session_export_iteration_15.py` checks:
1. Switching photos resets risky flags without affecting unrelated settings.
2. With the selected photo's risky override enabled, an unrelated low-detail photo remains pixel-for-pixel preserved in the ZIP.
3. A full generated-camera workflow: EXIF-oriented JPEG upload, duplicate filename disambiguation, corrupt-file isolation, photo ranking, Studio output, and ZIP export.
4. A Streamlit AppTest interaction that enables both risky controls, switches gallery thumbnails, and confirms both controls reset.

The tests use deterministic synthetic fixtures rather than user photographs and do not establish improved subjective photo quality. iPhone Safari still requires manual device-level acceptance testing. The existing blur detection threshold, ranking, and experimental blind-kernel module are unchanged.

## Reproduce

```bash
python -m pytest -q tests/test_session_export_iteration_15.py
python -m pytest -q
```
