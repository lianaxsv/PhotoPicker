"""Safe, reproducible PhotoPick gallery export.

Always writes the exact selected preview pixels supplied by the Streamlit UI.
Other photographs receive the conservative Studio settings without copying the selected photo's risky override. Individual output JPEG
names are unique, including when uploaded files share the same stem.
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np

from photo_quality.core import encode_jpeg, enhance_studio


def _safe_stem(name: str) -> str:
    # A user's uploaded filename is data, never an archive path.
    basename = str(name).replace('\\', '/').split('/')[-1]
    stem = Path(basename).stem
    stem = re.sub(r'[^a-zA-Z0-9_.-]+', '_', stem).strip('._-')[:80]
    return stem or 'photo'


def build_export_zip(
    images: dict[str, np.ndarray],
    selected_name: str,
    selected_preview: np.ndarray,
    preset: str,
    intensity: float,
    allow_detail_edit: bool,
    ranking_csv: str,
    selected_operations: str = '',
) -> bytes:
    """Export images and metadata without changing the input mapping.

    For the selected image, use the exact preview, including any manually
    configured motion-deblur result. Do NOT silently apply those same PSF
    parameters to unrelated photos. The remaining images use Studio preset.
    """
    if selected_name not in images:
        raise ValueError('Selected photo is not part of this gallery')
    original = images[selected_name]
    if (not isinstance(selected_preview, np.ndarray)
            or selected_preview.dtype != np.uint8
            or selected_preview.shape != original.shape):
        raise ValueError('Selected preview must match the source image dimensions and type')
    out = io.BytesIO()
    used: set[str] = set()
    manifest: list[dict[str,str]] = []
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name,image in images.items():
            stem = _safe_stem(name)
            attempt = 1
            while True:
                suffix = '' if attempt == 1 else f'_{attempt}'
                filename = f'{stem}{suffix}_enhanced.jpg'
                if filename not in used:
                    used.add(filename)
                    break
                attempt += 1

            if name == selected_name:
                edited = selected_preview
                source = 'exact_selected_preview'
                operations = selected_operations or 'Selected UI preview'
            else:
                edited,info = enhance_studio(image, intensity=intensity,
                    style=preset,allow_severe_blur_edit=False)
                source = f'{preset} studio preset'
                operations = '; '.join(info['applied']) or 'No operation'

            archive.writestr(filename, encode_jpeg(edited))
            manifest.append({'original_name':name,'export_name':filename,
                             'source':source,'operations':operations})

        archive.writestr('rankings.csv',ranking_csv)
        manifest_buf=io.StringIO()
        writer=csv.DictWriter(manifest_buf,
                              fieldnames=['original_name','export_name','source','operations'])
        writer.writeheader()
        writer.writerows(manifest)
        archive.writestr('export_manifest.csv',manifest_buf.getvalue())
    return out.getvalue()
