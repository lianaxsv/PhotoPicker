"""Safe photo upload decoding for Streamlit and other PhotoPick callers.

Corrects phone EXIF orientation, composites transparency against white,
bounds decoded image size, and preserves multiple files with equal names.
Uploaded bytes remain in memory and are not persisted by this module.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener(thumbnails=False)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# iPhone "24 MP" photos are 5712x4284 (24.5 MP) and 48 MP ones 8064x6048.
MAX_IMAGE_PIXELS = 50_000_000
# Pillow reports JPEGs that embed extra images (such as the HDR gain map in
# recent iPhone JPEGs, or camera multi-picture files) as 'MPO'; the first
# frame is the ordinary photo, and Image.open decodes that frame.
ALLOWED_FORMATS = {'JPEG', 'MPO', 'PNG', 'WEBP', 'HEIF', 'HEIC'}


def decode_upload(content: bytes) -> np.ndarray:
    """Return EXIF-corrected BGR uint8; reject malformed/oversized files."""
    if not isinstance(content,(bytes,bytearray)) or not content:
        raise ValueError('File is empty or not an image')
    if len(content)>MAX_UPLOAD_BYTES:
        raise ValueError('Upload is too large (25 MB maximum)')
    try:
        with Image.open(io.BytesIO(content)) as loaded:
            if loaded.format not in ALLOWED_FORMATS:
                raise ValueError('Unsupported image format (JPEG, PNG, WebP and HEIC only)')
            width,height=loaded.size
            if width<=0 or height<=0 or width*height>MAX_IMAGE_PIXELS:
                raise ValueError(f'Image is larger than the {MAX_IMAGE_PIXELS // 1_000_000} megapixel limit')
            # EXIF orientation is frequently set by phone cameras.
            oriented=ImageOps.exif_transpose(loaded)
            if oriented.mode in ('RGBA','LA') or 'transparency' in oriented.info:
                rgba=oriented.convert('RGBA')
                white=Image.new('RGBA',rgba.size,(255,255,255,255))
                white.alpha_composite(rgba)
                rgb=white.convert('RGB')
            else:
                rgb=oriented.convert('RGB')
            return cv2.cvtColor(np.array(rgb,dtype=np.uint8),cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ValueError('Cannot decode image safely') from exc


def _safe_name(name: str) -> str:
    filename=str(name).replace('\\','/').split('/')[-1]
    stem=Path(filename).stem
    stem=re.sub(r'[^a-zA-Z0-9_.-]+','_',stem).strip('._-')[:80] or 'photo'
    ext=Path(filename).suffix.lower()
    if ext not in {'.jpg','.jpeg','.png','.webp','.heic','.heif'}:
        ext='.jpg'
    return stem+ext


def load_uploads(files: list[tuple[str,bytes]]) -> tuple[dict[str,np.ndarray],list[str]]:
    """Decode uploads separately: one broken photo does not discard the rest."""
    images: dict[str,np.ndarray]={}
    warnings: list[str]=[]
    for supplied_name,content in files:
        safe=_safe_name(supplied_name)
        stem,ext=Path(safe).stem,Path(safe).suffix
        unique=safe
        i=2
        while unique in images:
            unique=f'{stem}_{i}{ext}'
            i+=1
        try:
            images[unique]=decode_upload(content)
        except ValueError as exc:
            warnings.append(f'{safe}: {exc}')
    return images,warnings
