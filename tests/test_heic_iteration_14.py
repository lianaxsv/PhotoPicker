"""Iteration 14: iPhone HEIC ingestion roundtrip and filename regression."""
from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from photo_quality.ingest import decode_upload, load_uploads


def test_iphone_heic_decodes_as_bgr():
    # Create a genuine HEIF container in CI using the installed libheif plugin,
    # not a JPEG mislabeled .heic.
    from pillow_heif import from_pillow
    src=Image.new('RGB',(80,50),(28,145,223))
    buf=BytesIO()
    from_pillow(src).save(buf)
    loaded=decode_upload(buf.getvalue())
    assert loaded.shape==(50,80,3)
    assert loaded.dtype==np.uint8
    assert abs(int(loaded[25,40,0])-223)<20
    assert abs(int(loaded[25,40,1])-145)<20
    assert abs(int(loaded[25,40,2])-28)<20


def test_mixed_heic_and_jpeg_distinct_filenames():
    from pillow_heif import from_pillow
    im=Image.new('RGB',(60,40),(40,110,215))
    heic=BytesIO()
    from_pillow(im).save(heic)
    jpeg=BytesIO()
    im.save(jpeg,'JPEG')
    images,warnings=load_uploads([('IMG_0001.HEIC',heic.getvalue()),
                                 ('IMG_0001.jpg',jpeg.getvalue())])
    assert not warnings and len(images)==2
    assert 'IMG_0001.heic' in images and 'IMG_0001.jpg' in images


def test_mislabeled_text_is_rejected():
    with pytest.raises(ValueError):
        decode_upload(b'not a real HEIC image')
