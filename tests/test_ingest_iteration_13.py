"""Iteration 13: real-world upload ingestion and metadata regression tests."""
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image
from photo_quality.ingest import decode_upload, load_uploads, MAX_UPLOAD_BYTES, MAX_IMAGE_PIXELS


def _jpeg(size=(30,20),exif=None):
    im=Image.new('RGB',size,(220,30,10))
    output=BytesIO()
    options={'exif':exif} if exif is not None else {}
    im.save(output,format='JPEG',**options)
    return output.getvalue()


def test_exif_orientation_six_rotates_pixel_dimensions():
    exif=Image.Exif()
    exif[274]=6
    image=decode_upload(_jpeg((30,20),exif=exif))
    assert image.shape[:2]==(30,20)


def test_alpha_is_composited_on_white_not_black():
    image=Image.new('RGBA',(12,10),(255,0,0,0))
    image.putpixel((0,0),(255,0,0,255))
    output=BytesIO()
    image.save(output,format='PNG')
    bgr=decode_upload(output.getvalue())
    assert tuple(bgr[5,5])==(255,255,255)
    assert tuple(bgr[0,0])==(0,0,255)


def test_two_same_names_do_not_overwrite_each_other():
    first=_jpeg((22,20))
    second=_jpeg((35,20))
    images,warnings=load_uploads([('IMG_1.jpg',first),('IMG_1.jpg',second)])
    assert len(images)==2 and not warnings
    assert 'IMG_1.jpg' in images and 'IMG_1_2.jpg' in images
    assert images['IMG_1.jpg'].shape[1]==22
    assert images['IMG_1_2.jpg'].shape[1]==35


def test_filename_traversal_and_duplicate_stems_are_safe():
    image=_jpeg()
    images,warnings=load_uploads([('../../hello.jpg',image),('hello.jpg',image),('hello.png',image)])
    assert len(images)==3 and not warnings
    assert all('/' not in name and '\\' not in name and '..' not in name for name in images)


def test_bad_file_does_not_hide_valid_photo():
    images,warnings=load_uploads([('bad.jpg',b'not an image'),('good.jpg',_jpeg())])
    assert len(images)==1 and 'good.jpg' in images
    assert len(warnings)==1 and 'bad.jpg' in warnings[0]


def test_compressed_image_pixel_limit(monkeypatch):
    monkeypatch.setattr('photo_quality.ingest.MAX_IMAGE_PIXELS',500)
    with pytest.raises(ValueError,match='pixel'):
        decode_upload(_jpeg((30,20)))


def test_input_byte_limit():
    with pytest.raises(ValueError,match='large'):
        decode_upload(b'X'*(MAX_UPLOAD_BYTES+1))


def test_corrupted_image_rejected():
    with pytest.raises(ValueError):
        decode_upload(b'not an image')


def test_image_origin_is_not_modified_when_decoded():
    data=_jpeg((30,22))
    result=decode_upload(data)
    assert result.shape==(22,30,3) and result.dtype==np.uint8


def test_iphone_style_mpo_jpeg_is_accepted():
    # Recent iPhone JPEGs embed an HDR gain map, so Pillow reports them as 'MPO'.
    # Iteration 17 found every such upload rejected as "unsupported format".
    photo = Image.new('RGB', (64, 48), (200, 120, 40))
    gain_map = Image.new('RGB', (32, 24), (90, 90, 90))
    buf = BytesIO()
    photo.save(buf, format='MPO', save_all=True, append_images=[gain_map])
    assert Image.open(BytesIO(buf.getvalue())).format == 'MPO'
    decoded = decode_upload(buf.getvalue())
    assert decoded.shape == (48, 64, 3)  # the main photo, not the gain map
    blue, green, red = (int(v) for v in decoded[10, 10])  # BGR; JPEG is lossy
    assert abs(red - 200) < 8 and abs(green - 120) < 8 and abs(blue - 40) < 8


def test_iphone_24mp_dimensions_are_within_limit():
    assert 5712 * 4284 <= MAX_IMAGE_PIXELS   # iPhone "24 MP"
    assert 8064 * 6048 <= MAX_IMAGE_PIXELS   # iPhone 48 MP
