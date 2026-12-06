"""Iteration 15: photo-specific risky controls and full ingestion-to-export path."""
from io import BytesIO
import zipfile
import cv2
import numpy as np
from PIL import Image

from photo_quality.ingest import load_uploads
from photo_quality.core import rank_images, enhance_studio, encode_jpeg
from photo_quality.export import build_export_zip
from photo_quality.session import photo_selection_state


def test_photo_switch_resets_unsafe_controls_only_on_change():
    state={'photopick_selected':'first.jpg',
           'motion_deblur_enabled':True,'allow_risky_edits':True,
           'unrelated_setting':'retained'}
    photo_selection_state(state,'first.jpg')
    assert state['motion_deblur_enabled'] is True
    photo_selection_state(state,'second.jpg')
    assert state['photopick_selected']=='second.jpg'
    assert state['motion_deblur_enabled'] is False
    assert state['allow_risky_edits'] is False
    assert state['unrelated_setting']=='retained'


def test_gallery_zip_does_not_reuse_selected_risky_override():
    rng=np.random.default_rng(991)
    selected=rng.integers(0,255,(128,128,3),dtype=np.uint8)
    other=np.full((128,128,3),60,dtype=np.uint8)
    cv2.circle(other,(64,64),44,(75,75,75),-1)
    other=cv2.GaussianBlur(other,(0,0),6)  # blurry: the Studio guard keeps it unedited
    images={'chosen.jpg':selected,'other.jpg':other}
    preview,_=enhance_studio(selected,intensity=.8,style='Vivid',allow_severe_blur_edit=True)
    payload=build_export_zip(images,'chosen.jpg',preview,'Vivid',.8,True,'rank\n1\n','manual')
    with zipfile.ZipFile(BytesIO(payload)) as zipped:
        assert zipped.read('chosen_enhanced.jpg')==encode_jpeg(preview)
        assert zipped.read('other_enhanced.jpg')==encode_jpeg(other)


def test_full_phone_upload_to_export():
    rgb=Image.new('RGB',(40,25),(140,80,35))
    exif=Image.Exif()
    exif[274]=6
    first=BytesIO()
    rgb.save(first,'JPEG',exif=exif)
    second=BytesIO()
    rgb.save(second,'JPEG')

    images,warnings=load_uploads([
        ('phone.jpg',first.getvalue()),
        ('phone.jpg',second.getvalue()),
        ('bad.jpg',b'bad input'),
    ])
    assert len(images)==2
    assert len(warnings)==1
    assert images['phone.jpg'].shape==(40,25,3)
    assert images['phone_2.jpg'].shape==(25,40,3)

    ranks=rank_images(images)
    selected=ranks[0]['filename']
    preview,_=enhance_studio(images[selected],style='Balanced',intensity=.8)
    packed=build_export_zip(images,selected,preview,'Balanced',.8,
                            False,'rank,photo\n1,phone.jpg\n','studio')
    with zipfile.ZipFile(BytesIO(packed)) as zipped:
        names=zipped.namelist()
        assert len(names)==4
        assert len(names)==len(set(names))
        assert 'rankings.csv' in names
        assert 'export_manifest.csv' in names
        assert sum(name.endswith('.jpg') for name in names)==2


def test_streamlit_switch_resets_risky_widgets():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(__import__('pathlib').Path(__file__).resolve().parents[1]/'app.py'),default_timeout=100).run()
    assert not app.exception
    assert len(app.checkbox)>=2 and len(app.button)>=2
    app.checkbox[0].set_value(True).run()
    app.checkbox[1].set_value(True).run()
    assert app.checkbox[0].value is True
    assert app.checkbox[1].value is True
    # Selecting a different gallery thumbnail must reset both risky controls.
    next(b for b in app.button if b.label == 'Open in studio').click().run()
    assert not app.exception
    assert app.checkbox[0].value is False
    assert app.checkbox[1].value is False
