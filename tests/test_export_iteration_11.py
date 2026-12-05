"""Iteration 11: export must match selected preview and avoid duplicate ZIP names."""
import io
import zipfile
import numpy as np
import cv2
import pytest
from photo_quality.core import encode_jpeg
from photo_quality.export import build_export_zip


def _photos():
    return {
        "birthday.jpg": np.full((90,120,3), (40,80,130), dtype=np.uint8),
        "birthday.png": np.full((90,120,3), (125,80,40), dtype=np.uint8),
    }


def test_export_selected_matches_preview_exactly():
    images=_photos()
    chosen="birthday.png"
    preview=cv2.GaussianBlur(images[chosen], (5,5), 1.25)
    contents=build_export_zip(images,chosen,preview,"Balanced",.8,False,
                              "rank,filename\n1,birthday.png\n", "Manual experimental RL preview")
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        names=archive.namelist()
        assert len(names)==len(set(names))
        assert "rankings.csv" in names and "export_manifest.csv" in names
        jpgs=[n for n in names if n.endswith(".jpg")]
        assert len(jpgs)==2
        # The selected file must be the pixel output currently shown by the UI.
        selected_names=[n for n in jpgs if "birthday_2" in n]
        assert len(selected_names)==1
        assert archive.read(selected_names[0])==encode_jpeg(preview)


def test_zip_safely_handles_names_and_never_overwrites():
    images={
        "../unsafe/photo.jpg":np.full((32,32,3),88,dtype=np.uint8),
        "photo.jpg":np.full((32,32,3),99,dtype=np.uint8),
        "folder\\photo.png":np.full((32,32,3),111,dtype=np.uint8),
    }
    preview=images["photo.jpg"].copy()
    packed=build_export_zip(images,"photo.jpg",preview,"Natural",0.0,False,"a,b\n","None")
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        names=archive.namelist()
        assert len(names)==len(set(names))
        assert len([n for n in names if n.endswith(".jpg")])==3
        assert all(".." not in n and "/" not in n and "\\" not in n for n in names)
        assert all(not n.startswith(".") for n in names)


def test_export_does_not_modify_original_images():
    images=_photos()
    copy={k:v.copy() for k,v in images.items()}
    packed=build_export_zip(images,"birthday.jpg",images["birthday.jpg"].copy(),
                            "Natural",.4,False,"col\n","unchanged")
    assert packed.startswith(b"PK")
    assert all(np.array_equal(images[k],v) for k,v in copy.items())


def test_export_rejects_wrong_selected_image():
    images=_photos()
    with pytest.raises(ValueError):
        build_export_zip(images,"not-present.jpg",images["birthday.jpg"],"Balanced",.8,
                         False,"","")
