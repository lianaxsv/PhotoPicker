"""Iteration 10 conservative enhancement safety benchmark.

24 controlled motion-blur conditions from eight reused scikit-image photographs.
Also checks unblurred originals. The 'blur' labels are generated transformations,
not independently human-labeled photo quality judgments.

Run: python scripts/evaluate_iteration_10.py results/iteration_10
"""
import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from skimage import data

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from photo_quality.core import (
    analyze_image, enhance_image, enhance_studio, adaptive_gamma,
    clahe_luminance, unsharp_mask, DEFAULT_THRESHOLDS
)
from photo_quality.deblur import motion_psf

SOURCES=['astronaut','coffee','chelsea','camera','rocket','grass','hubble_deep_field','retina']
MOTIONS=[(9,0),(15,35),(21,-45)]


def get_photo(name):
    src=getattr(data,name)()
    if src.dtype!=np.uint8:
        src=np.uint8(np.clip(src*255 if src.max()<=1 else src,0,255))
    img=cv2.cvtColor(src, cv2.COLOR_GRAY2BGR if src.ndim==2 else cv2.COLOR_RGB2BGR)
    h,w=img.shape[:2]
    scale=min(320/w,320/h)
    return cv2.resize(img,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA)


def previous_auto(image):
    """Reconstruct prior Auto rules with production functions, for comparison only."""
    out=image.copy()
    before=analyze_image(out)
    issues=before['issues']
    if 'underexposed' in issues or 'overexposed' in issues:
        out,_=adaptive_gamma(out)
    if 'low_contrast' in analyze_image(out)['issues']:
        out=clahe_luminance(out)
    if 25<=before['sharpness']<DEFAULT_THRESHOLDS['blur']:
        out=unsharp_mask(out)
    return out


def mae(a,b):
    return float(np.mean(np.abs(a.astype(np.float32)-b.astype(np.float32))))


def evaluate(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in SOURCES:
        reference=get_photo(name)
        original=analyze_image(reference)
        pristine,pristine_meta=enhance_studio(reference,intensity=.8,style='Balanced')
        rows.append(dict(source=name,condition='pristine',blur_length=0,angle=0,
            method='new_studio',mae_to_reference=round(mae(reference,pristine),4),
            preserved=bool(pristine_meta.get('severe_blur_safeguard',False)),
            laplacian=original['sharpness'],low_contrast='low_contrast' in original['issues']))
        for length,angle in MOTIONS:
            blurred=cv2.filter2D(reference,-1,motion_psf(length,angle),borderType=cv2.BORDER_REFLECT_101)
            new_auto,auto_meta=enhance_image(blurred,mode='auto')
            new_studio,studio_meta=enhance_studio(blurred,intensity=.8,style='Balanced')
            old_studio,_=enhance_studio(blurred,intensity=.8,style='Balanced',allow_severe_blur_edit=True)
            candidates={
                'blurred':blurred,
                'old_auto':previous_auto(blurred),
                'new_auto':new_auto,
                'old_studio':old_studio,
                'new_studio':new_studio,
            }
            analysis=analyze_image(blurred)
            for method,output in candidates.items():
                rows.append(dict(source=name,condition='synthetic_motion',blur_length=length,angle=angle,
                    method=method,mae_to_reference=round(mae(reference,output),4),
                    preserved=bool(auto_meta.get('detail_safeguard')) if method=='new_auto'
                              else bool(studio_meta.get('severe_blur_safeguard')) if method=='new_studio' else False,
                    laplacian=analysis['sharpness'],
                    low_contrast='low_contrast' in analysis['issues']))
    with (folder/'case_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('24 synthetic motion-blur cases, 8 source images')
    for method in ('blurred','old_auto','new_auto','old_studio','new_studio'):
        subset=[r for r in rows if r['condition']=='synthetic_motion' and r['method']==method]
        print(f'{method:11} mean MAE={np.mean([r["mae_to_reference"] for r in subset]):.3f}'
              f' preserved={sum(r["preserved"] for r in subset)}/24')
    pristine=[r for r in rows if r['condition']=='pristine']
    print(f'Original photos protected from preset edits: {sum(r["preserved"] for r in pristine)}/8')
    return rows


if __name__=='__main__':
    evaluate(sys.argv[1] if len(sys.argv)>1 else 'results/iteration_10')
