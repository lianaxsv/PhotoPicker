"""Iteration 9: same-scene, known-kernel blur evaluation (not blind restoration).

Requires scikit-image. Run:
 python scripts/evaluate_iteration_09.py results/iteration_09
Inputs are distinct photographs distributed with scikit-image; blur variants
derive from the same sources, so 24 variants are NOT independent photographs.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage import data

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from photo_quality.core import analyze_image, enhance_studio
from photo_quality.deblur import motion_psf, richardson_lucy_luma

SOURCES=['astronaut','coffee','chelsea','camera','rocket','grass','hubble_deep_field','retina']
BLURS=[(9,0),(15,35),(21,-45)]

def get_photo(name):
    src=getattr(data,name)()
    if src.dtype!=np.uint8:
        src=np.uint8(np.clip(src*255 if src.max()<=1 else src,0,255))
    im=cv2.cvtColor(src,cv2.COLOR_GRAY2BGR if src.ndim==2 else cv2.COLOR_RGB2BGR)
    h,w=im.shape[:2]
    scale=min(320/w,320/h)
    return cv2.resize(im,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA)

def error(reference,candidate):
    delta=reference.astype(np.float64)-candidate.astype(np.float64)
    mae=float(np.abs(delta).mean())
    mse=float((delta**2).mean())
    return round(mae,4),round(float(10*np.log10(255**2/mse)),4) if mse else float('inf')

def evaluate(destination):
    folder=Path(destination)
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in SOURCES:
        reference=get_photo(name)
        for length,angle in BLURS:
            blurry=cv2.filter2D(reference,-1,motion_psf(length,angle),borderType=cv2.BORDER_REFLECT_101)
            safe,info=enhance_studio(blurry,intensity=.8,style='Balanced')
            old,_=enhance_studio(blurry,intensity=.8,style='Balanced',allow_severe_blur_edit=True)
            rl=richardson_lucy_luma(blurry,length,angle,iterations=8,blend=.8)
            variants={'blurred':blurry,'balanced_previous':old,'balanced_safe':safe,'richardson_lucy_known_psf':rl}
            for method,output in variants.items():
                mae,psnr=error(reference,output)
                rows.append(dict(source=name,cohort='exploratory' if name in SOURCES[:4] else 'secondary',
                    blur_length=length,angle=angle,method=method,mae=mae,psnr=psnr,
                    sharpness=analyze_image(blurry)['sharpness'],
                    safeguard_active=bool(info.get('severe_blur_safeguard',False))))
            if name in ('astronaut','coffee','chelsea') and length==15:
                images=[cv2.resize(im,(260,260)) for im in (blurry,old,safe,rl,reference)]
                cv2.imwrite(str(folder/f'{name}_comparison.jpg'),np.concatenate(images,axis=1))
    with (folder/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in ('blurred','balanced_previous','balanced_safe','richardson_lucy_known_psf'):
        selected=[x for x in rows if x['method']==method]
        print(method,len(selected),'MAE',round(np.mean([x['mae'] for x in selected]),3),
              'PSNR',round(np.mean([x['psnr'] for x in selected]),3))
    inputs={(r['source'],r['blur_length'],r['angle']):r
            for r in rows if r['method']=='blurred'}
    restored=[r for r in rows if r['method']=='richardson_lucy_known_psf']
    print('RL known-kernel improvements',sum(r['mae']<inputs[r['source'],r['blur_length'],r['angle']]['mae']
          for r in restored),'/',len(restored))
    return rows

if __name__=='__main__':
    evaluate(sys.argv[1] if len(sys.argv)>1 else 'results/iteration_09')
