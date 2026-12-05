"""Iteration 12: controlled blind-kernel evaluation (no oracle information for estimate).

Eight previously used source photographs, 24 correlated injected-motion cases,
plus eight intact originals. Uses a 0.5 spectral-correlation abstention rule,
which is a development heuristic (NOT an independently validated probability).
Run: python scripts/evaluate_iteration_12.py results/iteration_12
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_iteration_09 import SOURCES, BLURS, get_photo, error
from photo_quality.blind_psf import estimate_motion_psf, try_blind_motion_deblur
from photo_quality.deblur import motion_psf, richardson_lucy_luma


def run(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,name in enumerate(SOURCES):
        reference=get_photo(name)
        cohort='development' if i<4 else 'secondary'
        intact_meta=estimate_motion_psf(reference)
        rows.append(dict(source=name,cohort=cohort,condition='unblurred',
            true_length=0,true_angle=0,
            estimated_length=intact_meta['length'],estimated_angle=intact_meta['angle'],
            confidence=intact_meta['confidence_score'],accepted=intact_meta['accepted'],
            blurry_mae=0,blind_mae=0,abstained_mae=0,known_psf_mae=0))
        for length,angle in BLURS:
            blurred=cv2.filter2D(reference,-1,motion_psf(length,angle),
                                  borderType=cv2.BORDER_REFLECT_101)
            meta=estimate_motion_psf(blurred)
            # Unconditionally attempting the inferred kernel is a research baseline.
            blind=richardson_lucy_luma(blurred,meta['length'],meta['angle'],
                                       iterations=8,blend=.8)
            guarded=blind if meta['accepted'] else blurred.copy()
            # The known PSF is an optimistic upper baseline, never used for estimation.
            oracle=richardson_lucy_luma(blurred,length,angle,iterations=8,blend=.8)
            rows.append(dict(source=name,cohort=cohort,condition='synthetic_motion',
                true_length=length,true_angle=angle,
                estimated_length=meta['length'],estimated_angle=meta['angle'],
                confidence=meta['confidence_score'],accepted=meta['accepted'],
                blurry_mae=round(error(reference,blurred)[0],4),
                blind_mae=round(error(reference,blind)[0],4),
                abstained_mae=round(error(reference,guarded)[0],4),
                known_psf_mae=round(error(reference,oracle)[0],4)))

    with (folder/'case_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for group in ('development','secondary','all'):
        sub=[r for r in rows if r['condition']=='synthetic_motion' and
             (group=='all' or r['cohort']==group)]
        n=len(sub)
        means={k:round(float(np.mean([x[k] for x in sub])),3) for k in
               ('blurry_mae','blind_mae','abstained_mae','known_psf_mae')}
        print(group,'N',n,'means',means,
              'attempted',sum(r['accepted'] for r in sub),
              'blind_wins',sum(r['blind_mae']<r['blurry_mae'] for r in sub),
              'guarded_harmed',sum(r['abstained_mae']>r['blurry_mae'] for r in sub))
    intact=[r for r in rows if r['condition']=='unblurred']
    print('Unblurred source images accepted for deblur:',sum(x['accepted'] for x in intact),'/',len(intact))
    print('IMPORTANT: same eight previously reused photos; no human labels or true blind-real-photo reference.')
    return rows


if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'results/iteration_12')
