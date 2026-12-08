"""Independent raw-array recomputation, fixed-support sensitivity and hard-frame plates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from review_math import calibrated_metrics, common_support


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rectangular evidence tables with explicit headers."""
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Recompute from uint16 references and float32 predictions, without metric imports."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--alignment-root', type=Path,
                    help='Fresh three-sampler output directory; defaults to the archived project location')
    a = ap.parse_args()
    root, out = a.root.resolve(), a.output.resolve()
    alignment_root = (a.alignment_root.resolve() if a.alignment_root else
                      root/'revisions/v2_20261207/alignment_real_run01')
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((root/'manifests/manifest_10.csv').open()))
    ids = [r['frame_id'] for r in rows]
    calibration = [i for i,r in enumerate(rows) if r['role']=='calibration']
    evaluation = [i for i,r in enumerate(rows) if r['role']=='evaluation']
    assert len(calibration)==3 and len(evaluation)==7
    preds, rgbs = [], None
    for n in (10,20,40):
        with np.load(root/f'outputs/tum_{n}/predictions.npz', allow_pickle=False) as p:
            lookup = {v:i for i,v in enumerate(p['frame_ids'].tolist())}
            indices = [lookup[x] for x in ids]
            preds.append(p['depth'][indices,...,0].astype(np.float64))
            if rgbs is None:
                rgbs = np.moveaxis(p['images'][indices],1,-1)
    raw = [cv2.imread(str(root/'data/rgbd_dataset_freiburg1_desk/depth'/Path(r['depth_path']).name),cv2.IMREAD_UNCHANGED) for r in rows]
    assert all(x.dtype==np.uint16 and x.shape==(480,640) for x in raw)
    modes = ['legacy_opencv_nearest','pil_nearest','opencv_nearest_exact']
    refs = [np.stack([cv2.resize(x,(518,392),interpolation=cv2.INTER_NEAREST) for x in raw]).astype(np.float64)/5000,
            np.stack([np.asarray(Image.fromarray(x).resize((518,392),Image.Resampling.NEAREST)) for x in raw]).astype(np.float64)/5000,
            np.stack([cv2.resize(x,(518,392),interpolation=cv2.INTER_NEAREST_EXACT) for x in raw]).astype(np.float64)/5000]
    fixed_mask = common_support(refs,preds)
    result_rows, per_rows, results, maximum_difference = [], [], {}, 0.
    for support in ('native_support','fixed_cross_sampler_support'):
        for mode, gt in zip(modes,refs):
            mask = common_support([gt],preds) if support=='native_support' else fixed_mask
            official_rows = list(csv.DictReader((alignment_root/mode/'depth_metrics.csv').open()))
            for j,n in enumerate((10,20,40)):
                m = calibrated_metrics(preds[j],gt,mask,calibration,evaluation)
                if support=='native_support':
                    for key in ('global_scale','rmse_m','absrel_percent','scale_cv_percent','calibration_pixels','evaluation_pixels'):
                        difference = abs(m[key]-float(official_rows[j][key]))
                        maximum_difference = max(maximum_difference,difference)
                        assert difference<1e-10,(mode,n,key,difference)
                record = {'support':support,'sampler':mode,'input_frames':n,**{k:v for k,v in m.items() if k!='per_frame'},
                          'grid_coverage_percent':100*m['evaluation_pixels']/(7*392*518)}
                result_rows.append(record)
                results[(support,mode,n)] = m
                for i,frame in enumerate(evaluation):
                    per_rows.append({'support':support,'sampler':mode,'input_frames':n,'frame_id':ids[frame],**m['per_frame'][i]})
    write_csv(out/'sensitivity_all.csv', result_rows)
    write_csv(out/'sensitivity_per_frame.csv',per_rows)
    np.savez_compressed(out/'fixed_support.npz',frame_ids=np.array(ids),mask=fixed_mask)
    ranks=[]
    for support in ('native_support','fixed_cross_sampler_support'):
        for mode in modes:
            group=[r for r in result_rows if r['support']==support and r['sampler']==mode]
            ranks.append({'support':support,'sampler':mode,**{key:[r['input_frames'] for r in sorted(group,key=lambda x:x[key])] for key in ('rmse_m','absrel_percent','scale_cv_percent')}})
    report={'raw_recomputation_max_abs_difference':maximum_difference,'calibration_frame_ids':[ids[i] for i in calibration],
            'alignment_root': str(alignment_root),
            'evaluation_frame_ids':[ids[i] for i in evaluation],'rankings':ranks,
            'fixed_support_calibration_pixels':int(fixed_mask[calibration].sum()),'fixed_support_evaluation_pixels':int(fixed_mask[evaluation].sum()),
            'main_protocol':'Retain legacy OpenCV INTER_NEAREST as the frozen baseline; other samplers and fixed support are sensitivity analyses.',
            'versions':{'numpy':np.__version__,'opencv':cv2.__version__,'pillow':Image.__version__}}
    (out/'review_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Same ROI and color limits for both frames and input counts. It is an illustrative central window.
    roi=(170,105,390,300)
    for frame_id in ('1305031464.695663','1305031465.695668'):
        i=ids.index(frame_id); gt=refs[0][i]; mask=common_support([refs[0]],preds)[i]
        aligned=[preds[j][i]*results[('native_support',modes[0],n)]['global_scale'] for j,n in enumerate((10,20,40))]
        error=[np.abs(p-gt) for p in aligned]
        fields=[rgbs[i],np.where(mask,gt,np.nan),np.where(mask,aligned[1],np.nan),np.where(mask,aligned[2],np.nan),
                np.where(mask,error[1],np.nan),np.where(mask,error[2],np.nan),mask]
        names=['RGB','Reference (m)','20-frame depth (m)','40-frame depth (m)','20-frame |error| (m)','40-frame |error| (m)','Shared valid mask']
        fig, axes=plt.subplots(2,7,figsize=(21,6.2),layout='constrained')
        for row in range(2):
            for col,(field,name) in enumerate(zip(fields,names)):
                ax=axes[row,col]
                data=field if row==0 else field[roi[1]:roi[3],roi[0]:roi[2]]
                kwargs={} if col==0 else ({'cmap':'gray','vmin':0,'vmax':1} if col==6 else {'cmap':'magma' if col>=4 else 'viridis','vmin':0,'vmax':.6 if col>=4 else 4.})
                ax.imshow(data,**kwargs); ax.set_title(name if row==0 else 'Same central ROI',fontsize=10);ax.axis('off')
                if row==0: ax.add_patch(plt.Rectangle((roi[0],roi[1]),roi[2]-roi[0],roi[3]-roi[1],fill=False,edgecolor='cyan',linewidth=1))
        fig.suptitle(f'{frame_id} | frozen baseline sampling; one scale per run; gray/blank = excluded',fontsize=13)
        fig.savefig(out/f'hard_frame_{frame_id}.png',dpi=150);plt.close(fig)
        # Individual clean panels for slide editors; PNGs retain the same depth and error ranges.
        dest=out/f'hard_frame_{frame_id}';dest.mkdir(exist_ok=True)
        Image.fromarray((np.clip(rgbs[i],0,1)*255).astype(np.uint8)).save(dest/'rgb.png')
        Image.fromarray(mask.astype(np.uint8)*255).save(dest/'mask.png')
        np.savez_compressed(dest/'arrays.npz',gt_depth_m=gt,pred20_m=aligned[1],pred40_m=aligned[2],mask=mask,rgb=rgbs[i])
        meta={'frame_id':frame_id,'reference_depth_file':Path(rows[i]['depth_path']).name,'roi_xyxy':roi,'depth_range_m':[0,4],
              'absolute_error_range_m':[0,.6],'sampler':modes[0], 'scales':{str(n):results[('native_support',modes[0],n)]['global_scale'] for n in (20,40)},
              'metrics':{str(n):results[('native_support',modes[0],n)]['per_frame'][evaluation.index(i)] for n in (20,40)},
              'interpretation_limit':'Spatial patterns identify locations of errors. They do not establish occlusion, texture or motion as a causal explanation.'}
        (dest/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
