"""Exercise all three evaluation branches on generated sloped-depth fixtures.

This is a synthetic CPU integration check. It does not use or replace real VGGT
predictions. It also verifies rebasing unavailable absolute manifest paths.
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='alignment-smoke-',dir=ROOT) as temp:
    base=Path(temp);data=base/'data';(data/'rgb').mkdir(parents=True);(data/'depth').mkdir()
    raw=np.tile((10000+10*np.arange(640)).astype(np.uint16),(480,1))
    ref=cv2.resize(raw,(518,392),interpolation=cv2.INTER_NEAREST).astype(np.float64)/5000.
    fields=['frame_id','rgb_timestamp','depth_timestamp','rgb_path','depth_path','role']
    for i in range(40):
        cv2.imwrite(str(data/'rgb'/f'{i}.png'),np.zeros((480,640,3),np.uint8))
        cv2.imwrite(str(data/'depth'/f'{i}.png'),raw)
    runs=[]
    for count,factor in [(10,2.),(20,3.),(40,4.)]:
        run=base/f'tum_{count}';run.mkdir();runs.append(run)
        with (run/'manifest.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for i in range(count):
                writer.writerow(dict(frame_id=str(i),rgb_timestamp=i,depth_timestamp=i,
                    rgb_path=f'/unavailable/source/rgb/{i}.png',depth_path=f'/unavailable/source/depth/{i}.png',
                    role='calibration' if i in (0,4,9) else ('evaluation' if i<10 else 'context')))
        (run/'config.json').write_text(json.dumps({'preprocessing':{'mode':'crop','input_width':518,'input_height':392}}))
        np.savez_compressed(run/'predictions.npz',depth=np.repeat((ref/factor).astype(np.float32)[None,...],count,axis=0),frame_ids=np.array([str(i) for i in range(count)]))
    out=base/'comparison'
    process=subprocess.run([sys.executable,str(ROOT/'evaluate_alignment_sensitivity.py'),'--runs',*[str(p) for p in runs],
        '--output',str(out),'--data-root',str(data)],text=True,capture_output=True)
    if process.returncode: raise RuntimeError(process.stdout+'\n'+process.stderr)
    results=json.loads((out/'alignment_sensitivity.json').read_text())
    assert set(results)=={'legacy_opencv_nearest','pil_nearest','opencv_nearest_exact'}
    for result,factor in zip(results['legacy_opencv_nearest'],[2.,3.,4.]):
        assert result['rmse_m']<1e-6
        assert abs(result['global_scale']-factor)<1e-5
        assert result['evaluation_frames']==7
    for mode in ['pil_nearest','opencv_nearest_exact']:
        assert all(result['rmse_m']>1e-5 for result in results[mode]), 'New sampling branch did not change the synthetic reference geometry'
    record={'status':'passed','scope':'Synthetic CPU integration, not real-data reevaluation',
        'branches':list(results),'local_path_remap_verified':True,'legacy_known_scale_recovered':True,
        'alternative_sampling_changes_synthetic_depth_error':True,
        'legacy_rmse_m':[r['rmse_m'] for r in results['legacy_opencv_nearest']],
        'pil_nearest_rmse_m':[r['rmse_m'] for r in results['pil_nearest']]}
    (ROOT/'audit_results').mkdir(parents=True,exist_ok=True)
    (ROOT/'audit_results/sensitivity_script_smoke_check.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
