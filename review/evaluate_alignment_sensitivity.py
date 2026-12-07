"""CPU-only comparison, ready for use after raw NPZ and reference PNGs are local.

Run from this bundle:
python evaluate_alignment_sensitivity.py --runs /path/tum_10 /path/tum_20 /path/tum_40 --output /new/path

Requires numpy, opencv-python-headless and Pillow. It retains each source model
prediction and the fixed 3-calibration/7-evaluation split. Each resampling branch
refits the calibration scale using only the same three calibration depth labels.
Reference validity can differ between interpolation branches, so pixel counts
must be inspected alongside the scores. No branch is declared a new benchmark.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,help='Local TUM sequence root containing rgb/ and depth/; remaps original absolute manifest paths')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Choose a new output directory')
    for run in args.runs:
        for name in ['predictions.npz','manifest.csv','config.json']:
            if not (run/name).is_file(): raise FileNotFoundError(run/name)
    source=Path(__file__).resolve().parent/'baseline_code/evaluate_depth.py'
    spec=importlib.util.spec_from_file_location('vggt_baseline_depth',source)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    original_load=module.load_run
    def load_with_local_data(path):
        run=original_load(path)
        if args.data_root:
            data_root=args.data_root.expanduser().resolve()
            for row in run.rows:
                for field,folder in [('rgb_path','rgb'),('depth_path','depth')]:
                    local=data_root/folder/Path(row[field]).name
                    if not local.is_file(): raise FileNotFoundError(local)
                    row[field]=str(local)
        return run
    module.load_run=load_with_local_data
    original=module.resize_reference
    reports={}
    for mode in ['legacy_opencv_nearest','pil_nearest','opencv_nearest_exact']:
        def resize(raw,width,height,preprocessing,current_mode=mode):
            validated=original(raw,width,height,preprocessing)
            if current_mode=='legacy_opencv_nearest': return validated
            if current_mode=='pil_nearest':
                return np.array(Image.fromarray(raw).resize((width,height),Image.Resampling.NEAREST)).astype(np.float64)/5000.
            return cv2.resize(raw,(width,height),interpolation=cv2.INTER_NEAREST_EXACT).astype(np.float64)/5000.
        module.resize_reference=resize
        report=module.evaluate_runs(args.runs,args.output/mode)
        report['reference_resampling_audit']={'mode':mode,'purpose':'sensitivity only','opencv_version':cv2.__version__,
            'local_data_root_remap':str(args.data_root.resolve()) if args.data_root else None}
        (args.output/mode/'depth_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        reports[mode]=report['results']
    (args.output/'alignment_sensitivity.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    print('Completed three CPU evaluation branches. Check validity support as well as metric rankings.')


if __name__=='__main__': main()
