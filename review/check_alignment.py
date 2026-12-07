"""Synthetic coordinate check only; never infers an impact on real depth metrics."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version


def coordinate_check():
    W,H,w,h=640,480,518,392
    result={'scope':'Synthetic coordinate ramps, not real prediction or GT depth',
        'opencv_version':cv2.__version__,'pillow_version':pillow_version,'input_wh':[W,H],'output_wh':[w,h]}
    for name,raw,factor in [('x',np.tile(np.arange(W,dtype=np.uint16),(H,1)),w/W),
                            ('y',np.tile(np.arange(H,dtype=np.uint16)[:,None],(1,W)),h/H)]:
        legacy=cv2.resize(raw,(w,h),interpolation=cv2.INTER_NEAREST)
        exact=cv2.resize(raw,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
        pil=np.array(Image.fromarray(raw).resize((w,h),Image.Resampling.NEAREST))
        rgb_coordinates=np.array(Image.fromarray(raw.astype(np.float32)).resize((w,h),Image.Resampling.BICUBIC))
        result[name]={
            'legacy_minus_pil_bicubic_mean_source_pixels':float(np.mean(legacy-rgb_coordinates)),
            'legacy_minus_pil_bicubic_mean_output_pixels':float(np.mean(legacy-rgb_coordinates)*factor),
            'pil_nearest_minus_pil_bicubic_mean_output_pixels':float(np.mean(pil-rgb_coordinates)*factor),
            'opencv_exact_minus_pil_bicubic_mean_output_pixels':float(np.mean(exact-rgb_coordinates)*factor),
            'legacy_vs_pil_nearest_different_percent':float(np.mean(legacy!=pil)*100),
            'opencv_exact_vs_pil_nearest_different_percent':float(np.mean(exact!=pil)*100),
            'maximum_exact_vs_pil_nearest_source_pixel_difference':int(np.max(np.abs(exact.astype(int)-pil.astype(int))))}
        assert .45<abs(result[name]['legacy_minus_pil_bicubic_mean_output_pixels'])<.55
        assert abs(result[name]['pil_nearest_minus_pil_bicubic_mean_output_pixels'])<.03
    # Label resampling must preserve invalid zeros and avoid interpolated depths.
    depth=np.zeros((H,W),np.uint16);depth[:,W//2:]=10000
    for resized in [cv2.resize(depth,(w,h),interpolation=cv2.INTER_NEAREST),
                    cv2.resize(depth,(w,h),interpolation=cv2.INTER_NEAREST_EXACT),
                    np.array(Image.fromarray(depth).resize((w,h),Image.Resampling.NEAREST))]:
        assert set(np.unique(resized))=={0,10000}
    result['zero_and_depth_values_preserved']=True
    result['interpretation']='A coordinate convention mismatch warrants real-data sensitivity evaluation. These synthetic values are not depth errors and do not establish a change in model ranking.'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=coordinate_check()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
