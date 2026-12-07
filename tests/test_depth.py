"""Synthetic metric tests prevent plausible-looking but incorrect depth results."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from evaluate_depth import fit_global_scale, compute_metrics, shared_valid_masks, resize_reference, evaluate_runs


class DepthTests(unittest.TestCase):
    def test_known_scale_is_recovered_and_metrics_are_zero(self):
        gt = np.arange(1, 25, dtype=np.float64).reshape(3, 2, 4)
        pred = gt / 2
        mask = np.ones_like(gt, dtype=bool)
        scale = fit_global_scale(pred, gt, mask)
        self.assertAlmostEqual(scale, 2)
        metrics, per_frame = compute_metrics(pred, gt, mask, scale)
        self.assertAlmostEqual(metrics['rmse_m'], 0)
        self.assertAlmostEqual(metrics['absrel_percent'], 0)
        self.assertAlmostEqual(metrics['scale_cv_percent'], 0)
        self.assertEqual(metrics['evaluation_pixels'], gt.size)
        self.assertEqual(len(per_frame), 3)

    def test_only_calibration_indices_affect_scale(self):
        gt = np.ones((10, 2, 2), dtype=np.float64) * 4
        pred = np.ones_like(gt) * 2
        cal = [0, 4, 9]
        scale = fit_global_scale(pred[cal], gt[cal], np.ones_like(gt[cal], dtype=bool))
        gt[[1,2,3,5,6,7,8]] = 100
        scale_after = fit_global_scale(pred[cal], gt[cal], np.ones_like(gt[cal], dtype=bool))
        self.assertEqual(scale_after, scale)
        metrics, _ = compute_metrics(pred[[1,2,3,5,6,7,8]], gt[[1,2,3,5,6,7,8]],
                                     np.ones((7,2,2), dtype=bool), scale)
        self.assertAlmostEqual(metrics['rmse_m'], 96)

    def test_shared_masks_and_original_validity_are_distinct(self):
        gt = np.array([[[1., 0., 2., 3.]]])
        a = np.array([[[1., 7., np.nan, 3.]]])
        b = np.array([[[1., 0., 2., -1.]]])
        mask, fractions = shared_valid_masks(gt, [a, b])
        np.testing.assert_array_equal(mask, [[[True,False,False,False]]])
        np.testing.assert_allclose(fractions, [2/3, 2/3])
        metrics, _ = compute_metrics(a, gt, mask, 1.)
        self.assertAlmostEqual(metrics['rmse_m'], 0.)
        self.assertEqual(metrics['evaluation_pixels'], 1)

    def test_cross_frame_scale_cv_does_not_depend_on_global_units(self):
        gt = np.ones((3,2,2), dtype=np.float64) * 4
        pred = gt / np.array([1.,2.,3.])[:,None,None]
        mask = np.ones_like(gt, dtype=bool)
        first, _ = compute_metrics(pred, gt, mask, 1.)
        second, _ = compute_metrics(pred*100, gt, mask, .01)
        self.assertAlmostEqual(first['scale_cv_percent'], second['scale_cv_percent'])
        self.assertAlmostEqual(first['scale_cv_percent'], np.std([1.,2.,3.])/2*100)

    def test_mismatched_shapes_and_empty_masks_fail_loudly(self):
        with self.assertRaises(ValueError):
            shared_valid_masks(np.ones((1,2,2)), [np.ones((1,3,3))])
        with self.assertRaises(ValueError):
            fit_global_scale(np.ones((1,2,2)), np.ones((1,2,2)), np.zeros((1,2,2), bool))
        partial_mask = np.ones((3,2,2), bool)
        partial_mask[1] = False
        with self.assertRaises(ValueError):
            fit_global_scale(np.ones((3,2,2)), np.ones((3,2,2)), partial_mask)

    def test_gt_units_and_invalid_depth_are_preserved(self):
        raw = np.full((480,640), 10000, dtype=np.uint16)
        raw[:, :320] = 0
        result = resize_reference(raw, 518, 392, {'mode':'crop'})
        self.assertEqual(result.shape, (392,518))
        self.assertEqual(set(np.unique(result)), {0.,2.})
        with self.assertRaises(ValueError):
            resize_reference(np.ones((100,100), np.uint16), 518,392,{'mode':'crop'})
        with self.assertRaises(ValueError):
            resize_reference(raw,518,518,{'mode':'pad'})


    def test_saved_runs_align_by_ids_and_use_identical_holdout_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_root = root / 'data'
            image_root.mkdir()
            all_rows = []
            for index in range(20):
                rgb_path = image_root / f'rgb_{index}.png'
                depth_path = image_root / f'depth_{index}.png'
                cv2.imwrite(str(rgb_path), np.zeros((480,640,3), np.uint8))
                cv2.imwrite(str(depth_path), np.full((480,640), (index+1)*1000, np.uint16))
                role = ('calibration' if index in (0,4,9) else
                        'evaluation' if index < 10 else 'context')
                all_rows.append({'frame_id':str(index), 'role':role,
                                 'rgb_path':str(rgb_path), 'depth_path':str(depth_path),
                                 'rgb_timestamp':str(index), 'depth_timestamp':str(index)})
            paths = []
            for label, count, factor in [('ten',10,2.), ('twenty',20,3.)]:
                run = root / label
                run.mkdir()
                paths.append(run)
                rows = all_rows[:count]
                with (run/'manifest.csv').open('w', newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                config={'preprocessing':{'mode':'crop','input_width':518,'input_height':392}}
                (run/'config.json').write_text(json.dumps(config))
                depths=np.stack([np.full((392,518), (i+1)*.2/factor, np.float32) for i in range(count)])
                frame_ids=np.array([str(i) for i in range(count)])
                if count == 20:
                    depths[1,0,0]=np.nan
                    depths=depths[::-1]
                    frame_ids=frame_ids[::-1]
                np.savez_compressed(run/'predictions.npz',depth=depths,frame_ids=frame_ids)
            result=evaluate_runs(paths,root/'evaluation')
            self.assertEqual(result['calibration_frame_ids'], ['0','4','9'])
            self.assertEqual(result['evaluation_frame_ids'], ['1','2','3','5','6','7','8'])
            for row,factor in zip(result['results'],[2.,3.]):
                self.assertAlmostEqual(row['global_scale'],factor,places=5)
                self.assertLess(row['rmse_m'],1e-6)
                self.assertEqual(row['evaluation_pixels'],7*392*518-1)
            self.assertEqual(result['results'][0]['prediction_valid_percent'],100.)
            self.assertLess(result['results'][1]['prediction_valid_percent'],100.)
            with np.load(root/'evaluation'/'inspection.npz') as inspection:
                self.assertFalse(inspection['shared_mask'][0,0,0])
                self.assertEqual(inspection['pred_depth_aligned_0'].shape,(7,392,518))

if __name__ == '__main__':
    unittest.main()
