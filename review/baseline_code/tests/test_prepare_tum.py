"""Tests pin the sampling/association protocol before any predictions exist."""
import csv
import tempfile
import unittest
from pathlib import Path

from prepare_tum import associate_timestamps, nested_indices, prepare_dataset


class SamplingTests(unittest.TestCase):
    def test_nested_groups_keep_both_endpoints(self):
        groups = nested_indices(287, [10, 20, 40])
        self.assertEqual([len(groups[n]) for n in (10, 20, 40)], [10, 20, 40])
        self.assertLessEqual(set(groups[10]), set(groups[20]))
        self.assertLessEqual(set(groups[20]), set(groups[40]))
        for indices in groups.values():
            self.assertEqual(indices, sorted(set(indices)))
            self.assertEqual((indices[0], indices[-1]), (0, 286))

    def test_insufficient_frames_is_an_error(self):
        with self.assertRaises(ValueError):
            nested_indices(12, [10, 20, 40])

    def test_time_matching_rejects_far_samples(self):
        rgb = [(1.0, 'rgb/a.png'), (1.1, 'rgb/b.png'), (1.2, 'rgb/c.png')]
        depth = [(1.011, 'depth/d.png'), (1.08, 'depth/e.png'), (1.25, 'depth/f.png')]
        pairs = associate_timestamps(rgb, depth, 0.02000001)
        self.assertEqual(len(pairs), 2)
        self.assertAlmostEqual(pairs[1]['time_difference'], .02)
        self.assertEqual(pairs[1]['depth_path'], 'depth/e.png')

    def test_preparation_fixes_calibration_before_model_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'tum'
            root.mkdir()
            (root / 'rgb').mkdir()
            (root / 'depth').mkdir()
            rgb_lines = []
            depth_lines = []
            for i in range(100):
                timestamp = 100.0 + i / 10
                rgb_rel = f'rgb/{timestamp:.6f}.png'
                depth_rel = f'depth/{timestamp + .005:.6f}.png'
                (root / rgb_rel).touch()
                (root / depth_rel).touch()
                rgb_lines.append(f'{timestamp:.6f} {rgb_rel}\n')
                depth_lines.append(f'{timestamp+.005:.6f} {depth_rel}\n')
            (root / 'rgb.txt').write_text(''.join(rgb_lines))
            (root / 'depth.txt').write_text(''.join(depth_lines))
            output = Path(tmp) / 'manifests'
            protocol = prepare_dataset(root, output, start_offset=0, duration=9.9)
            with (output / 'manifest_10.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([i for i, r in enumerate(rows) if r['role']=='calibration'], [0,4,9])
            self.assertEqual(sum(r['role']=='evaluation' for r in rows), 7)
            self.assertEqual(protocol['calibration_frame_ids'], [rows[i]['frame_id'] for i in [0,4,9]])
            self.assertTrue(all(Path(r['rgb_path']).is_absolute() for r in rows))
            self.assertEqual(len(protocol['evaluation_frame_ids']), 7)


if __name__ == '__main__':
    unittest.main()
