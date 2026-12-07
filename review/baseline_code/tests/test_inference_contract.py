"""CPU-only checks for exported prediction identity, shapes, and overwrite safety."""
import csv
import tempfile
import unittest
from pathlib import Path

from run_vggt import (
    build_preprocessing_metadata,
    read_manifest,
    read_official_revision,
    validate_prediction_contract,
    write_npz_atomic,
)

import numpy as np


class InferenceContractTests(unittest.TestCase):
    def make_manifest(self, root: Path, ids: list[str]) -> Path:
        path = root / 'manifest.csv'
        fields = ['frame_id', 'rgb_timestamp', 'depth_timestamp', 'rgb_path',
                  'depth_path', 'time_difference', 'role']
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, frame_id in enumerate(ids):
                (root / f'{frame_id}.png').touch()
                writer.writerow(dict(frame_id=frame_id, rgb_timestamp=index + 1.25,
                                     depth_timestamp=index + 1.26,
                                     rgb_path=f'{frame_id}.png', depth_path='',
                                     time_difference=.01, role='evaluation'))
        return path

    def test_manifest_preserves_rows_and_resolves_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = read_manifest(self.make_manifest(root, ['z', 'a', 'm']))
            self.assertEqual([row['frame_id'] for row in rows], ['z', 'a', 'm'])
            self.assertEqual(rows[0]['rgb_path'], str(root / 'z.png'))
            self.assertEqual(rows[0]['rgb_timestamp'], 1.25)

    def test_duplicate_frame_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                read_manifest(self.make_manifest(Path(directory), ['a', 'a']))

    def test_tum_crop_geometry_comes_from_actual_dimensions(self):
        metadata = build_preprocessing_metadata([(640, 480), (640, 480)], (2, 3, 392, 518))
        self.assertEqual(metadata['original_width'], 640)
        self.assertEqual(metadata['original_height'], 480)
        self.assertEqual(metadata['input_width'], 518)
        self.assertEqual(metadata['input_height'], 392)
        self.assertEqual(metadata['transforms'][0]['crop_top'], 0)
        self.assertEqual(metadata['transforms'][0]['resized_height'], 392)
        with self.assertRaisesRegex(ValueError, 'shape'):
            build_preprocessing_metadata([(640, 480)], (1, 3, 518, 518))

    def test_archive_revision_uses_explicit_pin_not_parent_git(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor = root / 'vendor'
            vendor.mkdir()
            pin = root / 'source_commit.txt'
            pin.write_text('a' * 40 + '\n')
            self.assertEqual(read_official_revision(vendor, pin), 'a' * 40)
            pin.write_text('invalid')
            with self.assertRaisesRegex(ValueError, 'revision'):
                read_official_revision(vendor, pin)

    @staticmethod
    def predictions(count=1):
        h, w = 2, 3
        return dict(depth=np.ones((count, h, w, 1), np.float32),
                    depth_conf=np.ones((count, h, w), np.float32),
                    world_points=np.ones((count, h, w, 3), np.float32),
                    world_points_conf=np.ones((count, h, w), np.float32),
                    world_points_from_depth=np.ones((count, h, w, 3), np.float32),
                    extrinsic=np.zeros((count, 3, 4), np.float32),
                    intrinsic=np.zeros((count, 3, 3), np.float32),
                    images=np.ones((count, 3, h, w), np.float32),
                    frame_ids=np.asarray([f'id{i}' for i in range(count)]))

    def test_single_frame_axis_survives_and_safe_npz_loads(self):
        payload = self.predictions()
        validate_prediction_contract(payload, ['id0'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.npz'
            write_npz_atomic(path, payload)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved['depth'].shape, (1, 2, 3, 1))
                self.assertEqual(saved['frame_ids'].tolist(), ['id0'])
            with self.assertRaises(FileExistsError):
                write_npz_atomic(path, payload)

    def test_identity_and_shape_mismatch_are_rejected(self):
        payload = self.predictions(2)
        with self.assertRaisesRegex(ValueError, 'frame_ids'):
            validate_prediction_contract(payload, ['id1', 'id0'])
        payload['extrinsic'] = np.zeros((2, 4, 4), np.float32)
        with self.assertRaisesRegex(ValueError, 'extrinsic'):
            validate_prediction_contract(payload, ['id0', 'id1'])


if __name__ == '__main__':
    unittest.main()
