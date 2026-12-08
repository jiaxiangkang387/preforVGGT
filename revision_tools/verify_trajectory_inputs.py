"""Verify frozen TUM camera inputs and export exact small copies; never fit ATE."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_extrinsics(extrinsic):
    """Reject reflections and invalid rotations, return world-space centers."""
    e = np.asarray(extrinsic, dtype=np.float64)
    if e.ndim != 3 or e.shape[1:] != (3, 4) or not len(e) or not np.isfinite(e).all():
        raise ValueError('Expected nonempty finite [S,3,4] world-to-camera extrinsics')
    r = e[:, :, :3]
    ortho = np.max(np.abs(r.transpose(0, 2, 1) @ r - np.eye(3)), axis=(1, 2))
    det = np.linalg.det(r)
    if np.any(ortho > 1e-4) or np.any(np.abs(det - 1) > 1e-4):
        raise ValueError('Extrinsics are not proper orthogonal rotations')
    centers = -np.einsum('nij,nj->ni', r.transpose(0, 2, 1), e[:, :, 3])
    return centers, {'max_orthogonality_error': float(ortho.max()),
                     'max_determinant_error': float(np.abs(det - 1).max()),
                     'orthogonality_per_frame': ortho.tolist(), 'determinants': det.tolist(),
                     'tolerance': 1e-4}


def associate_times(predicted, reference, threshold):
    """Greedily accept globally nearest candidates, with no reused timestamps."""
    a, b = np.asarray(predicted, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    for x in (a, b):
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or len(np.unique(x)) != len(x):
            raise ValueError('Timestamps must be finite, nonempty and unique')
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Threshold must be finite and nonnegative')
    diff = np.abs(a[:, None] - b[None, :])
    ii, jj = np.where(diff <= threshold)
    candidates = sorted((float(diff[i, j]), int(i), int(j)) for i, j in zip(ii, jj))
    used_a, used_b, matches = set(), set(), []
    for distance, i, j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append((i, j, distance))
    return sorted(matches)


def check_manifest(frame_ids, timestamps, rows):
    if frame_ids.tolist() != [r['frame_id'] for r in rows]:
        raise ValueError('Frame strings/order differ from manifest')
    other = np.array([r['rgb_timestamp'] for r in rows], dtype=np.float64)
    error = np.abs(timestamps - other)
    if not np.isfinite(other).all() or np.any(error > 1e-6):
        raise ValueError('RGB timestamp differs by more than 1 microsecond')
    return float(error.max())


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    # Fresh output protects published historical evidence from accidental overwrite.
    out.mkdir(parents=True, exist_ok=False)
    run = root / 'outputs/tum_40'
    source = run / 'predictions.npz'
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    with np.load(source, allow_pickle=False) as archive:
        pose = {key: archive[key] for key in ('extrinsic', 'frame_ids', 'rgb_timestamps')}
        intr = archive['intrinsic']
    ids, stamps, ext = pose['frame_ids'], pose['rgb_timestamps'], pose['extrinsic']
    if ids.shape != (40,) or ids.dtype.kind != 'U' or len(set(ids)) != 40:
        raise ValueError('Expected 40 unique Unicode IDs')
    if stamps.dtype != np.float64 or stamps.shape != (40,):
        raise ValueError('Expected float64 RGB timestamps, shape [40]')
    centers, rotations = check_extrinsics(ext)
    if ext.shape != (40, 3, 4) or intr.shape != (40, 3, 3) or not np.isfinite(intr).all():
        raise ValueError('Unexpected camera dimensions or nonfinite intrinsics')
    manifests = [run / 'manifest.csv', root / 'manifests/manifest_40.csv']
    manifest_errors = {str(p.relative_to(root)): check_manifest(ids, stamps, rows(p)) for p in manifests}
    if config['frame_ids'] != ids.tolist() or config['input_shape'] != [40, 3, 392, 518]:
        raise ValueError('Configuration does not identify this frozen 40-frame run')
    gt_path = root / 'data/rgbd_dataset_freiburg1_desk/groundtruth.txt'
    gt = np.loadtxt(gt_path)
    if gt.shape != (2335, 8) or not np.isfinite(gt).all():
        raise ValueError('Unexpected official GT trajectory format')
    expected_gt_hash = '48c4fa61f5d78310ea579f404d31d296738c4210c19c2bdac4a5cdf6bff50831'
    if sha256(gt_path) != expected_gt_hash:
        raise ValueError('GT bytes differ from the frozen official reference; review before mixing')
    pairs = associate_times(stamps, gt[:, 0], .020)
    paired = {i for i, j, d in pairs}
    association = [{'input_index': i, 'frame_id': str(ids[i]),
                    'rgb_timestamp': format(stamps[i], '.6f'), 'gt_index': j,
                    'gt_timestamp': format(gt[j, 0], '.6f'), 'difference_ms': d * 1000}
                   for i, j, d in pairs]
    if len(pairs) != 40:
        raise ValueError(f'Only {len(pairs)}/40 GT associations; preserve the cause before proceeding')
    write_csv(out / 'association_40.csv', association)
    camera_rows = [{'input_index': i, 'frame_id': str(fid),
                    'rgb_timestamp': format(stamps[i], '.6f'),
                    'center_x': c[0], 'center_y': c[1], 'center_z': c[2],
                    'R_transpose_R_max_error': rotations['orthogonality_per_frame'][i],
                    'det_R': rotations['determinants'][i]}
                   for i, (fid, c) in enumerate(zip(ids, centers))]
    write_csv(out / 'camera_centers_and_rotation_checks.csv', camera_rows)
    np.savez_compressed(out / 'tum_40_pose_only.npz', **pose)
    np.savez_compressed(out / 'tum_40_camera_only.npz', **pose, intrinsic=intr,
                        input_width=np.int32(518), input_height=np.int32(392))
    exact_checks = {}
    for filename in ('tum_40_pose_only.npz', 'tum_40_camera_only.npz'):
        with np.load(out / filename, allow_pickle=False) as small:
            expected = {**pose, **({'intrinsic': intr} if 'camera' in filename else {})}
            for key, value in expected.items():
                same = (small[key].dtype == value.dtype and small[key].shape == value.shape
                        and np.array_equal(small[key], value))
                if not same:
                    raise ValueError(f'Lossy derivative: {filename}:{key}')
                exact_checks[f'{filename}:{key}'] = {'exact': True, 'dtype': str(value.dtype),
                                                    'shape': list(value.shape)}
    for source_path, name in ((gt_path, 'groundtruth.txt'), (run / 'config.json', 'config.json'),
                               (manifests[0], 'manifest.csv'), (manifests[1], 'manifest_40.csv'),
                               (run / 'display_config.json', 'display_config.json'),
                               (run / 'reconstruction.glb', 'reconstruction.glb')):
        shutil.copy2(source_path, out / name)
    sources = [source, *manifests, run / 'config.json', gt_path, run / 'reconstruction.glb',
               run / 'display_config.json']
    identity = {str(p.relative_to(root)): {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in sources}
    report = {'passed': True, 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'run_id': 'tum_40', 'source_files': identity, 'frames': 40,
              'source_wrapper_commit': config['wrapper_commit'], 'official_commit': config['official_commit'],
              'weight_sha256': config['checkpoint_sha256'], 'model': config['model'],
              'input_shape': config['input_shape'], 'manifest_max_timestamp_errors_s': manifest_errors,
              'rotation_check': rotations, 'groundtruth_rows': len(gt),
              'groundtruth_time_range': [float(gt[0, 0]), float(gt[-1, 0])],
              'association': {'rule': 'all candidates <=20 ms, sorted by absolute distance; greedy one-to-one; output in input order',
                              'threshold_s': .020, 'matched': len(pairs),
                              'max_difference_ms': max(d for i, j, d in pairs) * 1000,
                              'median_difference_ms': float(np.median([d for i, j, d in pairs])) * 1000,
                              'unmatched_ids': [str(ids[i]) for i in range(40) if i not in paired]},
              'small_copy_checks': exact_checks,
              'small_copies': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)}
                               for p in out.glob('*.npz')},
              'camera_convention': 'OpenCV world-to-camera, Xc=R Xw+t, C=-R.T t; right/down/forward',
              'scale_state': 'original model scale; no depth calibration or trajectory Sim(3) applied',
              'ate': 'not computed; reserved for role 4',
              'environment': {'python': platform.python_version(), 'numpy': np.__version__},
              'verifier_sha256': sha256(Path(__file__)), 'command_argv': sys.argv}
    (out / 'trajectory_input_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'passed': True, 'matched': len(pairs), 'rotation': rotations['max_orthogonality_error'],
                      'max_difference_ms': report['association']['max_difference_ms'],
                      'median_difference_ms': report['association']['median_difference_ms']}, indent=2))


if __name__ == '__main__':
    main()
