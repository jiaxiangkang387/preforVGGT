"""Read the packaged manifests, images, timings and review arrays, without inference."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from verify_trajectory_inputs import rows, sha256, check_manifest, check_extrinsics

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
root = a.root.resolve()
report = {'passed': True, 'runs': [], 'actor': 'Codex automated readback; not recipient signature'}
tum_manifests = {}
for name, n in [('e0', 4), ('tum_10', 10), ('tum_20', 20), ('tum_40', 40), ('eth3d_courtyard_n38_run01', 38)]:
    run = root / 'outputs' / name
    manifest = rows(run / 'manifest.csv')
    frozen = root / 'manifests' / ('manifest_eth3d_courtyard.csv' if n == 38 else 'manifest_' + ('e0' if n == 4 else str(n)) + '.csv')
    frozen_rows = rows(frozen)
    exact_manifest = manifest == frozen_rows
    if n == 38:
        assert len(manifest) == len(frozen_rows) == 38
        for actual, original in zip(manifest, frozen_rows):
            for key in ('frame_id', 'rgb_path', 'depth_path', 'role'):
                assert actual[key] == original[key], (name, key)
            assert float(actual['rgb_timestamp']) == float(original['rgb_timestamp'])
            for key in ('depth_timestamp', 'time_difference'):
                assert original[key] == '' and actual[key].lower() in ('', 'nan'), (name, key)
    else:
        assert exact_manifest, (name, 'frozen/actual manifest differs')
    conf = json.loads((run / 'config.json').read_text())
    shape = conf['input_shape']
    h, w = shape[-2:]
    expected = {'frame_ids': [n], 'rgb_timestamps': [n], 'image_paths': [n], 'extrinsic': [n, 3, 4],
                'intrinsic': [n, 3, 3], 'depth': [n, h, w, 1], 'depth_conf': [n, h, w],
                'images': [n, 3, h, w], 'world_points': [n, h, w, 3],
                'world_points_conf': [n, h, w], 'world_points_from_depth': [n, h, w, 3]}
    with np.load(run / 'predictions.npz', allow_pickle=False) as z:
        assert set(z.files) == set(expected)
        details = {}
        for key, dims in expected.items():
            x = z[key]
            assert list(x.shape) == dims, (name, key, x.shape)
            details[key] = {'shape': list(x.shape), 'dtype': str(x.dtype)}
        check_manifest(z['frame_ids'], z['rgb_timestamps'], manifest)
        assert z['image_paths'].tolist() == [r['rgb_path'] for r in manifest]
        _, rotations = check_extrinsics(z['extrinsic'])
        if n == 38:
            assert np.array_equal(z['rgb_timestamps'], np.arange(38))
    perf = rows(run / 'performance.csv')
    perf_json = json.loads((run / 'performance.json').read_text())
    summary = perf_json['summary']
    assert len(perf) == conf['repeats'] == summary['repeats']
    if n in (10, 20, 40):
        assert len(perf) == 3
    for csv_row, json_row in zip(perf, perf_json['repetitions']):
        for key, value in csv_row.items():
            assert float(value) == float(json_row[key]), (name, key)
    assert abs(np.median([float(r['forward_seconds']) for r in perf]) - summary['median_forward_seconds']) < 1e-12
    for category in ('allocated', 'reserved'):
        actual = max(int(r[f'peak_{category}_bytes']) for r in perf) / 2**30
        assert abs(actual - summary[f'max_peak_{category}_gib']) < 1e-12
    if n != 38:
        tum_manifests[n] = {r['frame_id']: r for r in manifest}
    report['runs'].append({'run': name, 'frame_count': n, 'frozen_manifest_exact': exact_manifest,
                           'manifest_note': 'Courtyard serializes indices as 0.0 etc and missing depth/time fields as nan; values and order agree' if n == 38 else 'byte-valued CSV rows agree',
                           'array_contracts': details, 'rotation_max_error': rotations['max_orthogonality_error'],
                           'performance_csv_json_match': True, 'measured_repeats': len(perf), 'performance': summary})

assert set(tum_manifests[10]) <= set(tum_manifests[20]) <= set(tum_manifests[40])
assert set(tum_manifests[4]) <= set(tum_manifests[40])
for n in (10, 20):
    assert list(tum_manifests[n])[0] == list(tum_manifests[40])[0]
    assert list(tum_manifests[n])[-1] == list(tum_manifests[40])[-1]
    for fid, row in tum_manifests[n].items():
        assert row == tum_manifests[40][fid], (n, fid, 'role/association mismatch')
roles = [row['role'] for row in tum_manifests[10].values()]
assert [i + 1 for i, role in enumerate(roles) if role == 'calibration'] == [1, 5, 10], roles
assert roles.count('evaluation') == 7
data = root / 'data/rgbd_dataset_freiburg1_desk'
source_indexes = {}
for kind in ('rgb', 'depth'):
    source_indexes[kind] = {line.split()[1]: float(line.split()[0]) for line in (data / f'{kind}.txt').read_text().splitlines()
                            if line.strip() and not line.startswith('#')}
depth_pixels_zero = []
for row in tum_manifests[40].values():
    for kind in ('rgb', 'depth'):
        relative = f'{kind}/' + Path(row[f'{kind}_path']).name
        assert relative in source_indexes[kind]
        assert abs(source_indexes[kind][relative] - float(row[f'{kind}_timestamp'])) <= 1e-6
        with Image.open(data / relative) as im:
            im.load()
            assert im.size == (640, 480)
            if kind == 'depth':
                array = np.array(im)
                assert array.dtype == np.uint16, (relative, array.dtype)
                depth_pixels_zero.append(int(np.count_nonzero(array == 0)))
    assert abs(float(row['rgb_timestamp']) - float(row['depth_timestamp'])) <= .020
report['tum_inputs'] = {'rgb_count': 40, 'uint16_depth_count': 40, 'original_size': [640, 480],
                        'zero_depth_counts': depth_pixels_zero, 'nested_frames_and_common_roles': True,
                        'e0_subset_of_40': True, 'calibration_positions_one_based': [1, 5, 10], 'evaluation_frames': 7}

inventory = rows(root / 'data/eth3d/courtyard/image_inventory.csv')
order = rows(root / 'manifests/input_order.csv')
assert len(inventory) == len(order) == 38
for i, (item, selected) in enumerate(zip(inventory, order)):
    assert item['official_relative_path'] == selected['official_relative_path']
    assert selected['input_index'] == str(i)
    assert Path(item['file_name']).stem == selected['frame_id']
    path = root / 'data/eth3d' / item['official_relative_path']
    assert sha256(path) == item['sha256'] == selected['file_sha256']
    assert path.stat().st_size == int(item['bytes'])
    with Image.open(path) as image:
        image.load()
        assert image.size == (int(item['width']), int(item['height']))
report['courtyard_inputs'] = {'source_images': 38, 'actual_inputs': 38, 'decoded_and_hashed': 38,
                             'no_subset': True, 'timestamp_field_is_index': True}

legacy = root / 'revisions/v2_20261207/alignment_real_run01/legacy_opencv_nearest'
old = rows(root / 'outputs/depth_evaluation/per_frame_metrics.csv')
new = rows(legacy / 'per_frame_metrics.csv')
assert len(old) == len(new) == 21
max_differences = {}
for before, after in zip(old, new):
    assert (before['run'], before['frame_id']) == (after['run'], after['frame_id'])
    for key in ('evaluation_index', 'pixels', 'rmse_m', 'absrel_percent', 'diagnostic_scale'):
        diff = abs(float(before[key]) - float(after[key]))
        assert diff <= 1e-10, (key, diff)
        max_differences[key] = max(diff, max_differences.get(key, 0))
report['original_per_frame_comparison'] = {'rows': 21, 'max_absolute_differences': max_differences,
                                          'tolerance': 1e-10, 'units': 'each metric retains its original units'}
for mode in ('legacy_opencv_nearest', 'pil_nearest', 'opencv_nearest_exact'):
    folder = legacy.parent / mode
    assert len(rows(folder / 'depth_metrics.csv')) == 3
    assert len(rows(folder / 'per_frame_metrics.csv')) == 21
    json.loads((folder / 'depth_metrics.json').read_text())
    with np.load(folder / 'inspection.npz', allow_pickle=False) as z:
        for key in z.files:
            _ = z[key]
fixed = root / 'revisions/v2_20261207/review_real'
assert len(rows(fixed / 'sensitivity_all.csv')) == 18
assert len(rows(fixed / 'sensitivity_per_frame.csv')) == 126
with np.load(fixed / 'fixed_support.npz', allow_pickle=False) as z:
    mask = z['mask']
    assert mask[[0, 4, 9]].sum() == 456618
    assert mask[[1, 2, 3, 5, 6, 7, 8]].sum() == 987027
report['sampling_branches'] = {'branch_run_rows': 9, 'per_frame_rows': 63,
                               'both_support_rows': 18, 'both_support_per_frame_rows': 126,
                               'fixed_calibration_pixels': 456618, 'fixed_evaluation_pixels': 987027}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({'passed': True, 'runs': 5, 'tum_pairs': 40, 'courtyard_images': 38, 'sampling_rows': 18}))
