"""Evaluate TUM depth using held-out frames and one scale per VGGT inference run.

The three calibration frames are fixed by the manifest. Per-frame diagnostic
scales never modify the primary depth predictions or error metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class DepthRun:
    """One saved inference run and its frame correspondence."""
    name: str
    path: Path
    rows: list[dict[str, str]]
    frame_ids: list[str]
    depth: np.ndarray
    config: dict[str, Any]


def _check_shapes(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> None:
    if pred.shape != gt.shape or mask.shape != gt.shape or pred.ndim != 3:
        raise ValueError(f'Expected equal [frames,height,width] arrays: {pred.shape}, {gt.shape}, {mask.shape}')
    if mask.dtype != np.bool_:
        raise ValueError('Evaluation mask must be boolean')


def fit_global_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """Least-squares positive scale on calibration pixels only."""
    _check_shapes(pred, gt, mask)
    if not np.any(mask):
        raise ValueError('No valid calibration pixels')
    if np.any(np.sum(mask, axis=(1, 2)) == 0):
        raise ValueError('A designated calibration frame has no valid pixels')
    p = np.asarray(pred[mask], dtype=np.float64)
    reference = np.asarray(gt[mask], dtype=np.float64)
    if not np.all(np.isfinite(p) & (p > 0) & np.isfinite(reference) & (reference > 0)):
        raise ValueError('Calibration mask includes nonpositive/nonfinite depths')
    denominator = float(np.dot(p, p))
    if denominator <= 0:
        raise ValueError('Degenerate scale denominator')
    scale = float(np.dot(p, reference) / denominator)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid fitted scale')
    return scale


def shared_valid_masks(
    gt: np.ndarray, predictions: list[np.ndarray]
) -> tuple[np.ndarray, list[float]]:
    """Return identical comparison pixels and each run's unfiltered validity.

    The denominator for validity is the common reference-valid region, not the
    more favorable intersection remaining after invalid predictions are removed.
    """
    if gt.ndim != 3 or not predictions:
        raise ValueError('Need [S,H,W] reference and at least one prediction')
    reference_valid = np.isfinite(gt) & (gt > 0)
    denominator = int(reference_valid.sum())
    if denominator == 0:
        raise ValueError('No positive finite reference depths')
    mask = reference_valid.copy()
    fractions = []
    for pred in predictions:
        if pred.shape != gt.shape:
            raise ValueError('Prediction/reference shape mismatch')
        valid = np.isfinite(pred) & (pred > 0)
        fractions.append(float((reference_valid & valid).sum() / denominator))
        mask &= valid
    return mask, fractions


def compute_metrics(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, scale: float
) -> tuple[dict[str, float | int], list[dict[str, float | int]]]:
    """Compute micro-averaged errors and population CV over per-frame median scales."""
    _check_shapes(pred, gt, mask)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Global scale must be finite and positive')
    per_frame = []
    sum_sq = 0.0
    sum_absrel = 0.0
    total = 0
    diagnostic_scales = []
    for index in range(len(gt)):
        current = mask[index]
        count = int(current.sum())
        if count == 0:
            raise ValueError(f'No shared valid evaluation pixels in frame {index}')
        p = np.asarray(pred[index][current], dtype=np.float64)
        reference = np.asarray(gt[index][current], dtype=np.float64)
        if not np.all(np.isfinite(p) & (p>0) & np.isfinite(reference) & (reference>0)):
            raise ValueError('Metric mask includes invalid depths')
        error = scale*p-reference
        squared = float(np.dot(error, error))
        relative = float(np.sum(np.abs(error)/reference))
        diagnostic = float(np.median(reference/p))
        sum_sq += squared
        sum_absrel += relative
        total += count
        diagnostic_scales.append(diagnostic)
        per_frame.append({'evaluation_index': index, 'pixels': count,
                          'rmse_m': float(np.sqrt(squared/count)),
                          'absrel_percent': relative/count*100,
                          'diagnostic_scale': diagnostic})
    mean_scale = float(np.mean(diagnostic_scales))
    metrics = {'rmse_m': float(np.sqrt(sum_sq/total)),
               'absrel_percent': float(sum_absrel/total*100),
               'scale_cv_percent': float(np.std(diagnostic_scales, ddof=0)/mean_scale*100),
               'evaluation_pixels': total, 'evaluation_frames': len(gt),
               'diagnostic_scale_mean': mean_scale,
               'diagnostic_scale_std_population': float(np.std(diagnostic_scales, ddof=0))}
    return metrics, per_frame


def resize_reference(
    raw_depth: np.ndarray, width: int, height: int, preprocessing: dict[str, Any]
) -> np.ndarray:
    """Match the pinned TUM crop transform; reject unimplemented spatial transforms.

    For 640x480 RGB, the pinned VGGT crop loader resizes to 518x392 without
    spatial cropping. Nearest-neighbor reference resampling follows E-plan.
    """
    mode = preprocessing.get('mode', preprocessing.get('preprocess_mode'))
    if mode != 'crop':
        raise ValueError(f'This protocol implements crop mode only, got {mode!r}')
    if raw_depth.shape != (480, 640) or (width, height) != (518, 392):
        raise ValueError(f'Unsupported spatial transform {raw_depth.shape} -> {(height,width)}; '
                         'implement and validate its resize/crop geometry explicitly')
    if raw_depth.dtype != np.uint16:
        raise ValueError(f'TUM reference must retain uint16 PNG units, got {raw_depth.dtype}')
    return cv2.resize(raw_depth, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float64)/5000.


def load_run(path: Path) -> DepthRun:
    """Load saved arrays and validate stable frame identities against the manifest."""
    path = path.expanduser().resolve()
    with (path / 'manifest.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({r['frame_id'] for r in rows}) != len(rows):
        raise ValueError(f'Empty or repeated frame IDs in {path}')
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    with np.load(path / 'predictions.npz', allow_pickle=False) as saved:
        depth = saved['depth'].copy()
        frame_ids = [str(value) for value in saved['frame_ids']]
        input_shape = saved['images'].shape if 'images' in saved.files else None
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3 or len(depth) != len(frame_ids):
        raise ValueError(f'Unexpected depth/frame shape in {path}: {depth.shape}')
    if len(set(frame_ids)) != len(frame_ids) or set(frame_ids) != {r['frame_id'] for r in rows}:
        raise ValueError(f'NPZ and manifest frame identities differ in {path}')
    if input_shape is not None and tuple(input_shape[-2:]) != tuple(depth.shape[-2:]):
        raise ValueError('Prediction and input image resolution differ')
    if 'preprocessing' not in config or config['preprocessing'].get('mode') != 'crop':
        raise ValueError('config.json must explicitly record preprocessing.mode=crop')
    preprocessing = config['preprocessing']
    for key, actual in [('input_width', depth.shape[2]), ('input_height', depth.shape[1])]:
        if key in preprocessing and preprocessing[key] != actual:
            raise ValueError(f'Config {key} disagrees with saved prediction shape')
    return DepthRun(path.name, path, rows, frame_ids, depth, config)


def _load_gt(rows: list[dict[str, str]], width: int, height: int,
             preprocessing: dict[str, Any]) -> np.ndarray:
    reference = []
    for row in rows:
        raw = cv2.imread(row['depth_path'], cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(row['depth_path'])
        rgb = cv2.imread(row['rgb_path'], cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape[:2] != raw.shape:
            raise ValueError(f'RGB/reference source geometry mismatch: {row["frame_id"]}')
        reference.append(resize_reference(raw, width, height, preprocessing))
    return np.stack(reference)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_runs(paths: list[Path], output_dir: Path) -> dict[str, Any]:
    """Evaluate all runs jointly using a fixed common calibration/evaluation split."""
    runs = [load_run(path) for path in paths]
    if len({run.name for run in runs}) != len(runs):
        raise ValueError('Run directory basenames must be unique')
    reference_rows = [r for r in runs[0].rows if r['role'] in ('calibration','evaluation')]
    calibration = [r['frame_id'] for r in reference_rows if r['role']=='calibration']
    evaluation = [r['frame_id'] for r in reference_rows if r['role']=='evaluation']
    if len(calibration) != 3 or len(evaluation) != 7:
        raise ValueError('Formal E protocol requires 3 calibration and 7 evaluation frames')
    reference_ids = [row['frame_id'] for row in reference_rows]
    role_map = {row['frame_id']: row['role'] for row in reference_rows}
    for run in runs:
        shared_rows = {r['frame_id']:r for r in run.rows if r['role']!='context'}
        if {key:r['role'] for key,r in shared_rows.items()} != role_map:
            raise ValueError(f'Calibration/evaluation frame sets differ in {run.name}')
        for row in reference_rows:
            current = shared_rows[row['frame_id']]
            for field in ('rgb_path','depth_path','rgb_timestamp','depth_timestamp'):
                if current[field] != row[field]:
                    raise ValueError(f'Frame metadata differs for {row["frame_id"]}: {field}')
    height, width = runs[0].depth.shape[1:]
    gt = _load_gt(reference_rows, width, height, runs[0].config['preprocessing'])
    predictions = []
    for run in runs:
        if run.depth.shape[1:] != (height,width):
            raise ValueError('All runs must have the same input/depth resolution')
        indices = {frame:i for i,frame in enumerate(run.frame_ids)}
        predictions.append(run.depth[[indices[frame] for frame in reference_ids]])
    cal_indices = [reference_ids.index(frame) for frame in calibration]
    eval_indices = [reference_ids.index(frame) for frame in evaluation]
    shared_mask, _ = shared_valid_masks(gt, predictions)
    cal_mask = shared_mask[cal_indices]
    eval_mask = shared_mask[eval_indices]
    gt_cal = gt[cal_indices]
    gt_eval = gt[eval_indices]
    _, validity = shared_valid_masks(gt_eval, [p[eval_indices] for p in predictions])
    gt_valid_pixels = int((np.isfinite(gt_eval) & (gt_eval>0)).sum())
    all_metrics = []
    all_frames = []
    inspection = {'frame_ids': np.array(evaluation),
                  'rgb_paths': np.array([reference_rows[i]['rgb_path'] for i in eval_indices]),
                  'gt_depth_m': gt_eval.astype(np.float32), 'shared_mask': eval_mask,
                  'run_names': np.array([run.name for run in runs])}
    for run_index, (run, pred) in enumerate(zip(runs, predictions)):
        scale = fit_global_scale(pred[cal_indices], gt_cal, cal_mask)
        metrics, frames = compute_metrics(pred[eval_indices], gt_eval, eval_mask, scale)
        result = {'run':run.name, 'input_frames':len(run.frame_ids), 'global_scale':scale,
                  **metrics, 'prediction_valid_percent':validity[run_index]*100,
                  'shared_eval_coverage_percent':float(eval_mask.sum()/gt_valid_pixels*100),
                  'reference_valid_pixels':gt_valid_pixels,
                  'calibration_pixels':int(cal_mask.sum())}
        all_metrics.append(result)
        for i, frame in enumerate(frames):
            all_frames.append({'run':run.name, 'frame_id':evaluation[i], **frame})
        inspection[f'pred_depth_raw_{run_index}'] = pred[eval_indices].astype(np.float32)
        inspection[f'pred_depth_aligned_{run_index}'] = (pred[eval_indices]*scale).astype(np.float32)
    report = {
        'protocol': 'E fixed 3-frame LS calibration / 7-frame held-out depth evaluation',
        'calibration_frame_ids':calibration, 'evaluation_frame_ids':evaluation,
        'input_shape_hw':[height,width], 'units':'metres',
        'reference_depth_scale_divisor':5000,
        'mask':'GT finite >0 intersect finite >0 prediction in every compared run; no confidence threshold',
        'rmse_aggregation':'micro: sqrt(sum squared errors / all shared valid evaluation pixels)',
        'absrel_aggregation':'micro: mean(abs(error)/GT) * 100 percent',
        'scale_cv':'population std / mean of 7 per-frame median(GT/raw_prediction) * 100',
        'scale_fit':'least squares on the three calibration frames using the shared valid mask',
        'metric_scope':'scale-aligned depth; does not establish native metric scale or complete 3D consistency',
        'results':all_metrics,
        'sources':[{'run':run.name, 'path':str(run.path),
                    'manifest_sha256':hashlib.sha256((run.path/'manifest.csv').read_bytes()).hexdigest(),
                    'config':run.config} for run in runs],
    }
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ['depth_metrics.csv','per_frame_metrics.csv','depth_metrics.json','inspection.npz']
    if any((output_dir/name).exists() for name in names):
        raise FileExistsError('Choose a fresh evaluation output directory; preserve previous results')
    _write_csv(output_dir/'depth_metrics.csv', all_metrics)
    _write_csv(output_dir/'per_frame_metrics.csv', all_frames)
    (output_dir/'depth_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(output_dir/'inspection.npz', **inspection)
    return report


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_runs(args.runs, args.output_dir)
    print(json.dumps(report['results'], indent=2))


if __name__ == '__main__':
    main()
