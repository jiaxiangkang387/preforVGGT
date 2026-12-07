"""Reproduce official VGGT inference with auditable frame identities and timing.

The caller selects one authorized GPU via CUDA_VISIBLE_DEVICES. This script uses
only cuda:0. Ground-truth depths and poses are never passed to the network.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
from typing import TextIO
from typing import Any

import numpy as np


class Tee:
    """Mirror progress and errors into an immutable per-run log."""
    def __init__(self, original: TextIO, log: TextIO) -> None:
        self.original, self.log = original, log

    def write(self, text: str) -> int:
        self.original.write(text)
        self.log.write(text)
        return len(text)

    def flush(self) -> None:
        self.original.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return False


MANIFEST_FIELDS = (
    'frame_id', 'rgb_timestamp', 'depth_timestamp', 'rgb_path',
    'depth_path', 'time_difference', 'role',
)


def read_manifest(path: Path) -> list[dict[str, Any]]:
    """Read ordered image identities without sorting them by path or timestamp."""
    path = path.resolve()
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        missing = set(MANIFEST_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'Manifest missing fields: {sorted(missing)}')
        rows = list(reader)
    if not rows:
        raise ValueError('Manifest is empty')
    seen: set[str] = set()
    for row in rows:
        frame_id = row['frame_id']
        if not frame_id or frame_id in seen:
            raise ValueError(f'Empty or duplicate frame_id: {frame_id!r}')
        seen.add(frame_id)
        for field in ('rgb_timestamp', 'depth_timestamp', 'time_difference'):
            value = float(row[field]) if row[field] else float('nan')
            if field == 'rgb_timestamp' and not np.isfinite(value):
                raise ValueError(f'Nonfinite RGB timestamp: {frame_id}')
            row[field] = value
        for field in ('rgb_path', 'depth_path'):
            if row[field]:
                candidate = Path(row[field]).expanduser()
                row[field] = str((path.parent / candidate).resolve()
                                 if not candidate.is_absolute() else candidate.resolve())
        if not Path(row['rgb_path']).is_file():
            raise FileNotFoundError(row['rgb_path'])
    return rows


def build_preprocessing_metadata(
    original_sizes: list[tuple[int, int]], actual_shape: tuple[int, ...]
) -> dict[str, Any]:
    """Record and check geometry of the official default crop preprocessing.

    Dimensions are read from files and the actual model tensor. The transform
    trace additionally describes center crops and cross-image batch padding.
    """
    if len(actual_shape) != 4 or actual_shape[:2] != (len(original_sizes), 3):
        raise ValueError(f'Unexpected input tensor shape: {actual_shape}')
    transforms: list[dict[str, int]] = []
    for width, height in original_sizes:
        if width <= 0 or height <= 0:
            raise ValueError('Original image dimensions must be positive')
        resized_height = round(height * (518 / width) / 14) * 14
        if resized_height <= 0:
            raise ValueError('Image aspect ratio is too extreme')
        transforms.append(dict(original_width=width, original_height=height,
                               resized_width=518, resized_height=resized_height,
                               crop_top=max(0, (resized_height - 518) // 2),
                               crop_height=min(resized_height, 518)))
    expected_height = max(item['crop_height'] for item in transforms)
    if tuple(actual_shape[-2:]) != (expected_height, 518):
        raise ValueError(f'Actual input shape {actual_shape} differs from official crop trace')
    for transform in transforms:
        delta = expected_height - transform['crop_height']
        transform['pad_top'] = delta // 2
        transform['pad_bottom'] = delta - delta // 2
        transform['pad_left'] = transform['pad_right'] = 0
    uniform = len(set(original_sizes)) == 1
    return dict(mode='crop', source='official vggt.utils.load_fn.load_and_preprocess_images',
                original_width=original_sizes[0][0] if uniform else None,
                original_height=original_sizes[0][1] if uniform else None,
                input_width=int(actual_shape[-1]), input_height=int(actual_shape[-2]),
                rgb_interpolation='PIL BICUBIC', transforms=transforms)


def validate_prediction_contract(
    payload: dict[str, np.ndarray], expected_frame_ids: list[str]
) -> None:
    """Reject mismatched frame identity, missing fields, or ambiguous tensor axes."""
    count = len(expected_frame_ids)
    if 'frame_ids' not in payload or payload['frame_ids'].tolist() != expected_frame_ids:
        raise ValueError('frame_ids do not match the ordered manifest')
    if payload['frame_ids'].dtype.kind not in 'US':
        raise ValueError('frame_ids must be safe Unicode or byte strings')
    depth = payload.get('depth')
    if depth is None or depth.ndim != 4 or depth.shape[0] != count or depth.shape[-1] != 1:
        raise ValueError('depth must have shape [S,H,W,1], including S=1')
    height, width = depth.shape[1:3]
    expected = dict(depth_conf=(count, height, width),
                    world_points=(count, height, width, 3),
                    world_points_conf=(count, height, width),
                    world_points_from_depth=(count, height, width, 3),
                    extrinsic=(count, 3, 4), intrinsic=(count, 3, 3),
                    images=(count, 3, height, width))
    for name, shape in expected.items():
        if name not in payload or payload[name].shape != shape:
            raise ValueError(f'{name} must have shape {shape}')
        if payload[name].dtype != np.float32:
            raise ValueError(f'{name} must be float32')
    if depth.dtype != np.float32:
        raise ValueError('depth must be float32')
    # Invalid depth predictions are retained for the evaluator to count, not
    # silently filtered. Invalid camera matrices cannot form useful geometry.
    for name in ('extrinsic', 'intrinsic'):
        if not np.isfinite(payload[name]).all():
            raise ValueError(f'{name} contains nonfinite values')


def write_npz_atomic(path: Path, payload: dict[str, np.ndarray]) -> None:
    """Write a new compressed archive and never intentionally overwrite results."""
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('xb') as handle:
        np.savez_compressed(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    if path.exists():
        raise FileExistsError(path)
    temporary.rename(path)


def write_json_atomic(path: Path, value: Any) -> None:
    """Write UTF-8 JSON once, keeping partial files distinguishable on failure."""
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.rename(path)


def sha256_file(path: Path) -> str:
    """Hash a local checkpoint without loading its bytes into RAM."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(arguments: list[str]) -> str:
    """Return optional non-sensitive provenance without failing an experiment."""
    try:
        return subprocess.check_output(arguments, text=True, stderr=subprocess.DEVNULL,
                                       timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return 'unavailable'


def read_official_revision(repo: Path, pin_file: Path) -> str:
    """Read vendor Git identity, or a codeload archive pin, never parent Git HEAD."""
    if (repo / '.git').exists():
        revision = command_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'])
    elif pin_file.is_file():
        revision = pin_file.read_text(encoding='utf-8').strip()
    else:
        raise ValueError('Official source revision is missing; provide an archive commit pin')
    if not re.fullmatch(r'[0-9a-fA-F]{40}', revision):
        raise ValueError(f'Invalid official source revision: {revision!r}')
    return revision.lower()


def gpu_provenance(torch: Any) -> dict[str, Any]:
    """Describe the selected logical GPU and its physical nvidia-smi mapping."""
    props = torch.cuda.get_device_properties(0)
    inventory = command_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total',
                                '--format=csv,noheader,nounits'])
    selector = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    first = selector.split(',')[0].strip()
    selected: dict[str, str] | None = None
    for row in csv.reader(inventory.splitlines()):
        if len(row) != 4:
            continue
        index, uuid, name, memory = [value.strip() for value in row]
        if first == index or uuid.startswith(first) and first.startswith('GPU-'):
            selected = dict(physical_index=index, uuid=uuid, name=name,
                            total_memory_mib=memory)
    actual_uuid = getattr(props, 'uuid', None)
    return dict(logical_device='cuda:0', cuda_visible_devices=selector,
                device_name=props.name, total_memory_bytes=props.total_memory,
                compute_capability=list(torch.cuda.get_device_capability(0)),
                uuid=str(actual_uuid) if actual_uuid is not None else (selected or {}).get('uuid'),
                selected_inventory_row=selected)


def export_glb(
    path: Path, payload: dict[str, np.ndarray], confidence_percentile: float,
    max_points: int, seed: int,
) -> dict[str, Any]:
    """Export unscaled raw model geometry for display only, not evaluation."""
    import trimesh
    points = payload['world_points_from_depth'].reshape(-1, 3)
    confidence = payload['depth_conf'].reshape(-1)
    colors = np.moveaxis(payload['images'], 1, -1).reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
    if not valid.any():
        raise ValueError('No valid points for GLB display')
    threshold = float(np.percentile(confidence[valid], confidence_percentile))
    indices = np.flatnonzero(valid & (confidence >= threshold))
    candidates = len(indices)
    if len(indices) > max_points:
        indices = np.sort(np.random.default_rng(seed).choice(indices, max_points, replace=False))
    cloud = trimesh.points.PointCloud(points[indices],
                                     colors=np.round(colors[indices].clip(0, 1) * 255).astype(np.uint8))
    scene = trimesh.Scene(cloud)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('xb') as handle:
        handle.write(scene.export(file_type='glb'))
    temporary.rename(path)
    return dict(geometry='world_points_from_depth', metric_scale_applied=False,
                confidence_percentile=confidence_percentile, confidence_threshold=threshold,
                candidate_points=candidates, exported_points=len(indices), max_points=max_points,
                sampling_seed=seed)


def parse_args() -> argparse.Namespace:
    """Parse a single auditable inference run; each output directory is immutable."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path, default=root / 'weights/vggt-1b/model.pt')
    parser.add_argument('--repo', type=Path, default=root / 'vendor/vggt')
    parser.add_argument('--source-commit-file', type=Path, default=root / 'docs/vggt_commit.txt')
    parser.add_argument('--expected-checkpoint-sha256', default='d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'), default='bf16')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--export-glb', action='store_true')
    parser.add_argument('--confidence-percentile', type=float, default=25.0)
    parser.add_argument('--max-points', type=int, default=200000)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.max_points < 1:
        parser.error('repeats/max-points must be positive; warmup must be nonnegative')
    if not 0 <= args.confidence_percentile < 100:
        parser.error('confidence-percentile must be in [0,100)')
    return args


def main() -> None:
    """Run the local official checkpoint and write the agreed evaluation contract."""
    args = parse_args()
    start_total = time.perf_counter()
    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').strip():
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to an authorized physical GPU first')
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not (args.repo / 'vggt/models/vggt.py').is_file():
        raise FileNotFoundError(args.repo / 'vggt/models/vggt.py')
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    log = (output / 'inference.log').open('x', encoding='utf-8', buffering=1)
    sys.stdout = Tee(sys.stdout, log)
    sys.stderr = Tee(sys.stderr, log)
    print('Command:', ' '.join(sys.argv), flush=True)
    rows = read_manifest(args.manifest)
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from PIL import Image
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this reproduction run')
    torch.cuda.set_device(0)
    if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Selected GPU does not support bf16')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.precision]
    timings: dict[str, float] = {}
    phase = time.perf_counter()
    checkpoint_sha256 = sha256_file(args.checkpoint)
    if checkpoint_sha256 != args.expected_checkpoint_sha256.lower():
        raise ValueError('Checkpoint SHA-256 does not match the pinned official weight')
    official_commit = read_official_revision(args.repo, args.source_commit_file)
    timings['checkpoint_hash_seconds'] = time.perf_counter() - phase
    phase = time.perf_counter()
    model = VGGT()
    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    del weights
    model = model.eval().to('cuda:0')
    torch.cuda.synchronize()
    timings['model_load_seconds'] = time.perf_counter() - phase
    phase = time.perf_counter()
    image_paths = [row['rgb_path'] for row in rows]
    original_sizes = []
    for image_path in image_paths:
        with Image.open(image_path) as source:
            original_sizes.append(source.size)
    images = load_and_preprocess_images(image_paths, mode='crop').to('cuda:0')
    torch.cuda.synchronize()
    timings['preprocess_and_transfer_seconds'] = time.perf_counter() - phase
    preprocessing = build_preprocessing_metadata(original_sizes, tuple(images.shape))
    gpu = gpu_provenance(torch)
    config = dict(schema_version=1, model='VGGT-1B', pretrained_inference_only=True,
                  frame_count=len(rows), frame_ids=[row['frame_id'] for row in rows],
                  input_shape=list(images.shape), preprocessing=preprocessing,
                  precision=args.precision, seed=args.seed, warmup=args.warmup,
                  repeats=args.repeats, gpu=gpu, cuda_version=torch.version.cuda,
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_sha256,
                  repo=str(args.repo.resolve()),
                  official_commit=official_commit,
                  wrapper_commit=command_output(['git', '-C', str(Path(__file__).parent), 'rev-parse', 'HEAD']),
                  versions={name: importlib.metadata.version(name)
                            for name in ('torch', 'torchvision', 'numpy', 'Pillow')},
                  camera_convention='OpenCV world-to-camera [R|t], x-right y-down z-forward',
                  depth_convention='camera z-depth, arbitrary model scale; no GT in inference',
                  timing_protocol='synchronized model forward only; model and input resident; '
                                  'one process, warmup excluded; each measured repeat resets peaks',
                  peak_memory_includes_model=True, deterministic_algorithms_forced=False,
                  tf32=False)
    write_json_atomic(output / 'config.json', config)
    with (output / 'manifest.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Loaded {len(rows)} frames, shape={tuple(images.shape)}, GPU={gpu}', flush=True)
    phase = time.perf_counter()
    with torch.inference_mode():
        for _ in range(args.warmup):
            with torch.autocast(device_type='cuda', dtype=dtype, enabled=args.precision != 'fp32'):
                warmup_predictions = model(images)
            torch.cuda.synchronize()
            del warmup_predictions
    timings['warmup_seconds'] = time.perf_counter() - phase
    torch.cuda.empty_cache()
    measurements: list[dict[str, Any]] = []
    predictions = None
    with torch.inference_mode():
        for repeat in range(args.repeats):
            if predictions is not None:
                del predictions
                predictions = None
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
            initial_allocated = torch.cuda.memory_allocated(0)
            initial_reserved = torch.cuda.memory_reserved(0)
            phase = time.perf_counter()
            with torch.autocast(device_type='cuda', dtype=dtype, enabled=args.precision != 'fp32'):
                predictions = model(images)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - phase
            measurement = dict(repeat=repeat + 1, frames=len(rows), forward_seconds=seconds,
                               fps=len(rows) / seconds, initial_allocated_bytes=initial_allocated,
                               initial_reserved_bytes=initial_reserved,
                               peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                               peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
            measurements.append(measurement)
            print(json.dumps(measurement), flush=True)
        phase = time.perf_counter()
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions['pose_enc'], images.shape[-2:])
        predictions['extrinsic'], predictions['intrinsic'] = extrinsic, intrinsic
        payload = {}
        for name in ('depth', 'depth_conf', 'world_points', 'world_points_conf',
                     'extrinsic', 'intrinsic', 'images'):
            tensor = predictions[name]
            if tensor.shape[0] != 1:
                raise ValueError(f'Expected one scene batch for {name}')
            payload[name] = tensor[0].detach().float().cpu().numpy()
        timings['camera_decode_and_cpu_transfer_seconds'] = time.perf_counter() - phase
    del predictions, extrinsic, intrinsic, images, model
    torch.cuda.empty_cache()
    phase = time.perf_counter()
    payload['world_points_from_depth'] = unproject_depth_map_to_point_map(
        payload['depth'], payload['extrinsic'], payload['intrinsic']).astype(np.float32)
    timings['cpu_unprojection_seconds'] = time.perf_counter() - phase
    payload['frame_ids'] = np.asarray([row['frame_id'] for row in rows])
    payload['image_paths'] = np.asarray(image_paths)
    payload['rgb_timestamps'] = np.asarray([row['rgb_timestamp'] for row in rows], dtype=np.float64)
    validate_prediction_contract(payload, config['frame_ids'])
    phase = time.perf_counter()
    write_npz_atomic(output / 'predictions.npz', payload)
    timings['npz_compression_and_save_seconds'] = time.perf_counter() - phase
    if args.export_glb:
        phase = time.perf_counter()
        display = export_glb(output / 'reconstruction.glb', payload,
                             args.confidence_percentile, args.max_points, args.seed)
        timings['glb_export_seconds'] = time.perf_counter() - phase
        write_json_atomic(output / 'display_config.json', display)
    timings['total_seconds_through_outputs'] = time.perf_counter() - start_total
    summary = dict(frame_count=len(rows), repeats=args.repeats,
                   median_forward_seconds=statistics.median(item['forward_seconds'] for item in measurements),
                   median_fps=statistics.median(item['fps'] for item in measurements),
                   max_peak_allocated_gib=max(item['peak_allocated_bytes'] for item in measurements) / 2**30,
                   max_peak_reserved_gib=max(item['peak_reserved_bytes'] for item in measurements) / 2**30)
    performance = dict(summary=summary, repetitions=measurements, phase_timings=timings,
                       memory_unit='GiB=2**30 bytes; bytes retained in per-repeat rows',
                       interpretation='Warm forward measurements, not upload-to-browser latency. '
                                      'Total includes model loading, warmup and all measured repetitions.')
    write_json_atomic(output / 'performance.json', performance)
    with (output / 'performance.csv').open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    print(json.dumps(dict(output=str(output), summary=summary, phase_timings=timings)), flush=True)


if __name__ == '__main__':
    main()
