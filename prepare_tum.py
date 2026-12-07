"""Prepare a prediction-independent, nested TUM RGB-D experiment manifest."""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FIELDS = ['frame_id', 'rgb_timestamp', 'depth_timestamp', 'rgb_path', 'depth_path',
          'time_difference', 'role']


def read_index(path: Path) -> list[tuple[float, str]]:
    """Read a TUM timestamp/path list and reject nonunique timestamps."""
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f'Invalid index row in {path}: {line}')
        rows.append((float(parts[0]), parts[1]))
    rows.sort(key=lambda value: value[0])
    if not rows or len({x[0] for x in rows}) != len(rows):
        raise ValueError(f'Empty index or duplicate timestamps: {path}')
    return rows


def associate_timestamps(
    rgb: list[tuple[float, str]], depth: list[tuple[float, str]], max_difference: float
) -> list[dict[str, Any]]:
    """Choose the nearest depth timestamp for each RGB; do not pair by filename order.

    This explicit nearest-neighbor association can reuse a depth observation. Ties
    prefer the earlier depth timestamp. Source indices and signed lag remain stored.
    """
    if max_difference < 0 or not depth:
        raise ValueError('Need nonnegative threshold and at least one depth frame')
    times = [row[0] for row in depth]
    if times != sorted(times):
        raise ValueError('Depth timestamps must be sorted')
    result = []
    for stamp, rgb_path in rgb:
        insertion = bisect.bisect_left(times, stamp)
        candidates = [i for i in (insertion-1, insertion) if 0 <= i < len(times)]
        index = min(candidates, key=lambda i: (abs(times[i]-stamp), times[i]))
        depth_stamp, depth_path = depth[index]
        difference = abs(depth_stamp-stamp)
        # Floating point timestamp subtraction has sub-microsecond rounding noise.
        if difference <= max_difference + 1e-9:
            result.append({'frame_id': Path(rgb_path).stem,
                           'rgb_timestamp': stamp, 'depth_timestamp': depth_stamp,
                           'rgb_path': rgb_path, 'depth_path': depth_path,
                           'time_difference': difference})
    return result


def evenly_spaced_indices(length: int, count: int) -> list[int]:
    """Select exactly count distinct indices, including both endpoints."""
    if count < 2 or length < count:
        raise ValueError(f'Cannot select {count} endpoint-inclusive frames from {length}')
    indices = [round(i*(length-1)/(count-1)) for i in range(count)]
    if len(set(indices)) != count:
        raise AssertionError('Unexpected repeated sampling index')
    return indices


def nested_indices(length: int, sizes: list[int]) -> dict[int, list[int]]:
    """Recursively subsample the largest group, preserving exact nesting/endpoints."""
    if len(sizes) != len(set(sizes)) or not sizes:
        raise ValueError('Frame counts must be nonempty and unique')
    parent = list(range(length))
    result = {}
    for count in sorted(sizes, reverse=True):
        parent = [parent[i] for i in evenly_spaced_indices(len(parent), count)]
        result[count] = parent
    return result


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a deterministic UTF-8 CSV without truncating an existing manifest."""
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare_dataset(
    data_root: Path, output_dir: Path, start_offset: float = 6.0,
    duration: float = 10.0, sizes: tuple[int, ...] = (10, 20, 40),
    max_difference: float = 0.02,
) -> dict[str, Any]:
    """Fix frame identities and calibration/evaluation roles before model inference.

    Offset is relative to the first RGB timestamp, not the first matched sample.
    Existing output manifests are rejected to prevent accidental protocol changes.
    """
    data_root = data_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if start_offset < 0 or duration <= 0:
        raise ValueError('start_offset must be >=0 and duration >0')
    if min(sizes) != 10:
        raise ValueError('This E protocol requires exactly 10 common frames')
    rgb = read_index(data_root / 'rgb.txt')
    depth = read_index(data_root / 'depth.txt')
    matched = associate_timestamps(rgb, depth, max_difference)
    start = rgb[0][0] + start_offset
    end = start + duration
    eligible = [r for r in matched if start <= r['rgb_timestamp'] <= end]
    groups = nested_indices(len(eligible), list(sizes))
    common = [eligible[i]['frame_id'] for i in groups[10]]
    calibration = [common[i] for i in (0, 4, 9)]
    evaluation = [frame for frame in common if frame not in calibration]
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [output_dir / f'manifest_{n}.csv' for n in sizes]
    expected += [output_dir / 'manifest_e0.csv', output_dir / 'protocol.json']
    if any(path.exists() for path in expected):
        raise FileExistsError('Choose a fresh output directory; existing protocol is immutable')
    emitted = {}
    for count, indices in groups.items():
        rows = []
        for index in indices:
            row = dict(eligible[index])
            for field in ('rgb_path', 'depth_path'):
                resolved = (data_root / row[field]).resolve()
                if not resolved.is_relative_to(data_root) or not resolved.is_file():
                    raise FileNotFoundError(f'Missing or out-of-root input: {resolved}')
                row[field] = str(resolved)
            row['role'] = ('calibration' if row['frame_id'] in calibration else
                           'evaluation' if row['frame_id'] in evaluation else 'context')
            rows.append(row)
        emitted[count] = rows
    # Validate all paths and all destination names before beginning writes.
    for count in sorted(emitted):
        write_manifest(output_dir / f'manifest_{count}.csv', emitted[count])
    write_manifest(output_dir / 'manifest_e0.csv', emitted[10][:4])
    protocol = {
        'version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'data_root': str(data_root), 'sequence': data_root.name,
        'start_offset_seconds': start_offset, 'duration_seconds': duration,
        'requested_timestamp_interval': [start, end],
        'actual_timestamp_interval': [eligible[0]['rgb_timestamp'], eligible[-1]['rgb_timestamp']],
        'max_time_difference_seconds': max_difference,
        'matching': 'per-RGB nearest depth, ties earlier, depth reuse permitted',
        'total_rgb_frames': len(rgb), 'total_matched_frames': len(matched),
        'eligible_frames_in_interval': len(eligible), 'sizes': sorted(sizes),
        'common_frame_ids': common, 'calibration_frame_ids': calibration,
        'evaluation_frame_ids': evaluation,
        'calibration_rule': 'common frame positions 1,5,10 (one-based), fixed before inference',
        'sampling': 'round-spaced largest subset, recursively subsample including endpoints',
        'depth_conversion': 'uint16 / 5000 metres, zero invalid; no additional 1.035 multiplier',
        'source_sha256': {name: hashlib.sha256((data_root / name).read_bytes()).hexdigest()
                          for name in ('rgb.txt', 'depth.txt')},
        'manifest_sha256': {f'manifest_{n}.csv': hashlib.sha256(
            (output_dir / f'manifest_{n}.csv').read_bytes()).hexdigest() for n in sizes},
        'unique_depth_frames_by_group': {str(n): len({r['depth_path'] for r in rows})
                                        for n, rows in emitted.items()},
    }
    (output_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    return protocol


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('manifests'))
    parser.add_argument('--start-offset', type=float, default=6.0)
    parser.add_argument('--duration', type=float, default=10.0)
    parser.add_argument('--sizes', type=int, nargs='+', default=[10,20,40])
    parser.add_argument('--max-time-difference', type=float, default=.02)
    args = parser.parse_args()
    protocol = prepare_dataset(args.data_root, args.output_dir, args.start_offset,
                               args.duration, tuple(args.sizes), args.max_time_difference)
    print(json.dumps(protocol, indent=2))


if __name__ == '__main__':
    main()
