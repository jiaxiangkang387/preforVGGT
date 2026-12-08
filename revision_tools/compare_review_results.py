"""Compare a recipient's fresh 18-row review with published small tables.

No model or network access. Raw predictions are evaluated by the separate
alignment and independent-review tools. This checks their resulting tables.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

KEYS = ('support', 'sampler', 'input_frames')
METRICS = ('global_scale', 'rmse_m', 'absrel_percent', 'scale_cv_percent',
           'calibration_pixels', 'evaluation_pixels', 'grid_coverage_percent')
COUNTS = {'calibration_pixels', 'evaluation_pixels'}
SUPPORTS = ('native_support', 'fixed_cross_sampler_support')
SAMPLERS = ('legacy_opencv_nearest', 'pil_nearest', 'opencv_nearest_exact')


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def index_rows(rows):
    expected = set(itertools.product(SUPPORTS, SAMPLERS, (10, 20, 40)))
    indexed = {}
    for row in rows:
        key = (row['support'], row['sampler'], int(row['input_frames']))
        if key in indexed:
            raise ValueError(f'Duplicate review identity: {key}')
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError('Need exactly both supports, all three samplers and 10/20/40 frames')
    return indexed


def compare(actual_rows, published_rows, tolerance=1e-10):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Tolerance must be finite and nonnegative')
    actual, expected = index_rows(actual_rows), index_rows(published_rows)
    differences = []
    for key in sorted(expected):
        for metric in METRICS:
            a, b = float(actual[key][metric]), float(expected[key][metric])
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f'Nonfinite review value: {key} {metric}')
            if metric in COUNTS and (not a.is_integer() or not b.is_integer()):
                raise ValueError(f'Noninteger pixel count: {key} {metric}')
            difference = a-b
            allowed = 0 if metric in COUNTS else tolerance
            if abs(difference) > allowed:
                raise ValueError(f'Review mismatch: {key} {metric}: {a} vs {b}')
            differences.append(dict(zip(KEYS, key), metric=metric,
                                    published=b, recomputed=a, difference=difference))
    return differences


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actual', type=Path, required=True)
    p.add_argument('--published', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    differences = compare(read_rows(a.actual), read_rows(a.published))
    if a.output.exists():
        raise FileExistsError('Choose a new comparison directory')
    a.output.mkdir(parents=True)
    with (a.output/'published_vs_recipient.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(differences[0]))
        w.writeheader(); w.writerows(differences)
    report = {'passed': True, 'rows': 18, 'metric_comparisons': len(differences),
              'maximum_absolute_difference': max(abs(r['difference']) for r in differences),
              'numeric_tolerance': 1e-10, 'pixel_counts_require_exact_equality': True,
              'scope': 'Table agreement; does not establish raw-data integrity or human acceptance'}
    (a.output/'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
