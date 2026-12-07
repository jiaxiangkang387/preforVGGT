# TUM depth evaluation protocol

This protocol implements the approved E-plan, especially PDF pages 17–19 and
28–29. It is fixed before reading model predictions.

## Data association and sampling

- Dataset: official `rgbd_dataset_freiburg1_desk`; use RGB PNG and registered depth
  PNG, not ROS bags. Preserve raw data.
- RGB timestamp to nearest depth timestamp, maximum absolute difference 0.020 s;
  ties choose the earlier depth timestamp. Depth-frame reuse is permitted by this
  nearest-neighbor protocol and its actual count is reported. Never pair sorted
  filenames by their row index.
- Fixed interval: first RGB timestamp +6 to +16 seconds (inclusive), configurable
  only before inference. This interval is an engineering choice rather than an
  official TUM split or a quality-selected interval.
- Pick 40 approximately equally spaced eligible frames including both endpoints,
  then pick 20 from those 40, and 10 from those 20, always including endpoints.
  Thus all groups have exactly the same observation extent and first frame.
  The comparison is sampling density at fixed extent; it is not a pure frame-count
  intervention independent of overlap/baseline.
- Common 10 frame positions 1,5,10 are calibration; the remaining 7 are evaluation.
  Extra inputs are context. All images are allowed as model RGB inputs; *depth
  labels* from the evaluation frames never influence the calibration scale.
- `manifest_e0.csv` is a four-view loading/inference smoke test. It is deliberately
  not a formal 3-calibration/7-evaluation experiment.
- `protocol.json` includes IDs, source-index hashes, manifest hashes, thresholds,
  and actual interval endpoints. Existing outputs are not overwritten.

## Input/output contract

`prepare_tum.py --data-root data/rgbd_dataset_freiburg1_desk --output-dir manifests`
produces `manifest_10.csv`, `manifest_20.csv`, `manifest_40.csv`,
`manifest_e0.csv`, and `protocol.json`.

CSV fields: `frame_id,rgb_timestamp,depth_timestamp,rgb_path,depth_path,
time_difference,role`. Paths are absolute on 140; IDs remain the source RGB stem.
Roles are `calibration`, `evaluation`, or `context`.

Each model run directory must contain:

- `manifest.csv`, copied without changing identifiers or roles;
- `predictions.npz` with `depth` shaped `[S,H,W,1]` or `[S,H,W]` and non-object
  string `frame_ids` `[S]`. Optional `images` is checked against depth resolution.
- `config.json` with `preprocessing.mode = "crop"`; record `input_width=518` and
  `input_height=392` as well. Other model/hardware/version metadata is preserved
  in the evaluation report.

Array order is resolved by `frame_ids`; it is never assumed to be temporal order.
The evaluator requires identical calibration/evaluation identities and metadata
across compared runs.

## Spatial alignment and units

The accepted scope is original TUM 640x480 RGB/registered depth processed with the
pinned VGGT default crop loader to 518x392. In this case there is no spatial crop;
reference depth is resized to the actual prediction resolution using OpenCV
`INTER_NEAREST`. Unsupported input dimensions/pad/crop combinations fail loudly
rather than silently applying a different transform.

Read depth as uint16, divide by 5000 to obtain metres; zero is missing measurement.
Do not apply another 1.035 correction to the distributed Freiburg 1 depth.
See the [official TUM file formats](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

## Calibration, masking, and metrics

For each run, fit one positive scale on the three fixed calibration frames:

`s = sum(pred * GT) / sum(pred**2)`.

Calibration and evaluation each use their appropriate, separate frame subsets.
For a multi-run comparison, use the same positive finite GT pixels intersected
with positive finite predictions in *every* compared run. No confidence filter
is applied to the primary comparison. Record each run's original prediction
validity over all positive finite GT pixels, as well as the shared-mask coverage.
This exposes any removed pixels instead of rewarding selective invalidation.

- RMSE: square root of the sum of squared aligned-depth errors divided by all
  valid evaluation pixels (micro averaging), metres.
- AbsRel: mean of absolute aligned error divided by GT, multiplied by 100,
  percentage. It is not a ratio silently relabeled as percent.
- Per-frame diagnostic scale: median(GT / raw prediction) on that frame's shared
  valid pixels. These values never adjust the depth used for the main errors.
- Scale CV: population standard deviation (`ddof=0`) / mean of the seven
  evaluation-frame diagnostic scales, multiplied by 100. All groups use the same
  seven frames. It is a scale-stability diagnostic, not complete 3D consistency.

An empty valid frame or degenerate scale causes an explicit error. It is not
silently excluded. Evaluation depth is scale-aligned, so these results do not
establish native metric accuracy.

## Evaluation command and artifacts

```
.venv/bin/python evaluate_depth.py \
  --runs outputs/tum_10 outputs/tum_20 outputs/tum_40 \
  --output-dir outputs/depth_evaluation
```

Outputs:

- `depth_metrics.csv`: per-run scale, RMSE, AbsRel, scale CV, validity, counts;
- `per_frame_metrics.csv`: same held-out frame IDs and per-frame diagnostics;
- `depth_metrics.json`: complete protocol, original configs, source hashes;
- `inspection.npz`: common evaluation RGB paths, reference depth, identical mask,
  and raw/aligned predictions for reproducible diagnostic figures.

Choose a new output directory when repeating evaluation; do not overwrite prior
records. A single completed formal run can be evaluated first. Re-evaluating the
full comparison later may alter the shared mask if another run has invalid
predictions; treat the joint evaluation as the final comparison.

## Required checks

`python -m unittest discover -s tests -p 'test_*depth*.py'` and the preparation tests
exercise known scale recovery, held-out labels not changing calibration, invalid
reference/prediction masks, scale-unit invariance of CV, unsupported transforms,
strict input nesting/endpoints, and timestamp association.
