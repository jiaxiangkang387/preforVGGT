# VGGT inference and handoff contract

`run_vggt.py` runs the **original VGGT-1B** local checkpoint. It imports the
pinned official source at `vendor/vggt`; it never consumes depth or trajectory
reference values. The caller must set `CUDA_VISIBLE_DEVICES` to an authorized
physical GPU. Only logical `cuda:0` is used.

## Command

```bash
cd /path/to/preforVGGT
CUDA_VISIBLE_DEVICES=4 .venv/bin/python run_vggt.py \
  --manifest manifests/manifest_e0.csv --output-dir outputs/e0 \
  --checkpoint weights/vggt-1b/model.pt --repo vendor/vggt \
  --precision bf16 --warmup 1 --repeats 1 --export-glb
```

Use `--repeats 3` for formal 10/20/40-frame runs. Each run needs a new or empty
output directory. Nonempty directories are refused to preserve both successful
and failed records. To repeat an experiment, use a new suffix such as `_r2`.

For codeload archives without their own `.git`, the source identity is read from
`docs/vggt_commit.txt` (override with `--source-commit-file`). The script never
mistakes the parent project Git HEAD for the official source revision. The local
checkpoint must match SHA-256
`d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`, verified from
the official Hugging Face header on 2026-12-07. A deliberately different
checkpoint requires an explicit `--expected-checkpoint-sha256` override.

## Inputs and identities

Manifest fields are `frame_id,rgb_timestamp,depth_timestamp,rgb_path,depth_path,
time_difference,role`. Every CSV row becomes one input frame **in that order**.
There is no glob sorting. IDs must be unique. Relative image paths, if any, are
resolved relative to the manifest file; output manifests contain resolved paths.

The official loader is called with `mode="crop"`. For same-size TUM 640x480 input,
its current implementation produces 518x392 without padding. Input dimensions are
read from real files and checked against the actual tensor, not forced to this
size. `config.json` records `preprocessing.original_width`, `original_height`,
`input_width`, `input_height`, `mode`, and a per-frame resize/crop/pad trace.
A mixed-aspect input batch is recorded, not silently treated as a uniform resize.

## Saved arrays

`predictions.npz` is compressed and loads with `allow_pickle=False`.

| Field | Shape / meaning |
|---|---|
| `depth` | float32 [S,H,W,1], camera z-depth, arbitrary model scale |
| `depth_conf` | float32 [S,H,W], model confidence (not calibrated probability) |
| `world_points` | float32 [S,H,W,3], direct point-head prediction |
| `world_points_conf` | float32 [S,H,W] |
| `world_points_from_depth` | float32 [S,H,W,3], official depth unprojection |
| `extrinsic` | float32 [S,3,4], OpenCV world-to-camera [R\|t] |
| `intrinsic` | float32 [S,3,3], pixels at actual model input resolution |
| `images` | float32 [S,3,H,W], RGB in [0,1], actual preprocessed input |
| `frame_ids` | Unicode [S], exactly the manifest IDs in row order |
| `image_paths` | Unicode [S], absolute RGB paths |
| `rgb_timestamps` | float64 [S], original timestamps |

The frame axis is retained when S=1. Camera positions are `-R.T @ t`; no scale or
GT trajectory alignment is applied here. Invalid predicted depths are retained
so the evaluator can report validity rather than hiding hard pixels.

## Outputs and timing

- `manifest.csv`: exact ordered input identity.
- `config.json`: model/checkout commit, checkpoint SHA-256, versions, seed, shape,
  precision, device name/UUID and preprocessing trace.
- `predictions.npz`: arrays above.
- `performance.csv`: every measured repetition, synchronized forward seconds,
  frames/second, initial and peak allocated/reserved bytes.
- `performance.json`: repetition records, median time and FPS, maximum observed
  peak GiB, and separate initialization/preprocess/transfer/save timings.
- `inference.log`: mirrored progress, warnings and failure traceback.
- `reconstruction.glb` and `display_config.json`: only with `--export-glb`.

Timing begins after loading the model/input. Each repetition resets peak-memory
statistics and synchronizes CUDA before/after forward. Warmup is excluded.
Model parameters and input memory remain included in peak values. The cache is
emptied before each repetition, so the protocol is **warm kernels, empty allocator
cache**, not a fully cached service latency measurement. Only the last prediction
is transferred/saved. Model loading, checkpoint hashing, preprocessing,
CPU conversion/unprojection, compression and GLB export have separate phase times.
Total time includes warmup and all repetitions, and must not be labeled one-shot
network latency. GiB means 2^30 bytes.

GLB displays the raw unscaled depth-derived points; by default it retains the
upper 75% confidence pixels and randomly subsamples at most 200,000 points with
seed 42. These are display settings only. The evaluator receives all pixels and
must not use this threshold as the main-error mask. The GLB contains a point
cloud, not a closed physical mesh or a metric-scale robot scene.

## Validation

CPU contract tests cover row ordering, duplicate rejection, actual preprocessing
geometry, retained S=1 axes, safe NPZ loading, refused overwrites and mismatched
identity/shape errors. They do not claim model reproduction success; a real GPU
smoke run and reload are still required.

```bash
.venv/bin/python -m unittest discover -s tests -p test_inference_contract.py -v
```
