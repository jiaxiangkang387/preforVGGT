"""Generate evidence figures from saved VGGT runs and held-out depth evaluation.

All rendering is CPU-only matplotlib Agg. Display filtering never changes the
quantitative depth protocol. Figure metadata records the deliberately limited
first-camera coordinate alignment; no GT-world registration is implied.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


COLORS = ['#2166ac', '#d95f02', '#1b9e77', '#7570b3']


def first_camera_coordinates(points: np.ndarray, extrinsic: np.ndarray,
                             scale: float) -> np.ndarray:
    """Convert row-vector world points to scaled predicted first-camera coordinates."""
    if points.ndim != 2 or points.shape[1] != 3 or extrinsic.shape != (3,4):
        raise ValueError('Expected points [N,3] and first extrinsic [3,4]')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Scale must be positive and finite')
    rotation = extrinsic[:, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError('First camera rotation is not orthonormal')
    if not np.isclose(np.linalg.det(rotation), 1., atol=1e-4):
        raise ValueError('First camera rotation must be proper')
    return (points @ rotation.T + extrinsic[:,3]) * scale


def shared_display_limits(point_sets: list[np.ndarray]) -> np.ndarray:
    """Union central-99-percent sampled points, with 5 percent margin on each axis."""
    if not point_sets or any(points.ndim != 2 or points.shape[1] != 3 for points in point_sets):
        raise ValueError('Need at least one [N,3] point set')
    points = np.concatenate(point_sets)
    points = points[np.all(np.isfinite(points), axis=1)]
    if not len(points):
        raise ValueError('No finite points for shared display limits')
    lower, upper = np.percentile(points, [0.5,99.5], axis=0)
    extent = np.maximum(upper-lower, .01)
    return np.stack([lower-extent*.05, upper+extent*.05], axis=1)


def sample_display_cloud(path: Path, scale: float, max_points: int = 100000,
                         seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Choose high-confidence points, then deterministic sample and first-camera align."""
    with np.load(path / 'predictions.npz', allow_pickle=False) as saved:
        points = saved['world_points_from_depth']
        depth = saved['depth']
        confidence = saved['depth_conf']
        images = saved['images']
        first_extrinsic = saved['extrinsic'][0]
        frame_ids = saved['frame_ids']
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[...,0]
        if confidence.ndim == 4 and confidence.shape[-1] == 1:
            confidence = confidence[...,0]
        if points.shape != (*depth.shape,3) or confidence.shape != depth.shape:
            raise ValueError(f'Point/depth/confidence shapes disagree in {path}')
        if images.shape != (len(depth),3,*depth.shape[1:]):
            raise ValueError(f'Images must be channel-first in {path}')
        valid = np.all(np.isfinite(points), axis=-1) & np.isfinite(depth) & (depth>0)
        valid &= np.isfinite(confidence)
        if not np.any(valid):
            raise ValueError(f'No finite positive points in {path}')
        threshold = float(np.quantile(confidence[valid], .5))
        indices = np.flatnonzero(valid & (confidence >= threshold))
        retained = len(indices)
        if retained > max_points:
            indices = np.random.default_rng(seed).choice(indices, max_points, replace=False)
            indices.sort()
        chosen = points.reshape(-1,3)[indices].astype(np.float64)
        rgb = images.transpose(0,2,3,1).reshape(-1,3)[indices]
        if not np.all(np.isfinite(rgb)):
            raise ValueError(f'Nonfinite RGB colors in {path}')
        coordinates = first_camera_coordinates(chosen, first_extrinsic, scale)
        # Matplotlib display axes: right, forward, up = X, Z, -Y.
        display = coordinates[:,[0,2,1]]
        display[:,2] *= -1
        metadata = {'first_frame_id':str(frame_ids[0]), 'scale':float(scale),
                    'first_extrinsic_world_to_camera':first_extrinsic.tolist(),
                    'finite_positive_candidates':int(valid.sum()),
                    'confidence_median_threshold':threshold,
                    'confidence_filter':'depth_conf >= median among finite positive candidates; ties kept',
                    'after_confidence_points':retained, 'plotted_points':len(indices),
                    'max_points':max_points, 'random_seed':seed}
    return display, np.clip(rgb,0,1), metadata


def _pyplot() -> Any:
    """Load headless plotting lazily so numeric geometry helpers remain lightweight."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'savefig.facecolor':'white'})
    return plt


def _save_figure(figure: Any, path: Path) -> None:
    """Save a new PNG and reject accidental replacement of a previous figure."""
    if path.exists():
        raise FileExistsError(path)
    figure.savefig(path, dpi=180, bbox_inches='tight')
    _pyplot().close(figure)


def draw_depth_panels(inspection: dict[str, np.ndarray], labels: list[str],
                      output: Path) -> dict[str, Any]:
    """Render the first predetermined evaluation frame with shared depth/error scales."""
    plt = _pyplot()
    index = 0
    gt = inspection['gt_depth_m'][index]
    mask = inspection['shared_mask'][index].astype(bool)
    if not np.any(mask):
        raise ValueError('The predetermined first evaluation frame has no valid pixels')
    predictions = [inspection[f'pred_depth_aligned_{i}'][index] for i in range(len(labels))]
    selected = [gt[mask]] + [pred[mask] for pred in predictions]
    maximum_depth = max(float(np.percentile(np.concatenate(selected),99.5)),1e-6)
    errors = [np.abs(pred-gt) for pred in predictions]
    maximum_error = max(float(np.percentile(np.concatenate([error[mask] for error in errors]),99.5)),1e-6)
    rgb = Image.open(str(inspection['rgb_paths'][index])).convert('RGB')
    rgb = np.asarray(rgb.resize((gt.shape[1],gt.shape[0]), Image.Resampling.BICUBIC))
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#bdbdbd')
    figure, axes = plt.subplots(1,len(labels)+2,figsize=(3.2*(len(labels)+2),3.4),layout='constrained')
    axes[0].imshow(rgb)
    axes[0].set_title('Input RGB')
    axes[0].axis('off')
    for axis, data, title in zip(axes[1:], [gt]+predictions, ['Reference depth']+labels):
        image = axis.imshow(np.ma.array(data,mask=~mask),cmap=cmap,vmin=0,vmax=maximum_depth)
        axis.set_title(title)
        axis.axis('off')
    figure.colorbar(image,ax=list(axes[1:]),shrink=.67,label='Depth (m), global scale aligned')
    figure.suptitle(f'Fixed evaluation frame {inspection["frame_ids"][index]}',fontsize=13)
    figure.supxlabel('Gray: excluded comparison pixels. Shared scale; upper 0.5% of combined values saturate.',fontsize=9)
    _save_figure(figure,output/'depth_comparison.png')
    error_cmap = plt.get_cmap('magma').copy()
    error_cmap.set_bad('#bdbdbd')
    figure, axes = plt.subplots(1,len(labels),figsize=(4*len(labels),3.6),squeeze=False,layout='constrained')
    for axis,error,label in zip(axes[0],errors,labels):
        image=axis.imshow(np.ma.array(error,mask=~mask),cmap=error_cmap,vmin=0,vmax=maximum_error)
        axis.set_title(label)
        axis.axis('off')
    figure.colorbar(image,ax=list(axes[0]),shrink=.7,label='Absolute depth error (m)')
    figure.suptitle('Same frame, same comparison pixels, same error scale',fontsize=13)
    figure.supxlabel('One scale per run from three separate calibration frames; no per-frame correction.',fontsize=9)
    _save_figure(figure,output/'depth_errors.png')
    return {'frame_id':str(inspection['frame_ids'][index]),'evaluation_index':index,
            'selection':'first evaluation frame fixed by sampling protocol; not chosen by error',
            'depth_limits_m':[0,maximum_depth], 'error_limits_m':[0,maximum_error],
            'color_limit_rule':'0 to combined 99.5 percentile for the fixed frame',
            'gray_pixels':'outside the shared quantitative evaluation mask',
            'shared_pixels':int(mask.sum()),
            'depth_above_color_max_percent':[float(np.mean(values>maximum_depth)*100) for values in selected],
            'error_above_color_max_percent':[float(np.mean(error[mask]>maximum_error)*100) for error in errors]}


def draw_metric_charts(rows: list[dict[str,str]], output: Path) -> None:
    """Draw numeric depth summaries directly from depth_metrics.csv."""
    plt = _pyplot()
    figure, axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    definitions = [('rmse_m','RMSE (m)'),('absrel_percent','AbsRel (%)'),
                   ('scale_cv_percent','Cross-frame scale CV (%)'),
                   ('prediction_valid_percent','Prediction validity (%)')]
    labels = [str(int(row['input_frames'])) for row in rows]
    for axis,(field,label) in zip(axes.flat,definitions):
        values=[float(row[field]) for row in rows]
        bars=axis.bar(labels,values,color=COLORS[:len(rows)],width=.6)
        axis.set_xlabel('Input views')
        axis.set_ylabel(label)
        axis.set_ylim(0,max(max(values)*1.22,1e-6))
        axis.grid(axis='y',alpha=.2)
        axis.set_axisbelow(True)
        axis.bar_label(bars,labels=[f'{value:.4g}' for value in values],padding=4,fontsize=10)
    figure.suptitle('Held-out depth evaluation on seven common frames',fontsize=14)
    figure.supxlabel('RMSE/AbsRel use one calibration scale per run. CV is a scale-stability diagnostic.',fontsize=10)
    _save_figure(figure,output/'depth_metrics.png')


def read_performance(run: Path) -> dict[str, Any]:
    """Recompute measured summaries from the stored per-repeat CSV, preserving units."""
    with (run/'performance.csv').open(encoding='utf-8',newline='') as handle:
        rows=list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'No measurements in {run}')
    frame_counts={int(row['frames']) for row in rows}
    if len(frame_counts)!=1:
        raise ValueError('A performance CSV must measure one fixed frame count')
    times=np.array([float(row['forward_seconds']) for row in rows])
    if not np.all(np.isfinite(times)&(times>0)):
        raise ValueError('Forward times must be positive and finite')
    frames=frame_counts.pop()
    config=json.loads((run/'config.json').read_text(encoding='utf-8'))
    return {'run':run.name,'frames':frames,'measured_repeats':len(rows),
            'median_forward_seconds':float(np.median(times)),
            'median_fps':float(np.median(frames/times)),
            'peak_allocated_gib':max(int(row['peak_allocated_bytes']) for row in rows)/2**30,
            'peak_reserved_gib':max(int(row['peak_reserved_bytes']) for row in rows)/2**30,
            'warmup':config.get('warmup'), 'precision':config.get('precision'),
            'gpu':config.get('gpu'), 'source_csv':str(run/'performance.csv')}


def draw_performance(rows: list[dict[str,Any]], output: Path) -> None:
    """Show synchronized warm-forward runtime, peak VRAM, and frame throughput."""
    plt = _pyplot()
    frames=[row['frames'] for row in rows]
    figure,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    axes[0].plot(frames,[r['median_forward_seconds'] for r in rows],'-o',color=COLORS[0])
    axes[0].set_ylabel('Median forward time (s)')
    axes[1].plot(frames,[r['peak_allocated_gib'] for r in rows],'-o',label='Allocated',color=COLORS[0])
    axes[1].plot(frames,[r['peak_reserved_gib'] for r in rows],'-s',label='Reserved',color=COLORS[1])
    axes[1].set_ylabel('Peak GPU memory (GiB)')
    axes[1].legend(frameon=False)
    axes[2].plot(frames,[r['median_fps'] for r in rows],'-o',color=COLORS[2])
    axes[2].set_ylabel('Input-frame throughput (frames/s)')
    for axis in axes:
        axis.set_xlabel('Input views')
        axis.set_xticks(frames)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.2)
    figure.suptitle('Measured inference cost',fontsize=14)
    figure.supxlabel('CUDA-synchronized warm forwards; excludes loading, preprocessing and export. '
                        'Peak memory includes resident model/input.',fontsize=9)
    _save_figure(figure,output/'performance.png')


def draw_pointcloud(points: np.ndarray, colors: np.ndarray, limits: np.ndarray,
                    frames: int, output: Path) -> dict[str,Any]:
    """Render one cloud with the shared camera angle, axes and point-display settings."""
    plt = _pyplot()
    figure=plt.figure(figsize=(7,5.8),layout='constrained')
    axis=figure.add_subplot(111,projection='3d',proj_type='ortho')
    inside=np.all((points>=limits[:,0])&(points<=limits[:,1]),axis=1)
    visible=points[inside]
    axis.scatter(visible[:,0],visible[:,1],visible[:,2],c=colors[inside],
                 s=.5,alpha=1.,linewidths=0,depthshade=False,rasterized=True)
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    axis.set_box_aspect(limits[:,1]-limits[:,0])
    axis.view_init(elev=20,azim=-65)
    axis.set_xlabel('Right X (m)',labelpad=7)
    axis.set_ylabel('Forward Z (m)',labelpad=7)
    axis.set_zlabel('Up -Y (m)',labelpad=7)
    axis.tick_params(labelsize=8)
    axis.set_title(f'{frames} input views | {len(visible):,} displayed points',pad=12)
    figure.supxlabel('Predicted first-camera coordinates + one calibrated scale; not GT-world registration.',fontsize=8)
    _save_figure(figure,output/f'pointcloud_{frames}.png')
    return {'points_inside_joint_limits':int(inside.sum()),
            'points_clipped_by_joint_limits':int((~inside).sum())}


def make_figures(runs: list[Path], evaluation_dir: Path, output_dir: Path,
                 max_points: int = 100000, seed: int = 42) -> dict[str,Any]:
    """Validate saved evidence and create all figures plus the complete display record."""
    runs=[path.expanduser().resolve() for path in runs]
    evaluation_dir=evaluation_dir.expanduser().resolve()
    output_dir=output_dir.expanduser().resolve()
    if not 1<=max_points<=1000000:
        raise ValueError('max_points must be between 1 and 1000000')
    with (evaluation_dir/'depth_metrics.csv').open(encoding='utf-8',newline='') as handle:
        rows=list(csv.DictReader(handle))
    by_name={row['run']:row for row in rows}
    if len(by_name)!=len(rows) or set(by_name)!={run.name for run in runs}:
        raise ValueError('CLI run names and metric CSV differ')
    runs.sort(key=lambda path:int(by_name[path.name]['input_frames']))
    rows=[by_name[run.name] for run in runs]
    if len(runs)>len(COLORS):
        raise ValueError('This figure layout supports at most four compared runs')
    with np.load(evaluation_dir/'inspection.npz',allow_pickle=False) as saved:
        inspection={key:saved[key] for key in saved.files}
    original_order=[str(name) for name in inspection['run_names']]
    if set(original_order)!={run.name for run in runs}:
        raise ValueError('Inspection and run identities differ')
    # Reorder figure predictions by frame count, independent of original evaluation CLI order.
    normalized={key:value for key,value in inspection.items() if not key.startswith('pred_depth_')}
    for index,run in enumerate(runs):
        source_index=original_order.index(run.name)
        normalized[f'pred_depth_aligned_{index}']=inspection[f'pred_depth_aligned_{source_index}']
    inspection=normalized
    inspection['run_names']=np.array([run.name for run in runs])
    output_dir.mkdir(parents=True,exist_ok=True)
    intended=['depth_comparison.png','depth_errors.png','depth_metrics.png','performance.png',
              'figures_metadata.json']+[f'pointcloud_{row["input_frames"]}.png' for row in rows]
    if any((output_dir/name).exists() for name in intended):
        raise FileExistsError('Use a fresh output directory to preserve previous figures')
    labels=[f'{row["input_frames"]} views: predicted' for row in rows]
    depth_metadata=draw_depth_panels(inspection,labels,output_dir)
    draw_metric_charts(rows,output_dir)
    performance=[read_performance(run) for run in runs]
    if [r['frames'] for r in performance]!=[int(r['input_frames']) for r in rows]:
        raise ValueError('Performance and depth CSV frame counts differ')
    draw_performance(performance,output_dir)
    clouds=[]
    cloud_metadata=[]
    for run,row in zip(runs,rows):
        points,colors,record=sample_display_cloud(run,float(row['global_scale']),max_points,seed)
        clouds.append((points,colors))
        cloud_metadata.append({'run':run.name,'input_frames':int(row['input_frames']),**record})
    if len({record['first_frame_id'] for record in cloud_metadata})!=1:
        raise ValueError('Point-cloud comparison requires the same first input image')
    limits=shared_display_limits([points for points,_ in clouds])
    for (points,colors),row,record in zip(clouds,rows,cloud_metadata):
        record.update(draw_pointcloud(points,colors,limits,int(row['input_frames']),output_dir))
    metadata={'depth_panels':depth_metadata,'performance':performance,'pointclouds':cloud_metadata,
              'pointcloud_common_display':{
                  'coordinate_transform':'(P_world @ R_first.T + t_first) * per_run_calibration_scale',
                  'coordinate_scope':'each run predicted first camera; not GT-world registration',
                  'display_axes':['camera X','camera Z','negative camera Y'],
                  'joint_limits':limits.tolist(),
                  'limits_rule':'joint deterministic samples, central 99% per axis, 5% extent margin',
                  'elevation_degrees':20,'azimuth_degrees':-65,'projection':'orthographic',
                  'marker_size':.5,'depthshade':False,
                  'filter_scope':'visualization only; main depth metrics remain unchanged'},
              'input_runs':[str(path) for path in runs],
              'evaluation_directory':str(evaluation_dir)}
    (output_dir/'figures_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata


def main() -> None:
    """CLI for CPU-only rendering of actual inference/evaluation evidence."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--evaluation-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--max-points',type=int,default=100000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    result=make_figures(args.runs,args.evaluation_dir,args.output_dir,args.max_points,args.seed)
    print(json.dumps({'output_dir':str(args.output_dir),'frames':result['depth_panels']['frame_id']},indent=2))


if __name__=='__main__':
    main()
