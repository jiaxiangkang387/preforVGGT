"""Visual check of the actual TUM GLB and all 40 model camera frusta."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import trimesh
from verify_trajectory_inputs import sha256

p = argparse.ArgumentParser()
p.add_argument('--input', type=Path, required=True)
a = p.parse_args()
root = a.input
with np.load(root / 'tum_40_camera_only.npz', allow_pickle=False) as z:
    ext, intr, ids = z['extrinsic'], z['intrinsic'], z['frame_ids']
    width, height = int(z['input_width']), int(z['input_height'])
cloud = trimesh.load(root / 'reconstruction.glb', process=False)
geo = list(cloud.geometry.values())[0] if isinstance(cloud, trimesh.Scene) else cloud
points = np.asarray(geo.vertices)
colors = np.asarray(geo.colors)[:, :3] / 255.
assert len(points) == 200000 and np.isfinite(points).all()
depth = float(np.max(np.percentile(points, 99, axis=0) - np.percentile(points, 1, axis=0)) * .035)
frusta = []
for e, k in zip(ext, intr):
    center = -e[:, :3].T @ e[:, 3]
    pixels = np.array([[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1], [0, height - 1, 1]])
    camera = pixels @ np.linalg.inv(k.astype(float)).T * depth
    world = (camera - e[:, 3]) @ e[:, :3]
    frusta.append(np.vstack([center, world]))
frusta = np.array(frusta)
np.savez_compressed(root / 'tum40_frusta_world.npz', frame_ids=ids, frusta=frusta,
                    frustum_depth_model_units=depth)
# Proper rotation used for display only, shared by both the GLB and the frusta.
display = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])
xyz, cams = points @ display.T, frusta @ display.T
edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
low, high = np.percentile(xyz, [1, 99], axis=0)
low = np.minimum(low, cams.reshape(-1, 3).min(axis=0))
high = np.maximum(high, cams.reshape(-1, 3).max(axis=0))
fig = plt.figure(figsize=(13, 6), layout='constrained')
for index, angle in enumerate((40, 145)):
    ax = fig.add_subplot(1, 2, index + 1, projection='3d')
    ax.scatter(*xyz[::10].T, c=colors[::10], s=.7, depthshade=False)
    for f in cams:
        for u, v in edges:
            ax.plot(*f[[u, v]].T, color='#1668d4', lw=.6, alpha=.8)
    ax.scatter(*cams[:, 0].T, color='#dd3737', s=8)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
           xlabel='world X', ylabel='world Z', zlabel='-world Y')
    ax.set_box_aspect(high - low)
    ax.view_init(elev=20, azim=angle)
    ax.set_title(f'40 model cameras | azimuth {angle} deg')
fig.suptitle('TUM tum_40 | same-run GLB and camera frusta | original model scale, no ATE alignment')
fig.savefig(root / 'tum40_camera_overlay.png', dpi=160)
plt.close(fig)
metadata = {'run': 'tum_40', 'input_width': width, 'input_height': height,
            'source_glb_sha256': sha256(root / 'reconstruction.glb'),
            'source_camera_npz_sha256': sha256(root / 'tum_40_camera_only.npz'),
            'glb_points': len(points), 'displayed_points': len(xyz[::10]),
            'visual_sampling': 'every 10th original GLB vertex, with its original color',
            'frustum_depth_model_units': depth, 'display_rotation_rows': display.tolist(),
            'plot_bounds_display': [low.tolist(), high.tolist()],
            'limits': '1st-99th percentile point bounds expanded to include all frusta. GLB unchanged. Not metric aligned or a trajectory accuracy result.',
            'script_sha256': sha256(Path(__file__))}
(root / 'tum40_camera_render.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(json.dumps(metadata, indent=2))
