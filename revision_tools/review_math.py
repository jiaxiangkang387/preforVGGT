"""Small independent numeric checks for the revision and camera visualizations."""
from __future__ import annotations

import numpy as np


def common_support(references: list[np.ndarray], predictions: list[np.ndarray]) -> np.ndarray:
    """Intersect finite positive support across every sampler and input-count run."""
    arrays = references + predictions
    if not arrays or any(x.shape != arrays[0].shape for x in arrays):
        raise ValueError('Arrays must have equal nonempty shapes')
    return np.logical_and.reduce([np.isfinite(x) & (x > 0) for x in arrays])


def calibrated_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray,
                       calibration: list[int], evaluation: list[int]) -> dict:
    """Fit one scale on calibration only; evaluate pixel-micro errors on held-out labels."""
    if set(calibration) & set(evaluation):
        raise ValueError('Calibration and evaluation labels must be disjoint')
    if pred.shape != gt.shape or mask.shape != gt.shape or mask.dtype != bool:
        raise ValueError('Prediction/reference/boolean mask shapes must agree')
    if np.any(mask & ~(np.isfinite(pred) & (pred > 0) & np.isfinite(gt) & (gt > 0))):
        raise ValueError('Mask includes invalid depths')
    p = pred[calibration][mask[calibration]].astype(np.float64)
    g = gt[calibration][mask[calibration]].astype(np.float64)
    if p.size == 0:
        raise ValueError('Empty calibration support')
    scale = float(np.dot(p, g) / np.dot(p, p))
    per_frame = []
    squared, relative, count = 0., 0., 0
    for i in evaluation:
        pm = pred[i][mask[i]].astype(np.float64)
        gm = gt[i][mask[i]].astype(np.float64)
        if not pm.size:
            raise ValueError('Empty evaluation frame')
        error = scale * pm - gm
        sq = float(np.dot(error, error))
        rel = float(np.sum(np.abs(error) / gm))
        per_frame.append({'pixels':int(pm.size), 'rmse_m':float(np.sqrt(sq / pm.size)),
                          'absrel_percent':float(rel / pm.size * 100),
                          'diagnostic_scale':float(np.median(gm / pm))})
        squared += sq; relative += rel; count += pm.size
    scales = [x['diagnostic_scale'] for x in per_frame]
    return {'global_scale':scale, 'rmse_m':float(np.sqrt(squared / count)),
            'absrel_percent':float(relative / count * 100),
            'scale_cv_percent':float(np.std(scales) / np.mean(scales) * 100),
            'calibration_pixels':int(p.size), 'evaluation_pixels':int(count),
            'per_frame':per_frame}


def camera_frustum(extrinsic: np.ndarray, intrinsic: np.ndarray,
                   image_wh: tuple[int, int], size: float) -> np.ndarray:
    """Return center + four image-corner rays in the unscaled model world frame."""
    r, t = extrinsic[:, :3], extrinsic[:, 3]
    w, h = image_wh
    pixels = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, h-1, 1], [0, h-1, 1]])
    camera = np.vstack([np.zeros(3), (pixels @ np.linalg.inv(intrinsic).T) * size])
    return (camera - t) @ r
