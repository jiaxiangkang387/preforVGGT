"""Inventory official Courtyard inputs and freeze an ordered 38-view manifest."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image


def sha256(path: Path) -> str:
    """Hash a file without loading an archive into memory."""
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a new frozen UTF-8 CSV, refusing accidental replacement."""
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    """Decode every source image before producing a manifest for the selected host."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--execution-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    data = root/'data/eth3d/courtyard'
    images = sorted((data/'images/dslr_images_undistorted').glob('*.JPG'))
    assert len(images) == 38, len(images)
    inventory, order, manifest = [], [], []
    for i, path in enumerate(images):
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        relative = path.relative_to(data.parent).as_posix()
        digest = sha256(path)
        inventory.append(dict(official_relative_path=relative, file_name=path.name,
                              width=width, height=height, bytes=path.stat().st_size,
                              sha256=digest, included_in_run=True))
        order.append(dict(input_index=i, frame_id=path.stem, official_relative_path=relative,
                          file_sha256=digest, width=width, height=height,
                          included_reason='All 38 official views; ascending original filename'))
        manifest.append(dict(frame_id=path.stem, rgb_timestamp=str(i), depth_timestamp='',
                             rgb_path=str(args.execution_root/'data/eth3d'/relative),
                             depth_path='', time_difference='', role='context'))
    write_csv(data/'image_inventory.csv', inventory)
    write_csv(root/'manifests/input_order.csv', order)
    write_csv(root/'manifests/manifest_eth3d_courtyard.csv', manifest)
    archive = root/'data/eth3d/courtyard_dslr_undistorted.7z'
    provenance = dict(dataset='ETH3D high-resolution multi-view training / courtyard',
        source_url='https://www.eth3d.net/data/courtyard_dslr_undistorted.7z',
        dataset_page='https://www.eth3d.net/datasets',
        documentation='https://www.eth3d.net/documentation',
        downloaded_on='2026-12-07', verified_at_utc=datetime.now(timezone.utc).isoformat(),
        archive_relative_path='../courtyard_dslr_undistorted.7z', archive_bytes=archive.stat().st_size,
        archive_sha256=sha256(archive), checksum_type='Locally computed, not an official checksum',
        image_count=len(images), all_images_decoded=True,
        calibration_files=[p.relative_to(data).as_posix() for p in sorted((data/'dslr_calibration_undistorted').glob('*'))],
        inference_inputs='Undistorted RGB only; official calibration is archival reference only',
        manifest_sha256=sha256(root/'manifests/manifest_eth3d_courtyard.csv'))
    (data/'data_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (root/'manifests/courtyard_protocol.md').write_text('''# Courtyard protocol v2.0

Use all 38 official undistorted JPEGs in ascending original filename order, frozen before inference.
frame_id is the original filename stem. rgb_timestamp is a 0-based sorting placeholder, NOT capture time.
depth_timestamp, depth_path and time_difference are empty. This is a static multi-view set, not a trajectory.
Original VGGT-1B, pinned source/weight; BF16, seed 42, crop preprocessing, 1 warmup + 1 measured forward.
Actual tensor dimensions and per-image resize/crop/padding are recorded by run_vggt.py in config.json.
Raw model scale is retained. No TUM scale, GT pose alignment or ETH3D laser metric is applied.
The manifest records the temporary execution host's absolute paths; replace the project-root prefix
with the unpacked package root to locate data/eth3d/courtyard/images/dslr_images_undistorted/*.JPG.
All raw inputs and final outputs will also reside in the authoritative 140 project.
''', encoding='utf-8')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
