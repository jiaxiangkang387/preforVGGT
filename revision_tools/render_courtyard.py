"""Render the actual Courtyard GLB and camera poses; CPU only, no geometry synthesis."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh
from review_math import camera_frustum


def main() -> None:
    """Write consistent offline stills, contact sheet, camera CSV and an orbit MP4."""
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    run=root/'outputs/eth3d_courtyard_n38_run01'
    cloud=trimesh.load(run/'reconstruction.glb',process=False)
    geometry=list(cloud.geometry.values())[0] if isinstance(cloud,trimesh.Scene) else cloud
    raw_points=np.asarray(geometry.vertices);colors=np.asarray(geometry.colors)[:,:3]
    # Display-only proper rotation: x right, z forward, -y up. No fitted metric scale.
    display=np.array([[1,0,0],[0,0,1],[0,-1,0]],dtype=float)
    assert np.isclose(np.linalg.det(display),1)
    points=raw_points@display.T
    low,high=np.percentile(points,[1,99],axis=0)
    target=(low+high)/2;radius=float(np.max(high-low)*.65)
    with np.load(run/'predictions.npz',allow_pickle=False) as p:
        ext=p['extrinsic'];intr=p['intrinsic'];ids=p['frame_ids'].tolist();h,w=p['images'].shape[-2:]
    centers=np.array([-e[:,:3].T@e[:,3] for e in ext])
    frusta=np.array([camera_frustum(e,k,(w,h),radius*.045) for e,k in zip(ext,intr)])@display.T
    pose_rows=[]
    for fid,e,k,c in zip(ids,ext,intr,centers):
        pose_rows.append({'frame_id':fid,**{f'c{axis}':float(v) for axis,v in zip('xyz',c)},
                          **{f'E{r}{col}':float(e[r,col]) for r in range(3) for col in range(4)},
                          **{f'K{r}{col}':float(k[r,col]) for r in range(3) for col in range(3)}})
    with (out/'camera_poses.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(pose_rows[0]));writer.writeheader();writer.writerows(pose_rows)
    # Contact sheet records every original input in the exact inference order.
    sheet=Image.new('RGB',(1760,900),'white');draw=ImageDraw.Draw(sheet)
    for i,fid in enumerate(ids):
        with Image.open(root/f'data/eth3d/courtyard/images/dslr_images_undistorted/{fid}.JPG') as im:
            im.thumbnail((214,150));x=(i%8)*220+3;y=(i//8)*180+3;sheet.paste(im,(x,y));draw.text((x,y+153),f'{i:02d}  {fid}',fill='black')
    sheet.save(out/'input_contact_sheet.png')

    def render(azimuth: float,elevation: float=18,size: tuple[int,int]=(1200,900),zoom:float=1.,cameras:bool=False) -> Image.Image:
        """Orthographic z-buffer; all GLB points, fixed display radius and RGB colors."""
        az,el=np.deg2rad([azimuth,elevation]);forward=np.array([np.cos(el)*np.sin(az),np.cos(el)*np.cos(az),-np.sin(el)])
        right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
        basis=np.stack([right,up,forward],axis=1)
        assert np.allclose(basis.T@basis,np.eye(3),atol=1e-10)
        width,height=size;scale=min(size)*zoom/(2*radius)
        def project(xyz: np.ndarray) -> np.ndarray:
            p=(xyz-target)@basis
            return np.column_stack([p[:,0]*scale+width/2,-p[:,1]*scale+height/2,p[:,2]])
        p=project(points);uv=np.rint(p[:,:2]).astype(int)
        inside=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        pixel=uv[inside,1]*width+uv[inside,0];depth=p[inside,2];color=colors[inside]
        order=np.lexsort((depth,pixel));pixel=pixel[order];color=color[order]
        first=np.r_[True,pixel[1:]!=pixel[:-1]]
        buf=np.full((width*height,3),245,dtype=np.uint8);buf[pixel[first]]=color[first]
        image=Image.fromarray(buf.reshape(height,width,3));d=ImageDraw.Draw(image)
        if cameras:
            for i,f in enumerate(frusta):
                q=project(f)[:,:2]
                for x,y in ((0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)):
                    d.line([tuple(q[x]),tuple(q[y])],fill=(14,96,225),width=2)
                x,y=q[0];d.ellipse((x-3,y-3,x+3,y+3),fill=(225,64,45))
                if i%4==0:d.text((x+5,y+3),str(i),fill=(16,45,110))
        return image

    # Four previews permit honest viewpoint selection; no points are edited between views.
    for az in (0,90,180,270):render(az).save(out/f'view_az{az}.png')
    azimuth=0
    overview=render(azimuth);overview.save(out/'courtyard_overview.png')
    detail=render(azimuth,zoom=1.8);detail.save(out/'courtyard_detail.png')
    render(azimuth,cameras=True).save(out/'courtyard_cameras.png')
    titled=Image.new('RGB',(1200,960),'white');titled.paste(overview,(0,0));ImageDraw.Draw(titled).text((24,920),'ETH3D Courtyard | VGGT-1B | 38 RGB inputs | colored point cloud | model-scale units',fill='black');titled.save(out/'courtyard_overview_captioned.png')
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','960x720','-framerate','12','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','20',str(out/'courtyard_orbit_25s.mp4')]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    for i in range(300):
        frame=render(azimuth+i*360/300,size=(960,720))
        d=ImageDraw.Draw(frame);d.rectangle((0,686,960,720),fill='white');d.text((12,696),'Actual VGGT output | 38 images | arbitrary scale | incomplete surfaces / floating points',fill='black')
        proc.stdin.write(frame.tobytes())
    proc.stdin.close();assert proc.wait()==0
    meta={'run':'eth3d_courtyard_n38_run01','geometry':'reconstruction.glb / world_points_from_depth',
          'points':len(points),'glb_sha256':hashlib.sha256((run/'reconstruction.glb').read_bytes()).hexdigest(),
          'display_rotation_rows':display.tolist(),'target_display_xyz':target.tolist(),'view_radius':radius,
          'radius_rule':'0.65 * maximum axis extent between global 1st and 99th point percentiles; points outside viewport can clip, GLB unchanged',
          'overview_azimuth_deg':azimuth,'elevation_deg':18,'projection':'orthographic z-buffer','detail_zoom':1.8,
          'camera_convention':'x_camera = R @ x_world + t; center=-R.T @ t; camera +Z forward; frusta converted to identical display frame',
          'point_filter':json.loads((run/'display_config.json').read_text()),'video':{'fps':12,'frames':300,'seconds':25,'size':[960,720]},
          'limits':'Colored point cloud, not mesh/3DGS; no texture synthesis, no holes filled, no metric scale or camera ground truth alignment. Calibration files were not inference inputs.'}
    (out/'render_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
