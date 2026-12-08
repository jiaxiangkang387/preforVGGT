"""Read actual saved arrays, colors, inputs and video; do not infer success from filenames."""
from __future__ import annotations
import argparse,csv,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh


def sha256(path:Path)->str:
    """Hash a file without loading large NPZ archives into memory."""
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main()->None:
    """Fail if a run contract, portable data mapping, camera or media check fails."""
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--video-backend',choices=('ffmpeg','opencv'),default='ffmpeg',help='OpenCV provides full decoding when ffprobe/ffmpeg are unavailable')
    a=ap.parse_args()
    root=a.root.resolve();results=[]
    required={'frame_ids','rgb_timestamps','image_paths','extrinsic','intrinsic','depth','depth_conf','images','world_points','world_points_conf','world_points_from_depth'}
    for name in ('e0','tum_10','tum_20','tum_40','eth3d_courtyard_n38_run01'):
        run=root/'outputs'/name;rows=list(csv.DictReader((run/'manifest.csv').open()))
        config=json.loads((run/'config.json').read_text());display=json.loads((run/'display_config.json').read_text())
        assert all((run/f).is_file() for f in ('predictions.npz','manifest.csv','config.json','inference.log','performance.csv','performance.json','reconstruction.glb','display_config.json'))
        with np.load(run/'predictions.npz',allow_pickle=False) as p:
            assert required<=set(p.files)
            assert p['frame_ids'].dtype.kind=='U'
            assert p['frame_ids'].tolist()==[r['frame_id'] for r in rows]
            assert len(rows)==config['frame_count']
            for key in p.files:
                assert len(p[key])==len(rows),(name,key)
                if p[key].dtype.kind=='f':assert np.isfinite(p[key]).all(),(name,key)
            for row in rows:
                for field in ('rgb_path','depth_path'):
                    if not row.get(field):continue
                    source=row[field];relative=source.split('/data/',1)[1]
                    with Image.open(root/'data'/relative) as im:im.load()
            # Test camera convention against depth-unprojected points at valid pixel locations.
            errors=[]
            for i in (0,len(rows)-1):
                e=p['extrinsic'][i].astype(float);k=p['intrinsic'][i].astype(float);d=p['depth'][i,...,0]
                ys,xs=np.where(np.isfinite(d)&(d>0));selection=np.linspace(0,len(ys)-1,100).astype(int);ys,xs=ys[selection],xs[selection]
                cam=np.column_stack([xs,ys,np.ones(len(xs))])@np.linalg.inv(k).T*d[ys,xs,None]
                reconstructed=(cam-e[:,3])@e[:,:3]
                errors.append(float(np.max(np.abs(reconstructed-p['world_points_from_depth'][i,ys,xs]))))
            assert max(errors)<1e-4,(name,errors)
        scene=trimesh.load(run/'reconstruction.glb',process=False);geo=list(scene.geometry.values())[0] if isinstance(scene,trimesh.Scene) else scene
        assert np.isfinite(geo.vertices).all();assert len(geo.vertices)==display['exported_points'];assert geo.colors.shape[0]==len(geo.vertices)
        assert len(np.unique(np.asarray(geo.colors)[:,:3],axis=0))>100
        results.append({'run':name,'frames':len(rows),'all_11_fields_read':True,'all_source_images_decoded':True,
                        'glb_colored_points':len(geo.vertices),'camera_unprojection_max_error':max(errors),
                        'sha256':{f:sha256(run/f) for f in ('predictions.npz','reconstruction.glb','manifest.csv','config.json')}})
    video=root/'revisions/v2_20261207/courtyard_media/courtyard_orbit_25s.mp4'
    if a.video_backend=='ffmpeg':
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames','-show_entries','format=duration,size','-of','json',str(video)]))
        assert abs(float(probe['format']['duration'])-25)<.01 and int(probe['streams'][0]['nb_frames'])==300
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(video),'-f','null','-'],check=True,stdin=subprocess.DEVNULL)
    else:
        import cv2
        capture=cv2.VideoCapture(str(video))
        if not capture.isOpened():raise ValueError(f'Cannot open video: {video}')
        fps=capture.get(cv2.CAP_PROP_FPS);decoded=0
        declared=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        size=[int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        try:
            while True:
                ok,frame=capture.read()
                if not ok:break
                assert frame.shape[:2]==(size[1],size[0])
                decoded+=1
        finally:capture.release()
        assert fps>0 and decoded==declared==300 and abs(decoded/fps-25)<.01
        probe={'backend':'opencv','version':cv2.__version__,'decoded_frames':decoded,'fps':fps,
               'duration_seconds':decoded/fps,'width':size[0],'height':size[1],'bytes':video.stat().st_size}
    report={'passed':True,'runs':results,'video':probe,'video_backend':a.video_backend,'full_video_decode':'passed',
            'interactive_playback':'Not checked by this command; GUI playback is a separate check.',
            'human_receipts':'Pending; automated evidence is not Wang/Lu sign-off.'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'runs':len(results),'video_frames':300,'human_playback_pending':True}))


if __name__=='__main__':main()
