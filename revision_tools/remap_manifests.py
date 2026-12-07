"""Create relocated manifests while preserving all frozen source files and frame IDs."""
from __future__ import annotations
import argparse,csv
from pathlib import Path

def main()->None:
    """Map only paths containing /data/ into the extracted portable project root."""
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    root=a.root.resolve();a.output.mkdir(parents=True,exist_ok=True)
    for source in sorted((root/'manifests').glob('manifest_*.csv')):
        with source.open(encoding='utf-8',newline='') as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        for row in rows:
            for key in ('rgb_path','depth_path'):
                if row.get(key):
                    mapped=root/'data'/row[key].replace('\\','/').split('/data/',1)[1]
                    if not mapped.is_file():raise FileNotFoundError(mapped)
                    row[key]=str(mapped)
        with (a.output/source.name).open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        print(source.name,len(rows))

if __name__=='__main__':main()
