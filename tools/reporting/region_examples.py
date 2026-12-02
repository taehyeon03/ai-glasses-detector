"""Draw private source illustrations; never place these images in public Git."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--review',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(args.run);review=Path(args.review);output=Path(args.output)
    from camera_glasses.data.source_permissions import assert_picture_manifest
    assert_picture_manifest(json.loads((root/'source-manifest.json').read_text()))
    output.mkdir(parents=True,exist_ok=True)
    designs=json.loads((root/'design.json').read_text())['records']
    values=defaultdict(list);boxes={}
    for line in (root/'predictions.jsonl').open():
        r=json.loads(line)
        if r['name']=='grid' and r['scale']==0:
            key=(r['sample_id'],r['kind'],r['region'],r['ix'],r['iy'])
            values[key].append(r['correct_probability_drop'])
            boxes[key]=r['box']
    examples=[]
    for d in designs:
        if d['label']!=1 or d['view']!='frontal_or_nearfrontal':continue
        sid=d['sample_id'];crops=[c for c in d['crops'] if c]
        rgb=Image.open(review/(sid+'.png')).convert('RGB')
        x0=max(0,int(min(c[0] for c in crops))-20);y0=max(0,int(min(c[1] for c in crops))-20)
        x1=min(rgb.width,int(max(c[2] for c in crops))+20);y1=min(rgb.height,int(max(c[3] for c in crops))+20)
        tile=Image.new('RGB',(600,240),'white')
        patch=rgb.crop((x0,y0,x1,y1));scale=min(590/patch.width,170/patch.height)
        patch=patch.resize((round(patch.width*scale),round(patch.height*scale)))
        tile.paste(patch,(5,30));draw=ImageDraw.Draw(tile)
        draw.text((5,4),f'{d["case_id"]}  t={d["time"]:.1f}',fill='black')
        selected={}
        for i,(kind,color) in enumerate([('max_prototype','#e3002b'),('mean_linear','#006aff')]):
            keys=[key for key in values if key[:2]==(sid,kind)]
            best=max(keys,key=lambda key:np.mean(values[key]))
            b=boxes[best];drop=100*float(np.mean(values[best]))
            coords=[5+(b[0]-x0)*scale,30+(b[1]-y0)*scale,5+(b[2]-x0)*scale,30+(b[3]-y0)*scale]
            draw.rectangle(coords,outline=color,width=3)
            draw.text((5,205+15*i),f'{kind}: selected drop {drop:+.2f} pp',fill=color)
            selected[kind]=dict(box=b,drop_pp=drop,region=best[2])
        examples.append((tile,dict(sample_id=sid,case_id=d['case_id'],time=d['time'],selected=selected)))
    canvas=Image.new('RGB',(1200,240*((len(examples)+1)//2)),(235,235,235))
    for i,(tile,record) in enumerate(examples):canvas.paste(tile,(600*(i%2),240*(i//2)))
    canvas.save(output/'frontal-hotspots.jpg',quality=94)
    (output/'hotspot-selections.json').write_text(json.dumps(dict(exploratory=True,selection='Highest same-grid drop over both fills and five seeds. No independent validation.',records=[r for _,r in examples]),indent=2)+'\n')


if __name__=='__main__':main()
