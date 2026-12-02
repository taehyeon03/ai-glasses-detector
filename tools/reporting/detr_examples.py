"""Private scientific illustrations of DETR boxes and coarse perturbations."""
import argparse
import json
from pathlib import Path

from PIL import Image,ImageDraw

from camera_glasses.evaluation.detr_geometry import source_box as to_source_box


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--review',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path(args.run);review=Path(args.review);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    from camera_glasses.data.source_permissions import assert_picture_manifest
    assert_picture_manifest(json.loads((root/'source-manifest.json').read_text()))
    summary=json.loads((root/'summary.json').read_text());peaks={r['sample_id']:r for r in summary['coarse_peaks']}
    designs={r['sample_id']:r for r in json.loads((root/'design.json').read_text())['records']}
    originals={}
    for line in (root/'predictions.jsonl').open():
        r=json.loads(line)
        if r['name']=='original':originals[r['sample_id']]=r
    tiles=[]
    for sid,r in originals.items():
        if r['view']!='frontal_or_nearfrontal':continue
        rgb=Image.open(review/(sid+'.png')).convert('RGB')
        source_box=designs[sid].get('input_source_box')
        input_image=rgb.crop(tuple(source_box)) if source_box is not None else rgb
        # DETR post-processing scales normalized output boxes to the unpadded
        # image dimensions, as in its official target_sizes convention.
        origin=(round(source_box[0]),round(source_box[1])) if source_box is not None else (0,0)
        box=to_source_box(r['selected_box_cxcywh'],input_image.size,origin)
        tile=Image.new('RGB',(600,360),'white');scale=min(590/rgb.width,280/rgb.height)
        resized=rgb.resize((round(rgb.width*scale),round(rgb.height*scale)));tile.paste(resized,(5,30));draw=ImageDraw.Draw(tile)
        condition='full frame' if summary.get('input_zoom_factor') is None else f'zoom {summary["input_zoom_factor"]}'
        draw.text((5,3),r['case_id']+'; '+condition,fill='black')
        for b,color in [(box,'#00bfc4'),(peaks[sid]['box'],'#e3002b')]:
            if b:draw.rectangle([5+b[0]*scale,30+b[1]*scale,5+b[2]*scale,30+b[3]*scale],outline=color,width=3)
        draw.text((5,315),f'Provisional class={r["label"]}; camera p={r["probability"]:.3f}',fill='black')
        draw.text((5,330),f'Selected correct-class drop={100*peaks[sid]["selected_mean_drop"]:+.2f} pp',fill='#e3002b')
        draw.text((5,345),'Cyan: DETR box; red: exploratory coarse removal',fill='black')
        tiles.append(tile)
    canvas=Image.new('RGB',(1200,360*((len(tiles)+1)//2)),(235,235,235))
    for i,tile in enumerate(tiles):canvas.paste(tile,(600*(i%2),360*(i//2)))
    canvas.save(output/'detr-frontal-examples.jpg',quality=95)


if __name__=='__main__':main()
