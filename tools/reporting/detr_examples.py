"""Private scientific illustrations of DETR boxes and coarse perturbations."""
import argparse
import json
from pathlib import Path

from PIL import Image,ImageDraw

from camera_glasses.data.aspect_ratio import letterbox,original_box


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--review',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path(args.run);review=Path(args.review);output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    summary=json.loads((root/'summary.json').read_text());peaks={r['sample_id']:r for r in summary['coarse_peaks']}
    originals={}
    for line in (root/'predictions.jsonl').open():
        r=json.loads(line)
        if r['name']=='original':originals[r['sample_id']]=r
    tiles=[]
    for sid,r in originals.items():
        if r['view']!='frontal_or_nearfrontal':continue
        rgb=Image.open(review/(sid+'.png')).convert('RGB');_,transform=letterbox(rgb,320)
        cx,cy,w,h=r['selected_box_cxcywh'];box=original_box([(cx-w/2)*320,(cy-h/2)*320,(cx+w/2)*320,(cy+h/2)*320],transform)
        tile=Image.new('RGB',(600,360),'white');scale=min(590/rgb.width,280/rgb.height)
        resized=rgb.resize((round(rgb.width*scale),round(rgb.height*scale)));tile.paste(resized,(5,30));draw=ImageDraw.Draw(tile)
        draw.text((5,3),r['case_id'],fill='black')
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
