"""Prepare fixed central crops for visual review without displaying model scores."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.matched_regions import crop_layouts
from camera_glasses.experiments.records import write_json,sha256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    review=Path(config['matched_video_cache'])/'review'
    metadata=json.loads((review/'metadata.json').read_text())['rows'];rows=[]
    for index,row in enumerate(metadata):
        record=dict(index=index,sample_id=row['sample_id'],case_id=row['case_id'],time=row['time'],label=row['label'],
                    rgb_sha256=row['rgb_sha256'])
        if row['geometry'] is None:record['state']='geometry_missing';rows.append(record);continue
        with Image.open(row['path']) as original:image=original.convert('RGB')
        if hashlib.sha256(np.asarray(image).tobytes()).hexdigest()!=row['rgb_sha256']:raise ValueError('Image changed')
        _,transform=letterbox(image,224)
        layouts,valid,_,boxes=crop_layouts(image,row['geometry'],transform,row['sample_id'])
        if not valid[1]:record['state']='bridge_missing';rows.append(record);continue
        pixels=layouts['anatomical'][1].transpose(1,2,0)
        Image.fromarray(pixels).save(root/f'{index:02d}.png')
        record.update(state='prepared',crop_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),crop_box=boxes['anatomical'][1])
        rows.append(record)
    write_json(root/'metadata.json',dict(rows=rows,source_metadata_sha256=sha256(review/'metadata.json'),
                                       model_scores_shown=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for page in range((len(rows)+11)//12):
        figure,axes=plt.subplots(3,4,figsize=(13,10))
        for axis,row in zip(axes.flat,rows[page*12:(page+1)*12]):
            if row['state']=='prepared':axis.imshow(Image.open(root/f"{row['index']:02d}.png"))
            axis.set_title(f"{row['index']:02d}: {row['case_id']}\n{row['time']}s",fontsize=8)
            axis.set_xticks([0,28,56,84,111]);axis.set_yticks([0,28,56,84,111]);axis.grid(alpha=.3)
        for axis in list(axes.flat)[len(rows[page*12:(page+1)*12]):]:axis.axis('off')
        figure.suptitle('Central input crops; model scores hidden; pixel coordinates 0-111')
        figure.tight_layout();figure.savefig(root/f'contact-{page}.png',dpi=150);plt.close(figure)


if __name__=='__main__':main()
