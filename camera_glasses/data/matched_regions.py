"""Match source-pixel dimensions and encoder input budget across crop layouts."""
import hashlib
import itertools

import numpy as np
from PIL import Image

from camera_glasses.data.image_transforms import PARTS, add_bridge_region
from camera_glasses.data.aspect_ratio import original_box

LAYOUTS = ['anatomical', 'uniform', 'random_17', 'random_29', 'random_43']


def intersection(boxes):
    if not boxes:
        return 0
    return max(0,min(b[2] for b in boxes)-max(b[0] for b in boxes))*max(0,min(b[3] for b in boxes)-max(b[1] for b in boxes))


def union_area(boxes):
    boxes=[box for box in boxes if box is not None]
    return sum((-1)**(count+1)*intersection(group) for count in range(1,len(boxes)+1)
               for group in itertools.combinations(boxes,count))


def matched_boxes(info,transform,key):
    if info is None:
        return {name:[None]*3 for name in LAYOUTS},dict(fallbacks=[])
    regions=add_bridge_region(info)['regions']
    def mapped(box):
        result=original_box(box,transform)
        if result is None:return None
        result=list(map(round,result))
        return result if result[2]>result[0] and result[3]>result[1] else None
    reference=[mapped(regions[name]) for name in PARTS]
    usable=[box for box in reference if box is not None]
    if not usable:
        return {name:[None]*3 for name in LAYOUTS},dict(fallbacks=[])
    roi=mapped(info['roi'])
    all_boxes=usable+([roi] if roi is not None else [])
    envelope=[min(b[0] for b in all_boxes),min(b[1] for b in all_boxes),
              max(b[2] for b in all_boxes),max(b[3] for b in all_boxes)]
    x0,y0,x1,y1=envelope
    result=dict(anatomical=reference)
    uniform=[]
    for index,box in enumerate(reference):
        if box is None:
            uniform.append(None);continue
        width,height=box[2]-box[0],box[3]-box[1]
        x=int(np.clip(round(x0+(index+.5)*(x1-x0)/3-width/2),x0,x1-width))
        y=int(np.clip(round((y0+y1-height)/2),y0,y1-height))
        uniform.append([x,y,x+width,y+height])
    result['uniform']=uniform
    fallbacks=[]
    if union_area(uniform)<union_area(reference):
        result['uniform']=[None if b is None else list(b) for b in reference]
        fallbacks.append('uniform')
    for seed in [17,29,43]:
        name=f'random_{seed}'
        digest=hashlib.sha256(f'{seed}:{key}'.encode()).digest()
        generator=np.random.default_rng(int.from_bytes(digest[:8],'little'))
        for _ in range(256):
            proposed=[]
            for box in reference:
                if box is None:proposed.append(None);continue
                width,height=box[2]-box[0],box[3]-box[1]
                x=int(generator.integers(x0,x1-width+1));y=int(generator.integers(y0,y1-height+1))
                proposed.append([x,y,x+width,y+height])
            if union_area(proposed)>=union_area(reference):
                result[name]=proposed;break
        else:
            result[name]=[None if b is None else list(b) for b in reference]
            fallbacks.append(name)
    for name,boxes in result.items():
        for before,after in zip(reference,boxes):
            if before is None:
                assert after is None
            else:
                assert after[2]-after[0]==before[2]-before[0]
                assert after[3]-after[1]==before[3]-before[1]
    return result,dict(fallbacks=fallbacks,envelope=envelope,
                       unique_areas={name:union_area(boxes) for name,boxes in result.items()})


def crop_layouts(image,info,transform,key):
    boxes,audit=matched_boxes(info,transform,key)
    result={}
    for name,items in boxes.items():
        array=np.zeros((3,3,112,112),dtype=np.uint8)
        valid=np.zeros(3,dtype=np.float32)
        for index,box in enumerate(items):
            if box is not None:
                array[index]=np.asarray(image.crop(box).resize((112,112),Image.Resampling.BILINEAR)).transpose(2,0,1)
                valid[index]=1
        result[name]=array
    return result,valid,audit,boxes
