"""Fine-tune DETR with image labels and explicitly weak geometry boxes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader,Dataset

from camera_glasses.data.aspect_ratio import letterbox,original_box
from camera_glasses.experiments.records import append_jsonl,audit_splits,metrics,provenance,sha256,write_json
from camera_glasses.models.glasses_detr import build_model,image_scores,normalized
from camera_glasses.training.input_regions import now


def prepare(config):
    metadata=Path(config['view_cache'])/'metadata.json'
    source=json.loads(metadata.read_text())
    if source['source_manifest_sha256']!=config['dataset_manifest_sha256']:
        raise ValueError('Dataset identity changed')
    rows=source['rows'];size=config['image_size']
    audit=audit_splits({s:[r for r in rows if r['split']==s] for s in ['train','validation','test']})
    root=Path(config['prepared_cache']);root.mkdir(parents=True,exist_ok=True)
    identity=dict(metadata_sha256=sha256(metadata),size=size,version=1)
    if (root/'ready.json').exists():
        if json.loads((root/'ready.json').read_text())!=identity:raise ValueError('Prepared cache changed')
    else:
        pixels=np.lib.format.open_memmap(root/'pixels.npy',mode='w+',dtype=np.uint8,shape=(len(rows),3,size,size))
        masks=np.lib.format.open_memmap(root/'masks.npy',mode='w+',dtype=np.uint8,shape=(len(rows),size,size))
        boxes=np.zeros((len(rows),4),np.float32)
        def decode(pair):
            index,row=pair
            image=Image.open(row['path']).convert('RGB')
            if sha256(row['path'])!=row['image_sha256']:raise ValueError('Image file changed')
            rgb,t=letterbox(image,size);_,small=letterbox(image,224)
            mask=np.zeros((size,size),np.uint8)
            width=round(image.width*t['scale_x']);height=round(image.height*t['scale_y'])
            mask[t['top']:t['top']+height,t['left']:t['left']+width]=1
            b=None
            if row['geometry'] is not None:
                b=original_box(row['geometry']['roi'],small)
            if b is not None:
                x0,y0,x1,y1=b
                x0=x0*t['scale_x']+t['left'];x1=x1*t['scale_x']+t['left']
                y0=y0*t['scale_y']+t['top'];y1=y1*t['scale_y']+t['top']
                boxes[index]=[(x0+x1)/2/size,(y0+y1)/2/size,(x1-x0)/size,(y1-y0)/size]
            return index,rgb.transpose(2,0,1),mask
        with ThreadPoolExecutor(max_workers=8) as pool:
            for index,rgb,mask in pool.map(decode,enumerate(rows)):
                pixels[index]=rgb;masks[index]=mask
        pixels.flush();masks.flush();np.save(root/'boxes.npy',boxes)
        write_json(root/'ready.json',identity)
    return rows,audit,identity


class Cached(Dataset):
    def __init__(self,config,rows,split,require_boxes=False):
        root=Path(config['prepared_cache'])
        self.pixels=np.load(root/'pixels.npy',mmap_mode='r')
        self.masks=np.load(root/'masks.npy',mmap_mode='r')
        self.boxes=np.load(root/'boxes.npy')
        self.rows=rows
        self.indices=[i for i,r in enumerate(rows) if r['split']==split and (not require_boxes or self.boxes[i,2]>0)]
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        i=self.indices[index]
        return self.pixels[i].copy(),self.masks[i].copy(),self.boxes[i].copy(),self.rows[i]['label'],i


def loader(data,config,train=False):
    return DataLoader(data,batch_size=config['batch_size'] if train else config['eval_batch_size'],shuffle=train,num_workers=4,pin_memory=True,persistent_workers=True)


@torch.no_grad()
def evaluate(model,data,config,output=None):
    model.eval();labels=[];predictions=[];total=0.;count=0;records=[];ious=[]
    for pixels,mask,targets,truth,indices in loader(data,config):
        pixels=pixels.cuda(non_blocking=True);mask=mask.cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(pixel_values=normalized(pixels),pixel_mask=mask)
        score,logits,boxes,objectness=image_scores(out.logits,out.pred_boxes)
        loss=torch.nn.functional.cross_entropy(logits,truth.cuda(),reduction='sum')
        total+=loss.item();count+=len(truth);labels.extend(truth.tolist());predictions.extend((score>=.5).long().cpu().tolist())
        for j,i in enumerate(indices.tolist()):
            row=data.rows[i]
            record=dict(sample_id=row['sample_id'],truth=int(truth[j]),camera_probability=float(score[j]),prediction=int(score[j]>=.5),objectness=float(objectness[j]),box_cxcywh=boxes[j].cpu().tolist())
            if targets[j,2]>0:
                a=boxes[j].cpu();b=targets[j]
                alo=a[:2]-a[2:]/2;ahi=a[:2]+a[2:]/2;blo=b[:2]-b[2:]/2;bhi=b[:2]+b[2:]/2
                intersection=(torch.minimum(ahi,bhi)-torch.maximum(alo,blo)).clamp(min=0).prod().item()
                union=a[2:].prod().item()+b[2:].prod().item()-intersection
                record['pseudo_box_iou']=intersection/max(union,1e-12);ious.append(record['pseudo_box_iou'])
            records.append(record)
    result=metrics(labels,predictions,total/count)
    result['weak_box_agreement']=dict(n=len(ious),mean_iou=float(np.mean(ious)),fraction_iou50=float(np.mean(np.array(ious)>=.5)),human_ground_truth=False)
    if output:
        with Path(output).open('w') as stream:
            for r in records:stream.write(json.dumps(r)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'status.json',dict(state='running',started_at=now()))
    try:
        torch.set_num_threads(6);torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        write_json(root/'config.json',config)
        record=provenance(config);record.update(torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name())
        write_json(root/'provenance.json',record)
        rows,audit,identity=prepare(config);write_json(root/'data-audit.json',dict(audit=audit,cache_identity=identity))
        data={s:Cached(config,rows,s) for s in ['train','validation','test']}
        train=Cached(config,rows,'train',True);batches=loader(train,config,True)
        write_json(root/'training-coverage.json',dict(n_train=len(data['train']),n_with_weak_boxes=len(train),excluded_from_optimization=len(data['train'])-len(train),evaluation_keeps_all_images=True,box_ground_truth='automatic face-landmark ROI; not human annotations'))
        model=build_model(config).cuda()
        groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and ('backbone' in n)==backbone],lr=config['lr_backbone'] if backbone else config['lr']) for backbone in [False,True]]
        optimizer=torch.optim.AdamW(groups,weight_decay=config['weight_decay'])
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=6,gamma=.1)
        best=None;best_epoch=0;step=0;started=time.time()
        for epoch in range(1,config['epochs']+1):
            model.train();running=0.;seen=0
            for pixels,mask,box,label,indices in batches:
                pixels=pixels.cuda(non_blocking=True);mask=mask.cuda(non_blocking=True);box=box.cuda();label=label.cuda()
                flip=torch.rand(len(pixels),device='cuda')<.5
                pixels[flip]=pixels[flip].flip(-1);mask[flip]=mask[flip].flip(-1);box[flip,0]=1-box[flip,0]
                targets=[dict(class_labels=label[j:j+1],boxes=box[j:j+1]) for j in range(len(label))]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=model(pixel_values=normalized(pixels),pixel_mask=mask,labels=targets);loss=out.loss
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.1);optimizer.step()
                step+=1;running+=loss.item()*len(label);seen+=len(label)
                append_jsonl(root/'steps.jsonl',dict(epoch=epoch,step=step,loss=loss.item(),lr=optimizer.param_groups[0]['lr']))
                if step%100==0:print(f'epoch={epoch} step={step} detection_loss={loss.item():.4f} seconds={time.time()-started:.1f}',flush=True)
            scheduler.step()
            for split in ['train','validation']:
                result=evaluate(model,data[split],config)
                append_jsonl(root/'metrics.jsonl',dict(epoch=epoch,step=step,split=split,optimization_detection_loss=running/seen,**result))
                if split=='validation':
                    key=(result['macro_f1'],-result['false_positive_rate'],-result['loss'])
                    if best is None or key>best:
                        best=key;best_epoch=epoch
                        torch.save(dict(model=model.state_dict(),config=config,best_epoch=epoch),root/'checkpoint.pt')
                    print(f'epoch={epoch} val_f1={result["macro_f1"]:.5f} fpr={result["false_positive_rate"]:.5f} seconds={time.time()-started:.1f}',flush=True)
            append_jsonl(root/'weight_norms.jsonl',dict(epoch=epoch,layers={n:float(p.detach().float().norm()) for n,p in model.named_parameters() if p.requires_grad}))
        checkpoint=torch.load(root/'checkpoint.pt',map_location='cpu',weights_only=True);model.load_state_dict(checkpoint['model'])
        final={}
        for split in ['train','validation','test']:
            final[split]=evaluate(model,data[split],config,root/f'{split}-predictions.jsonl');write_json(root/f'{split}-final.json',final[split])
        append_jsonl(root/'metrics.jsonl',dict(split='test',epoch=best_epoch,step=step,evaluation='final_selected_checkpoint',**final['test']))
        write_json(root/'summary.json',dict(method='weak_box_detr',best_epoch=best_epoch,threshold=.5,selection='validation macro-F1; ties: lower FPR then lower classification loss',final=final,checkpoint_sha256=sha256(root/'checkpoint.pt'),classification='most confident nonbackground query, conditional two-class probability',weak_box_supervision=True,human_box_ground_truth=False,independent_real_video_test=False,jetson_validation='pending',max_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
        write_json(root/'status.json',dict(state='completed',finished_at=now(),elapsed_seconds=time.time()-started))
    except BaseException as error:
        write_json(root/'status.json',dict(state='failed',finished_at=now(),error_type=type(error).__name__,error=str(error)))
        raise


if __name__=='__main__':main()
