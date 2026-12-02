"""Run a small, explicitly weakly supervised distillation study."""
import argparse
import gc
import json
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime,timezone

import numpy as np
import torch
import torch.nn.functional as F

from camera_glasses.models.part_prototypes import EvidenceStudent,PartMIL,feature_loss
from camera_glasses.training.mobilenet import normalize,norms
from camera_glasses.training.dino_classifier import plot_confusion,plot_history
from camera_glasses.experiments.records import append_jsonl,metrics,provenance,sha256,write_json
from tools.experiments.validate_run import validate


def augment(images):
    x=images.float()/255
    brightness=.75+.5*torch.rand((len(x),1,1,1),device=x.device)
    contrast=.75+.5*torch.rand((len(x),1,1,1),device=x.device)
    mean=x.mean((2,3),keepdim=True)
    x=(x-mean)*contrast+mean
    x=x*brightness
    if torch.rand((),device=x.device).item()<.5:
        x=F.avg_pool2d(x,2)
        x=F.interpolate(x,size=images.shape[-2:],mode='nearest')
    x=x+.01*torch.randn_like(x)
    return (x.clamp(0,1)*255).round().to(torch.uint8)


@torch.no_grad()
def teacher_cache(config,inputs):
    path=Path(config['teacher_cache'])
    identity=dict(metadata_sha256=sha256(Path(config['view_cache'])/'metadata.json'),
                  parts_metadata_sha256=sha256(Path(config['part_cache'])/'metadata.json'),
                  weights_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),
                  revision=config['teacher_revision'],input_sizes=[224,112],grid=4,feature_dtype='float32')
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['identity']!=identity:raise ValueError('Teacher cache mismatch')
        return saved['tokens'].cuda(),identity,saved['teacher_parameters']
    from transformers import AutoModel
    teacher=AutoModel.from_pretrained(config['teacher_dir'],local_files_only=True,attn_implementation='eager').cuda().eval()
    teacher.requires_grad_(False)
    count=len(inputs['global']);tokens=torch.empty((count,4,16,384),dtype=torch.float32)
    def encode(images):
        sequence=teacher(normalize(images)).last_hidden_state[:,1:]
        side=int(sequence.shape[1]**.5)
        return F.adaptive_avg_pool2d(sequence.transpose(1,2).reshape(len(images),384,side,side),(4,4)).flatten(2).transpose(1,2)
    for begin in range(0,count,64):
        end=min(begin+64,count);n=end-begin
        first=encode(inputs['global'][begin:end])[:,None]
        local=encode(inputs['parts'][begin:end].reshape(n*3,3,112,112)).reshape(n,3,16,384)
        tokens[begin:end]=torch.cat([first,local],dim=1).cpu().float()
        if begin%1024==0:print(f'teacher cache {end}/{count}',flush=True)
    parameters=sum(v.numel() for v in teacher.parameters())
    torch.save(dict(tokens=tokens,identity=identity,teacher_parameters=parameters),path)
    del teacher;torch.cuda.empty_cache()
    return tokens.cuda(),identity,parameters


@torch.no_grad()
def student_cache(network,inputs,batch_size):
    network.eval()
    result=torch.empty((len(inputs['global']),4,16,576),device='cuda',dtype=torch.float32)
    for begin in range(0,len(result),batch_size):
        ids=slice(begin,begin+batch_size)
        result[ids]=network.tokens(inputs['global'][ids],inputs['parts'][ids]).float()
    return result


def batch_logits(network,inputs,ids,cached=None,training=False):
    if cached is not None:
        head=getattr(network,'head',network)
        return head(cached[ids].float(),inputs['valid'][ids])
    images=inputs['global'][ids];parts=inputs['parts'][ids]
    if training:
        images=augment(images)
        shape=parts.shape
        parts=augment(parts.flatten(0,1)).reshape(shape)
    return network(images,parts,None,inputs['valid'][ids])


@torch.no_grad()
def evaluate(network,inputs,labels,ids,cached,batch_size):
    network.eval();logits=[]
    for batch in ids.split(batch_size):
        logits.append(batch_logits(network,inputs,batch,cached).float())
    logits=torch.cat(logits);prob=logits.softmax(1)[:,1];pred=(prob>=.5).long()
    return metrics(labels[ids].tolist(),pred.tolist(),F.cross_entropy(logits,labels[ids]).item()),prob.tolist(),pred.tolist()


def distill(network,inputs,teacher,train_ids,config,run):
    network.head.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in network.parameters() if p.requires_grad],lr=config['lr_backbone'],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda');step=0
    for epoch in range(1,config['distill_epochs']+1):
        network.train();total=0.;count=0;started=time.time()
        shuffled=train_ids[torch.randperm(len(train_ids),device='cuda')]
        for ids in shuffled.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            images=augment(inputs['global'][ids]);parts=inputs['parts'][ids]
            parts=augment(parts.flatten(0,1)).reshape(parts.shape)
            with torch.autocast('cuda',dtype=torch.float16):
                prediction=network.distill_projection(network.tokens(images,parts))
                loss=feature_loss(prediction,teacher[ids],inputs['valid'][ids])
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            step+=1;total+=loss.item()*len(ids);count+=len(ids)
            append_jsonl(run/'representation-steps.jsonl',dict(epoch=epoch,step=step,loss=loss.item(),split='train'))
        append_jsonl(run/'representation.jsonl',dict(epoch=epoch,step=step,split='train',n=count,
            feature_loss=total/count,seconds=time.time()-started,labels_used=False))
        print(f'distill epoch {epoch}: loss={total/count:.4f}',flush=True)
    torch.save(network.state_dict(),run/'representation.pt')
    del optimizer,scaler
    network.requires_grad_(False);network.head.requires_grad_(True)
    return step


def train_condition(config,run,inputs,labels,splits,metadata,teacher,teacher_identity,teacher_parameters,network_factory=None):
    seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    condition=config['condition'];teacher_mode=condition=='dinov2_frozen_mil'
    network=(network_factory() if network_factory is not None else PartMIL(384) if teacher_mode else EvidenceStudent()).cuda()
    if not teacher_mode:network.distill_projection.requires_grad_(False)
    meta=provenance(config);meta.update(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),teacher=teacher_identity)
    write_json(run/'provenance.json',meta)
    (run/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    write_json(run/'data-audit.json',dict(audit=metadata['audit'],source_manifest_sha256=metadata['source_manifest_sha256'],
        teacher_cache=teacher_identity,confirmed_aperture_annotations=0,test_used_for_selection=False))
    step=0
    if condition=='distilled_frozen_mil':
        network.distill_projection.requires_grad_(True)
        step=distill(network,inputs,teacher,splits['train'],config,run)
    elif condition=='imagenet_frozen_mil':
        network.requires_grad_(False);network.head.requires_grad_(True)
    cached=teacher if teacher_mode else None
    if condition in ['imagenet_frozen_mil','distilled_frozen_mil']:
        cached=student_cache(network,inputs,config['eval_batch_size'])
    write_json(run/'model.json',dict(condition=condition,
        parameters=sum(p.numel() for p in network.parameters())+(teacher_parameters if teacher_mode else 0),
        trainable_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad),
        teacher_inference_required=teacher_mode,supervision='image classes only; class-associated patch scores, not lens ground truth'))
    if condition=='imagenet_aug_mil':
        groups=[dict(params=network.features.parameters(),lr=config['lr_backbone']),dict(params=network.head.parameters(),lr=config['lr_head'])]
    else:groups=[p for p in network.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(groups,lr=config['lr_head'],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config['epochs'])
    scaler=torch.amp.GradScaler('cuda',enabled=cached is None)
    best=None;state=None;best_epoch=None
    norms(network,run,0)
    for epoch in range(1,config['epochs']+1):
        started=time.time();network.train()
        shuffled=splits['train'][torch.randperm(len(splits['train']),device='cuda')]
        for ids in shuffled.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=cached is None):
                loss=F.cross_entropy(batch_logits(network,inputs,ids,cached,training=True),labels[ids])
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();step+=1
            append_jsonl(run/'steps.jsonl',dict(epoch=epoch,step=step,loss=loss.item(),stage='classification'))
        scheduler.step()
        for split in ['train','validation']:
            result,_,_=evaluate(network,inputs,labels,splits[split],cached,config['eval_batch_size'])
            append_jsonl(run/'metrics.jsonl',dict(epoch=epoch,step=step,split=split,**result))
            if split=='validation':
                key=(result['macro_f1'],-result['false_positive_rate'],-result['loss'])
                if best is None or key>best:
                    best=key;best_epoch=epoch;state={k:v.detach().cpu().clone() for k,v in network.state_dict().items()}
                print(f'{condition} epoch {epoch}: val_f1={result["macro_f1"]:.4f}, seconds={time.time()-started:.1f}',flush=True)
        norms(network,run,epoch)
    network.load_state_dict(state)
    torch.save(dict(model=state,config=config,best_epoch=best_epoch),run/'checkpoint.pt')
    final={}
    for split in ['train','validation','test']:
        result,probs,preds=evaluate(network,inputs,labels,splits[split],cached,config['eval_batch_size']);final[split]=result
        write_json(run/f'{split}-final.json',result);plot_confusion(result,run/f'{split}-confusion.png')
        for index,prob,pred in zip(splits[split].tolist(),probs,preds):
            row=metadata['rows'][index]
            append_jsonl(run/f'{split}-predictions.jsonl',dict(sample_id=row['sample_id'],product_id=row['product_id'],truth=row['label'],prediction=pred,camera_probability=prob))
    append_jsonl(run/'metrics.jsonl',dict(epoch=best_epoch,step=step,split='test',**final['test']))
    write_json(run/'summary.json',dict(best_epoch=best_epoch,threshold=.5,final=final,
        checkpoint_sha256=sha256(run/'checkpoint.pt'),selection='validation macro-F1; ties FPR/loss; video labels unused',jetson_validation='pending'))
    plot_history(run)
    del network,cached,optimizer,scaler,state;gc.collect();torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--runs',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.runs);root.mkdir(parents=True,exist_ok=True)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    metadata=json.loads((Path(config['view_cache'])/'metadata.json').read_text())
    if metadata['source_manifest_sha256']!=config['dataset_manifest_sha256']:raise ValueError('Dataset mismatch')
    inputs={key:torch.from_numpy(np.load(Path(folder)/name)).cuda() for key,folder,name in [
        ('global',config['view_cache'],'roi_crop.npy'),('parts',config['part_cache'],'parts.npy'),('valid',config['part_cache'],'valid.npy')]}
    labels=torch.tensor([r['label'] for r in metadata['rows']],device='cuda')
    splits={name:torch.tensor([i for i,r in enumerate(metadata['rows']) if r['split']==name],device='cuda') for name in ['train','validation','test']}
    started=time.time()
    write_json(root/'phase-status.json',dict(state='running',stage='teacher_features',started_at=datetime.now(timezone.utc).isoformat()))
    teacher,identity,parameters=teacher_cache(config,inputs)
    write_json(root/'teacher-cache.json',dict(identity=identity,parameters=parameters,shape=list(teacher.shape)))
    for condition in config['conditions']:
        run=root/f'{condition}-s{config["seed"]}'
        if run.exists():validate(run);continue
        run.mkdir();run_started=time.time()
        write_json(root/'phase-status.json',dict(state='running',stage=condition))
        write_json(run/'status.json',dict(state='running',started_at=datetime.now(timezone.utc).isoformat()))
        try:
            settings=dict(config,condition=condition,mode='pilot_teacher_mil' if condition=='dinov2_frozen_mil' else 'pilot_student_mil')
            train_condition(settings,run,inputs,labels,splits,metadata,teacher,identity,parameters)
            write_json(run/'status.json',dict(state='completed',elapsed_seconds=time.time()-run_started,finished_at=datetime.now(timezone.utc).isoformat()))
            write_json(run/'record-validation.json',validate(run))
        except BaseException:
            write_json(run/'status.json',dict(state='failed',finished_at=datetime.now(timezone.utc).isoformat(),traceback=traceback.format_exc()));raise
    write_json(root/'phase-status.json',dict(state='completed',conditions=len(config['conditions']),elapsed_seconds=time.time()-started,finished_at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':
    try:main()
    except BaseException:
        if '--runs' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--runs')+1]);path.mkdir(parents=True,exist_ok=True)
            write_json(path/'phase-status.json',dict(state='failed',traceback=traceback.format_exc()))
        raise
