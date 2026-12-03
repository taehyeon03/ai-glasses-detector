"""A DETR detector whose most confident object query supplies the image class."""
import torch


def image_scores(logits, boxes):
    probabilities=logits.float().softmax(-1)
    query=probabilities[...,:2].amax(-1).argmax(-1)
    batch=torch.arange(len(logits),device=logits.device)
    selected=logits[batch,query,:2].float()
    return selected.softmax(-1)[:,1], selected, boxes[batch,query].float(), probabilities[batch,query,:2].sum(-1)


def build_model(config, pretrained=True):
    from transformers import DetrConfig,DetrForObjectDetection
    c=DetrConfig.from_pretrained(config['pretrained_model'],revision=config['pretrained_revision'])
    c.id2label={0:'ordinary_glasses',1:'camera_glasses'}
    c.label2id={v:k for k,v in c.id2label.items()}
    c.backbone_config.use_pretrained_backbone=False
    if pretrained:
        return DetrForObjectDetection.from_pretrained(config['pretrained_model'],revision=config['pretrained_revision'],config=c,ignore_mismatched_sizes=True)
    return DetrForObjectDetection(c)


def normalized(pixels):
    mean=torch.tensor([.485,.456,.406],device=pixels.device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=pixels.device)[None,:,None,None]
    return (pixels.float()/255-mean)/std
