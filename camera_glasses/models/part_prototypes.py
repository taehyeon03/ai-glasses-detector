"""Image-label-supervised part scores. These scores are not aperture annotations."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from camera_glasses.training.mobilenet import normalize


def grid_tokens(features):
    height,width=features.shape[-2:]
    if height==4 and width==4:
        return features.flatten(2).transpose(1,2)
    # Explicit means have a deterministic CUDA backward and export as slices.
    cells=[]
    for y in range(4):
        for x in range(4):
            y0,y1=y*height//4,((y+1)*height+3)//4
            x0,x1=x*width//4,((x+1)*width+3)//4
            cells.append(features[:,:,y0:y1,x0:x1].mean((2,3)))
    return torch.stack(cells,dim=1)


class PartMIL(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project=nn.Linear(channels,128)
        self.prototypes=nn.Parameter(torch.randn(2,4,128)*.02)
        self.log_scale=nn.Parameter(torch.tensor(2.3))
        self.bias=nn.Parameter(torch.zeros(2))

    def forward(self,tokens,valid):
        # tokens: B x (global + three local views) x 16 x C.
        embeddings=F.normalize(self.project(tokens),dim=-1)
        prototype=F.normalize(self.prototypes,dim=-1)
        scores=(embeddings@prototype.flatten(0,1).T).reshape(*embeddings.shape[:-1],2,4).amax(-1)
        has_local=valid.sum(1,keepdim=True)>0
        mask=torch.cat([(~has_local).to(valid.dtype),valid],dim=1)
        masked=scores.masked_fill(mask[:,:,None,None]==0,-10000.)
        # Max over candidate patches is multiple-instance supervision, not a box label.
        pooled=masked.amax((1,2))
        return self.log_scale.exp().clamp(max=100)*pooled+self.bias


class EvidenceStudent(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        self.features=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.distill_projection=nn.Linear(576,384)
        self.head=PartMIL(576)

    def train(self,mode=True):
        super().train(mode)
        for module in self.features.modules():
            if isinstance(module,nn.BatchNorm2d):module.eval()
        return self

    def tokens(self,global_image,parts):
        batch=global_image.shape[0]
        def encode(images):
            return grid_tokens(self.features(normalize(images)))
        first=encode(global_image)[:,None]
        local=encode(parts.reshape(batch*3,3,parts.shape[-2],parts.shape[-1])).reshape(batch,3,16,576)
        return torch.cat([first,local],dim=1)

    def forward(self,global_image,parts,quality,valid):
        return self.head(self.tokens(global_image,parts),valid)


def feature_loss(student,teacher,valid):
    mask=torch.cat([torch.ones_like(valid[:,:1]),valid],dim=1)[:,:,None]
    a=F.normalize(student.float(),dim=-1)
    b=F.normalize(teacher.float(),dim=-1)
    point=((1-(a*b).sum(-1))*mask).sum()/(mask.sum()*a.shape[2]).clamp_min(1)
    relations=((a@a.transpose(-1,-2)-b@b.transpose(-1,-2)).square().mean((-1,-2))*mask.squeeze(-1)).sum()/mask.sum().clamp_min(1)
    return point+.1*relations


class TeacherForInference(nn.Module):
    """The frozen teacher baseline is a PC comparator, not a Nano student."""
    def __init__(self,config):
        super().__init__()
        from transformers import AutoModel
        self.encoder=AutoModel.from_pretrained(config['teacher_dir'],local_files_only=True,attn_implementation='eager')
        self.encoder.requires_grad_(False)
        self.head=PartMIL(384)

    def encode(self,images):
        sequence=self.encoder(normalize(images)).last_hidden_state[:,1:]
        side=int(sequence.shape[1]**.5)
        grid=sequence.transpose(1,2).reshape(len(images),384,side,side)
        return F.adaptive_avg_pool2d(grid,(4,4)).flatten(2).transpose(1,2)

    def forward(self,global_image,parts,quality,valid):
        batch=global_image.shape[0]
        tokens=torch.cat([self.encode(global_image)[:,None],
            self.encode(parts.reshape(batch*3,3,parts.shape[-2],parts.shape[-1])).reshape(batch,3,16,384)],dim=1)
        return self.head(tokens,valid)
