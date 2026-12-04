"""Classifiers that compare aggregation and parameter count on frozen features."""
import torch
import torch.nn.functional as F
from torch import nn
from camera_glasses.models.part_prototypes import PartMIL


def view_mask(valid):
    return torch.cat([((valid.sum(1,keepdim=True)==0).to(valid.dtype)),valid],1)


class MeanPrototype(PartMIL):
    def forward(self,tokens,valid):
        embeddings=F.normalize(self.project(tokens),dim=-1)
        prototype=F.normalize(self.prototypes,dim=-1)
        scores=(embeddings@prototype.flatten(0,1).T).reshape(*embeddings.shape[:-1],2,4).amax(-1)
        mask=view_mask(valid)
        pooled=(scores*mask[:,:,None,None]).sum((1,2))/(mask.sum(1).clamp_min(1)[:,None]*tokens.shape[2])
        return self.log_scale.exp().clamp(max=100)*pooled+self.bias


class MeanLinear(nn.Module):
    def __init__(self,channels=384):
        super().__init__()
        self.linear=nn.Linear(channels,2)

    def forward(self,tokens,valid):
        mask=view_mask(valid)
        pooled=(tokens*mask[:,:,None,None]).sum((1,2))/(mask.sum(1).clamp_min(1)[:,None]*tokens.shape[2])
        return self.linear(F.normalize(pooled,dim=-1))


class TopKPrototype(PartMIL):
    """Average the k best-matching cells per class instead of taking the single maximum.

    The max head lets one cell that resembles a camera prototype decide the image. On real
    Jetson camera frames of ordinary glasses that produced many false alarms. Averaging the top
    k cells keeps localized evidence but needs agreement from several cells.
    """
    def __init__(self,channels=384,k=8):
        super().__init__(channels)
        self.k=k

    def forward(self,tokens,valid):
        embeddings=F.normalize(self.project(tokens),dim=-1)
        prototype=F.normalize(self.prototypes,dim=-1)
        scores=(embeddings@prototype.flatten(0,1).T).reshape(*embeddings.shape[:-1],2,4).amax(-1)
        mask=view_mask(valid)
        masked=scores.masked_fill(mask[:,:,None,None]==0,-10000.).flatten(1,2)
        k=min(self.k,masked.shape[1])
        # Only valid cells enter the average: a view without parts is masked to a very low score.
        top=masked.topk(k,dim=1).values
        weights=(top>-1000.).to(top.dtype)
        pooled=(top*weights).sum(1)/weights.sum(1).clamp_min(1)
        return self.log_scale.exp().clamp(max=100)*pooled+self.bias


def create_head(kind):
    if kind=='max_prototype':return PartMIL(384)
    if kind.startswith('topk_prototype_'):return TopKPrototype(384,int(kind.rsplit('_',1)[1]))
    if kind=='mean_prototype':return MeanPrototype(384)
    if kind=='mean_linear':return MeanLinear(384)
    raise ValueError(f'Unknown classifier: {kind}')
