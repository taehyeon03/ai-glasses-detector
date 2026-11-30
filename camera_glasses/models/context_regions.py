"""Keep the glasses overview when pooling local evidence.

Policies select frozen features. They do not locate or label a camera aperture.
"""
import torch
import torch.nn.functional as F
from camera_glasses.models.stable_region_heads import MeanLinear, view_mask

POLICIES = ['local_all','context_only','context_edges',
            'context_random_17','context_random_29','context_random_43']
SUPPLEMENT_POLICIES = ['edges_only','bridge_only','context_all']


def layout_for(policy):
    if policy not in POLICIES+SUPPLEMENT_POLICIES:
        raise ValueError(f'Unknown input policy: {policy}')
    return policy.removeprefix('context_') if policy.startswith('context_random_') else 'anatomical'


def selected_mask(valid,policy):
    if policy not in POLICIES+SUPPLEMENT_POLICIES:
        raise ValueError(f'Unknown input policy: {policy}')
    if policy=='local_all':
        return view_mask(valid)
    mask=torch.zeros((len(valid),4),device=valid.device,dtype=valid.dtype)
    if policy in ['edges_only','bridge_only']:
        if policy=='bridge_only':mask[:,2]=valid[:,1]
        else:
            mask[:,1]=valid[:,0];mask[:,3]=valid[:,2]
        fallback=mask.sum(1)==0
        mask[fallback,0]=1
        return mask
    mask[:,0]=1
    if policy=='context_all':
        mask[:,1:]=valid
        return mask
    if policy!='context_only':
        mask[:,1]=valid[:,0]
        mask[:,3]=valid[:,2]
    return mask


class ContextMeanLinear(MeanLinear):
    def __init__(self,policy,channels=384):
        layout_for(policy)
        super().__init__(channels)
        self.policy=policy

    def forward(self,tokens,valid):
        mask=selected_mask(valid,self.policy)
        pooled=(tokens*mask[:,:,None,None]).sum((1,2))/(mask.sum(1)[:,None]*tokens.shape[2])
        return self.linear(F.normalize(pooled,dim=-1))
