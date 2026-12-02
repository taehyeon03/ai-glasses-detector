import unittest
import numpy as np
from PIL import Image
from camera_glasses.data.matched_regions import crop_layouts
from camera_glasses.models.part_prototypes import PartMIL
from camera_glasses.models.stable_region_heads import MeanPrototype
import torch


class ComponentAuditTests(unittest.TestCase):
    def test_masking_pixels_outside_every_crop_leaves_local_inputs_identical(self):
        info=dict(roi=[20,45,200,130],regions=dict(outer_left=[18,60,50,105],outer_right=[170,60,202,105]),
                  landmarks=[[65,85],[155,85],[110,125],[80,160],[145,160]])
        transform=dict(left=0,top=0,scale_x=1,scale_y=1,width=224,height=224)
        image=np.random.default_rng(42).integers(0,256,(224,224,3),dtype=np.uint8)
        changed=image.copy();changed[:8,:8]=0
        a,_,_,_=crop_layouts(Image.fromarray(image),info,transform,'sample')
        b,_,_,_=crop_layouts(Image.fromarray(changed),info,transform,'sample')
        np.testing.assert_array_equal(a['anatomical'],b['anatomical'])

    def test_same_weights_route_margin_gradients_to_different_numbers_of_features(self):
        torch.manual_seed(42)
        original=PartMIL(8);averaged=MeanPrototype(8);averaged.load_state_dict(original.state_dict())
        tokens=torch.randn(2,4,16,8);valid=torch.ones(2,3)
        counts=[]
        for head in [original,averaged]:
            values=tokens.detach().clone().requires_grad_(True)
            logits=head(values,valid)
            gradient=torch.autograd.grad((logits[:,1]-logits[:,0]).sum(),values)[0]
            count=(gradient.norm(dim=-1)>1e-9).sum((1,2))
            counts.append(count)
        self.assertTrue(torch.all(counts[0]<=2))
        self.assertTrue(torch.all(counts[1]==48))


if __name__=='__main__':unittest.main()
