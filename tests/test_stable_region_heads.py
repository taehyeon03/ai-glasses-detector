import unittest
import torch
from camera_glasses.models.part_prototypes import PartMIL
from camera_glasses.models.stable_region_heads import MeanPrototype,MeanLinear
from camera_glasses.training.teacher_student import batch_logits


class StableHeadTests(unittest.TestCase):
    def test_mean_prototype_changes_no_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in PartMIL(384).parameters()),sum(p.numel() for p in MeanPrototype(384).parameters()))

    def test_invalid_views_cannot_change_mean_classifier_outputs(self):
        tokens=torch.randn(2,4,16,8);valid=torch.tensor([[1.,0.,1.],[0.,0.,0.]])
        changed=tokens.clone();changed[0,0]*=1000;changed[0,2]*=-1000;changed[1,1:]*=1000
        for network in [MeanPrototype(8),MeanLinear(8)]:
            torch.testing.assert_close(network(tokens,valid),network(changed,valid))

    def test_the_shared_training_loop_accepts_linear_cached_features(self):
        model=MeanLinear(8);tokens=torch.randn(3,4,16,8);inputs=dict(valid=torch.ones(3,3));ids=torch.tensor([0,2])
        logits=batch_logits(model,inputs,ids,cached=tokens)
        self.assertEqual(tuple(logits.shape),(2,2))
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
        self.assertIsNotNone(model.linear.weight.grad)


if __name__=='__main__':unittest.main()
