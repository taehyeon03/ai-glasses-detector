import unittest
import torch
from pipeline.evidence_pilot_model import PartMIL,feature_loss


class PilotTests(unittest.TestCase):
    def test_invalid_local_tokens_cannot_change_the_bag_prediction(self):
        torch.manual_seed(42)
        model=PartMIL(8)
        tokens=torch.randn(2,4,16,8)
        valid=torch.zeros(2,3)
        original=model(tokens,valid)
        changed=tokens.clone();changed[:,1:]*=1000
        torch.testing.assert_close(original,model(changed,valid))
        self.assertTrue(torch.isfinite(original).all())

    def test_global_route_cannot_override_available_local_evidence(self):
        model=PartMIL(8)
        tokens=torch.randn(2,4,16,8);valid=torch.ones(2,3)
        original=model(tokens,valid)
        tokens[:,0]*=-1000
        torch.testing.assert_close(original,model(tokens,valid))

    def test_distillation_ignores_invalid_regions(self):
        a=torch.randn(2,4,16,8,requires_grad=True);b=a.detach().clone()
        b[:,1:]*=-1
        loss=feature_loss(a,b,torch.zeros(2,3))
        self.assertLess(abs(loss.item()),1e-5)
        loss.backward();self.assertTrue(torch.isfinite(a.grad).all())


if __name__=='__main__':unittest.main()
