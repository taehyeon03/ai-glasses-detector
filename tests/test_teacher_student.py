import unittest
import torch
from camera_glasses.models.part_prototypes import PartMIL,feature_loss,grid_tokens,EvidenceStudent


class PilotTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_token_grid_matches_adaptive_pooling(self):
        for side in [4,7,8,16]:
            image=torch.randn(2,8,side,side)
            expected=torch.nn.functional.adaptive_avg_pool2d(image,(4,4)).flatten(2).transpose(1,2)
            torch.testing.assert_close(grid_tokens(image),expected)

    def test_both_stages_receive_gradients(self):
        network=EvidenceStudent(pretrained=False).train()
        images=torch.randint(0,256,(2,3,224,224),dtype=torch.uint8)
        parts=torch.randint(0,256,(2,3,3,112,112),dtype=torch.uint8)
        tokens=network.tokens(images,parts)
        loss=feature_loss(network.distill_projection(tokens),torch.randn(2,4,16,384),torch.ones(2,3))
        loss.backward()
        self.assertIsNotNone(network.features[0][0].weight.grad)
        self.assertIsNotNone(network.distill_projection.weight.grad)
        network.zero_grad(set_to_none=True)
        logits=network(images,parts,None,torch.ones(2,3))
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
        self.assertIsNotNone(network.head.prototypes.grad)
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

    def test_explanation_cannot_select_global_or_invalid_local_tokens(self):
        from tools.evaluation.explain_dino import influential_cell
        model=PartMIL(8)
        tokens=torch.randn(1,4,16,8)
        valid=torch.tensor([[1.,0.,1.]])
        expected=influential_cell(model,tokens,valid)
        self.assertIn(expected[0],[0,2])
        tokens[:,0]*=-10000
        tokens[:,2]*=-10000
        self.assertEqual(expected,influential_cell(model,tokens,valid))

    def test_primary_record_names_the_model_that_supplies_its_score(self):
        from types import SimpleNamespace
        from tools.evaluation.explain_dino import ExplanationRuntime
        runtime=ExplanationRuntime.__new__(ExplanationRuntime)
        runtime.models={name:SimpleNamespace(metadata=dict(display_name=name))
                        for name in ['full_image-s42','original_dino_parts']}
        self.assertEqual(runtime.metadata['display_name'],'original_dino_parts')

    def test_region_order_does_not_change_the_bag_classifier(self):
        model=PartMIL(8)
        tokens=torch.randn(2,4,16,8)
        valid=torch.tensor([[1.,0.,1.],[0.,0.,0.]])
        torch.testing.assert_close(model(tokens,valid),model(tokens[:,[0,2,3,1]],valid[:,[1,2,0]]))

    def test_repeating_identical_local_tokens_adds_no_evidence(self):
        model=PartMIL(8)
        tokens=torch.randn(2,2,16,8)
        valid=torch.ones(2,1)
        copies=torch.cat([tokens[:,:1],tokens[:,1:].expand(-1,3,-1,-1)],1)
        torch.testing.assert_close(model(tokens,valid),model(copies,valid.expand(-1,3)))

    def test_distillation_ignores_invalid_regions(self):
        a=torch.randn(2,4,16,8,requires_grad=True);b=a.detach().clone()
        b[:,1:]*=-1
        loss=feature_loss(a,b,torch.zeros(2,3))
        self.assertLess(abs(loss.item()),1e-5)
        loss.backward();self.assertTrue(torch.isfinite(a.grad).all())


if __name__=='__main__':unittest.main()
