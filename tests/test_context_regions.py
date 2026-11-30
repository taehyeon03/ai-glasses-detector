import unittest
import torch
from camera_glasses.models.context_regions import ContextMeanLinear, layout_for, selected_mask
from camera_glasses.models.stable_region_heads import MeanLinear


class ContextRegionTests(unittest.TestCase):
    def test_local_policy_exactly_reuses_the_existing_baseline(self):
        torch.manual_seed(7)
        baseline=MeanLinear(8);proposed=ContextMeanLinear('local_all',8)
        proposed.load_state_dict(baseline.state_dict())
        tokens=torch.randn(3,4,16,8);valid=torch.tensor([[1.,1.,1.],[0.,0.,0.],[1.,0.,1.]])
        torch.testing.assert_close(proposed(tokens,valid),baseline(tokens,valid),rtol=0,atol=0)

    def test_context_recovers_overview_and_excludes_bridge_detail(self):
        head=ContextMeanLinear('context_edges',8)
        tokens=torch.randn(1,4,16,8);valid=torch.ones(1,3)
        initial=head(tokens,valid)
        modified=tokens.clone();modified[:,2]+=100
        torch.testing.assert_close(initial,head(modified,valid),rtol=0,atol=0)
        modified=tokens.clone();modified[:,0]+=100
        self.assertFalse(torch.allclose(initial,head(modified,valid)))
        self.assertEqual(selected_mask(valid,'context_edges').sum().item()*16,48)

    def test_all_policies_handle_global_fallback_without_nan(self):
        tokens=torch.randn(2,4,16,8);valid=torch.zeros(2,3)
        for policy in ['local_all','context_only','context_edges','context_random_29','edges_only','bridge_only','context_all']:
            self.assertTrue(torch.isfinite(ContextMeanLinear(policy,8)(tokens,valid)).all())
        self.assertEqual(layout_for('context_random_29'),'random_29')
        with self.assertRaises(ValueError):layout_for('guess_camera')

    def test_bridge_and_edges_masks_keep_the_requested_information(self):
        valid=torch.ones(1,3)
        torch.testing.assert_close(selected_mask(valid,'edges_only'),torch.tensor([[0.,1.,0.,1.]]))
        torch.testing.assert_close(selected_mask(valid,'bridge_only'),torch.tensor([[0.,0.,1.,0.]]))
        torch.testing.assert_close(selected_mask(valid,'context_all'),torch.ones(1,4))
        # A missing selected view must use the overview instead of dividing by zero.
        torch.testing.assert_close(selected_mask(torch.tensor([[1.,0.,1.]]),'bridge_only'),torch.tensor([[1.,0.,0.,0.]]))
