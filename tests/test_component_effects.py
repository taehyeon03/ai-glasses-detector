"""Check that uncertain component identities cannot create a positive claim."""
import unittest
import numpy as np
from tools.evaluation.annotated_component_effects import controls, intersects, project_box, summarize


class ComponentEffectTests(unittest.TestCase):
    def test_bounds_keep_adverse_camera_assignment(self):
        rows=[]
        for case in ['rayban-meta-a','rayban-meta-b']:
            for seed in [42,43]:
                for mode in ['mean','blur']:
                    for kind in ['max_prototype','mean_linear']:
                        rows.append(dict(case_id=case,seed=seed,mode=mode,kind=kind,
                                         lower_effect=-.2,upper_effect=1.))
        result=summarize(rows,[42,43])
        for modes in result.values():
            for outcome in modes.values():
                assert not outcome['positive_for_every_candidate_assignment']
                assert np.allclose(outcome['uncertainty_and_assignment_interval95'],[-.2,1.])
                assert not outcome['actual_camera_assignment_verified']


    def test_control_masks_match_area_and_avoid_all_components(self):
        image=np.random.default_rng(4).integers(0,256,(3,112,112),dtype=np.uint8)
        target=[30,30,40,45];excluded=[target,[55,55,75,75]]
        random,texture=controls(image,target,excluded,'frame-component')
        assert (random,texture)==controls(image,target,excluded,'frame-component')
        for box in random+texture:
            assert box[2]-box[0]==10 and box[3]-box[1]==15
            assert not any(intersects(box,other) for other in excluded)


    def test_projection_excludes_components_outside_input(self):
        assert project_box([0,0,10,10],[20,20,40,40]) is None
        assert project_box([10,10,30,30],[20,20,40,40])==[0,0,56,56]
