import unittest
from tools.evaluation.evaluate_region_controls import controlled_evidence
from camera_glasses.data.matched_regions import LAYOUTS


class EvidenceTests(unittest.TestCase):
    def test_equal_predictions_cannot_support_a_region_claim(self):
        models={}
        for layout in LAYOUTS:
            for seed in range(42,47):
                models[f'{layout}-s{seed}']=dict(segments=[dict(case_id=str(i),index=0,label=label,prediction=label)
                    for i,label in enumerate(['ordinary_glasses','camera_glasses']*4)])
        result=controlled_evidence(models,list(range(42,47)),repeats=100)
        self.assertFalse(result['primary']['supported'])
        self.assertEqual(result['primary']['mean_difference'],0)
        self.assertEqual(result['next_experiment'],'stable_head')
        self.assertIn('not evaluated',result['actual_lens_claim'])

    def test_consistent_benefit_can_support_position_but_not_lens_identity(self):
        models={}
        for layout in LAYOUTS:
            for seed in range(42,47):
                models[f'{layout}-s{seed}']=dict(segments=[dict(case_id=str(i),index=0,label=label,
                    prediction=label if layout=='anatomical' else 'ordinary_glasses')
                    for i,label in enumerate(['ordinary_glasses','camera_glasses']*4)])
        result=controlled_evidence(models,list(range(42,47)),repeats=100)
        self.assertTrue(result['primary']['supported'])
        self.assertEqual(result['next_experiment'],'cross_seed_occlusion')
        self.assertIn('not evaluated',result['actual_lens_claim'])

    def test_a_benefit_in_only_one_seed_is_insufficient(self):
        models={}
        for layout in LAYOUTS:
            for seed in range(42,47):
                segments=[]
                for i,label in enumerate(['ordinary_glasses','camera_glasses']*4):
                    prediction=label if layout=='anatomical' and seed==42 else 'ordinary_glasses'
                    segments.append(dict(case_id=str(i),index=0,label=label,prediction=prediction))
                models[f'{layout}-s{seed}']=dict(segments=segments)
        result=controlled_evidence(models,list(range(42,47)),repeats=100)
        self.assertEqual(result['primary']['n_positive_seeds'],1)
        self.assertFalse(result['primary']['supported'])


if __name__=='__main__':unittest.main()
