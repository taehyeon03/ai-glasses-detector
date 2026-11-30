import unittest
from tools.reporting.input_regions import bootstrap_difference, common_segments


def segment(case, index, truth, prediction):
    return dict(case_id=case,index=index,label=truth,prediction=prediction)


class InputSummaryTests(unittest.TestCase):
    def test_common_comparison_excludes_abstentions_for_every_condition(self):
        ordinary=segment('a',0,'ordinary_glasses','ordinary_glasses')
        positive=segment('b',0,'camera_glasses','camera_glasses')
        held=segment('b',0,'camera_glasses',None)
        models={'x':dict(segments=[ordinary,positive]),'y':dict(segments=[ordinary,held])}
        matched=common_segments(models,['x','y'])
        self.assertEqual([item['case_id'] for item in matched['x']],['a'])
        self.assertEqual(matched['x'],matched['y'])

    def test_identical_predictions_have_zero_paired_difference(self):
        rows=[segment('a',0,'ordinary_glasses','ordinary_glasses'),segment('b',0,'camera_glasses','camera_glasses')]
        matched={f'{view}-s{seed}':rows for view in ['left','right'] for seed in [42,43,44]}
        effect=bootstrap_difference(matched,'left','right',[42,43,44],repeats=100)
        self.assertEqual(effect['mean_difference'],0)
        self.assertEqual(effect['interval95'],[0,0])


if __name__=='__main__':unittest.main()
