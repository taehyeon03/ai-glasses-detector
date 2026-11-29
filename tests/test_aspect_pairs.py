import unittest
from scripts.summarize_aspect_pairs import summarize


class PairTests(unittest.TestCase):
    def test_common_comparison_and_full_positive_denominator_are_distinct(self):
        def row(index,label,prediction):
            return dict(case_id='v',index=index,label=label,prediction=prediction,
                        mean_score=None if prediction is None else (.9 if prediction=='camera_glasses' else .1),
                        correct=None if prediction is None else label==prediction)
        a=[row(0,'ordinary_glasses','ordinary_glasses'),row(1,'camera_glasses','ordinary_glasses'),row(2,'camera_glasses','camera_glasses')]
        b=[row(0,'ordinary_glasses','ordinary_glasses'),row(1,'camera_glasses',None),row(2,'camera_glasses','camera_glasses')]
        result=summarize(dict(models={'m__stretch':dict(segments=a),'m__letterbox':dict(segments=b)}))['m']
        self.assertEqual(result['letterbox']['camera_recall'],1)
        self.assertEqual(result['camera_alarm_fraction_all_letterbox'],.5)
        self.assertEqual(result['common_stretch']['n_decided'],2)
        self.assertEqual(result['n_improved'],0)


if __name__=='__main__':unittest.main()
