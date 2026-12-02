import unittest
import numpy as np
from tools.evaluation.central_visual_cues import REGIONS,summarize


class CentralCueTests(unittest.TestCase):
    def test_video_aggregation_does_not_overweight_repeated_frames(self):
        rows=[]
        for case,count,value in [('a',1,1.),('b',4,0.)]:
            for index in range(count):
                for model in ['local_all','bridge_only']:
                    for mode in ['mean','blur']:
                        for region in REGIONS:
                            for seed in [42,43]:
                                rows.append(dict(case_id=case,sample_id=f'{case}{index}',label=1,model=model,mode=mode,
                                    region=region,seed=seed,texture_excess_margin_drop=value,
                                    target_probability_drop=value/10,target_margin_drop=value))
        result=summarize(rows,dict(seeds=[42,43],bootstrap_repeats=100,primary_comparison_family_size=24))
        effects=result['by_label']['1']['effects']
        self.assertEqual(effects['local_all/bridge_region/mean']['mean'],.5)
        for value in result['by_label']['1']['contrasts'].values():
            self.assertEqual(value['mean'],0.)
            self.assertEqual(value['interval95'],[0.,0.])
        self.assertFalse(result['by_label']['0'])

    def test_adjusted_interval_contains_the_unadjusted_interval(self):
        rows=[]
        for case,value in [('a',-.1),('b',.4),('c',.9)]:
            for model in ['local_all','bridge_only']:
                for mode in ['mean','blur']:
                    for region in REGIONS:
                        for seed in [42,43]:
                            rows.append(dict(case_id=case,sample_id=case,label=1,model=model,mode=mode,region=region,seed=seed,
                                             texture_excess_margin_drop=value,target_probability_drop=value/10,target_margin_drop=value))
        result=summarize(rows,dict(seeds=[42,43],bootstrap_repeats=200,primary_comparison_family_size=24))
        for e in result['by_label']['1']['effects'].values():
            self.assertLessEqual(e['family_adjusted_bootstrap_interval'][0],e['interval95'][0])
            self.assertGreaterEqual(e['family_adjusted_bootstrap_interval'][1],e['interval95'][1])
