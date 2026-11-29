import unittest
from scripts.prepare_training_annotation_queue import select


class QueueTests(unittest.TestCase):
    def test_evaluation_photos_and_geometry_failures_cannot_enter_training_queue(self):
        rows=[]
        for split in ['validation','test','train']:
            for label in [0,1]:
                for index in range(10):
                    rows.append(dict(split=split,label=label,sample_id=f'{split}-{label}-{index}',
                                     product_id=f'{label}-{index%2}',geometry={} if index else None))
        indices,ids=select(rows,per_class=6)
        self.assertEqual(len(indices),12)
        self.assertTrue(all(v.startswith('train-') and not v.endswith('-0') for v in ids))
        self.assertEqual(len(set(ids)),12)
        self.assertEqual(select(rows,6),select(rows,6))


if __name__=='__main__':unittest.main()
