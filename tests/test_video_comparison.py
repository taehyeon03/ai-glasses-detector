import unittest

from tools.evaluation.compare_video_models import statistics


class ComparisonTests(unittest.TestCase):
    def test_abstentions_and_bare_faces_do_not_become_binary_negatives(self):
        rows=[dict(label="ordinary_glasses",prediction="ordinary_glasses",mean_score=.1),
              dict(label="camera_glasses",prediction="ordinary_glasses",mean_score=.2),
              dict(label="camera_glasses",prediction=None,mean_score=None),
              dict(label="no_glasses",prediction="camera_glasses",mean_score=.9)]
        result=statistics(rows)
        self.assertEqual(result["confusion_matrix"],[[1,0],[1,0]])
        self.assertAlmostEqual(result["macro_f1"],1/3)
        self.assertEqual(result["n_held"],1)
        self.assertEqual(result["camera_recall"],0)
        self.assertAlmostEqual(result["coverage"],2/3)

    def test_missing_class_does_not_create_an_f1_or_recall_claim(self):
        result=statistics([dict(label="ordinary_glasses",prediction="ordinary_glasses",mean_score=.1)])
        self.assertIsNone(result["camera_recall"])
        self.assertIsNone(result["macro_f1"])


if __name__=="__main__":unittest.main()
