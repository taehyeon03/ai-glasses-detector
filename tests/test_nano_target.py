import unittest
from hw.nano_runtime import select_face


class TargetSelectionTests(unittest.TestCase):
    def test_selects_largest_face_instead_of_most_confident_background_face(self):
        far = [10,10,20,20,.99]
        near = [50,20,90,80,.75]
        self.assertIs(select_face([far, near]), near)

    def test_no_detection_has_no_target(self):
        self.assertIsNone(select_face(None))
        self.assertIsNone(select_face([]))


if __name__ == '__main__':
    unittest.main()
