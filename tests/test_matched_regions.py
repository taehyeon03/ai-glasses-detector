import unittest
import numpy as np
from camera_glasses.data.matched_regions import matched_boxes,union_area


class MatchedRegionTests(unittest.TestCase):
    def test_every_layout_matches_pixel_budget_and_retains_unique_area(self):
        info=dict(roi=[20,45,200,130],regions=dict(outer_left=[18,60,50,105],outer_right=[170,60,202,105]),
                  landmarks=[[65,85],[155,85],[110,125],[80,160],[145,160]])
        transform=dict(left=0,top=0,scale_x=1,scale_y=1,width=224,height=224)
        first,audit=matched_boxes(info,transform,'sample')
        second,_=matched_boxes(info,transform,'sample')
        self.assertEqual(first,second)
        for boxes in first.values():
            self.assertGreaterEqual(union_area(boxes),union_area(first['anatomical']))
            for ref,box in zip(first['anatomical'],boxes):
                self.assertEqual((ref[2]-ref[0],ref[3]-ref[1]),(box[2]-box[0],box[3]-box[1]))
                self.assertTrue(0<=box[0]<box[2]<=224 and 0<=box[1]<box[3]<=224)

    def test_clipped_reference_uses_the_actual_source_pixel_dimensions(self):
        info=dict(roi=[0,20,100,90],regions=dict(outer_left=[0,25,20,65],outer_right=[80,25,105,65]),
                  landmarks=[[20,40],[75,40],[50,80],[30,120],[70,120]])
        transform=dict(left=0,top=40,scale_x=.5,scale_y=.5,width=448,height=288)
        layouts,_=matched_boxes(info,transform,'edge')
        for boxes in layouts.values():
            for ref,box in zip(layouts['anatomical'],boxes):
                if ref is None:self.assertIsNone(box)
                else:self.assertEqual((ref[2]-ref[0])*(ref[3]-ref[1]),(box[2]-box[0])*(box[3]-box[1]))

    def test_union_counts_overlap_only_once(self):
        self.assertEqual(union_area([[0,0,10,10],[5,0,15,10],[5,0,10,10]]),150)


if __name__=='__main__':unittest.main()
