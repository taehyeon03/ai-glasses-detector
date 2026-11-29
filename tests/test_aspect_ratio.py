import unittest
import numpy as np
from PIL import Image

from camera_glasses.data.aspect_ratio import letterbox, original_box, views
from camera_glasses.data.image_transforms import geometry, matched_views, local_views


class AspectTests(unittest.TestCase):
    def test_square_inputs_keep_the_training_pixels(self):
        image=Image.fromarray(np.arange(320*320*3,dtype=np.uint8).reshape(320,320,3))
        small,transform=letterbox(image,224)
        np.testing.assert_array_equal(small,np.asarray(image.resize((224,224),Image.Resampling.BILINEAR)))
        info=geometry(np.asarray([20,30,180,180,80,100,140,100,110,130,90,150,130,150,.99]))
        actual,_=views(image,info,transform,224,112,True)
        np.testing.assert_array_equal(actual['global_image'][0],matched_views(image,info,224)['roi_crop'].transpose(2,0,1))
        parts,quality,valid,_=local_views(image,info)
        for key,expected in [('parts',parts),('quality',quality),('valid',valid)]:
            np.testing.assert_array_equal(actual[key][0],expected)

    def test_wide_image_coordinates_round_trip_without_vertical_squeeze(self):
        image=Image.new('RGB',(1280,720))
        _,transform=letterbox(image,224)
        self.assertEqual((transform['left'],transform['top']),(0,49))
        box=[500.,260.,840.,430.]
        detector_box=[v*transform['scale_x']+transform['left'] if i%2==0 else v*transform['scale_y']+transform['top']
                      for i,v in enumerate(box)]
        np.testing.assert_allclose(original_box(detector_box,transform),box)

    def test_portrait_padding_and_empty_regions_are_handled(self):
        _,transform=letterbox(Image.new('RGB',(720,1280)),224)
        self.assertEqual((transform['left'],transform['top']),(49,0))
        self.assertIsNone(original_box([0,0,20,20],transform))
        np.testing.assert_allclose(original_box([40,0,60,30],transform),[0,0,11/.175,30/.175])


if __name__=='__main__':unittest.main()
