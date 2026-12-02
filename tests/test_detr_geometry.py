import pytest
from camera_glasses.evaluation.detr_geometry import source_box


def test_rectangular_image_scales_boxes_without_square_canvas_padding():
    assert source_box([.5,.5,.2,.2],(1200,600))==pytest.approx([480,240,720,360])


def test_zoom_box_returns_to_original_origin_and_clips_to_input_extent():
    assert source_box([.5,.5,1.2,1.2],(200,100),(100,50))==pytest.approx([100,50,300,150])
