from camera_glasses.evaluation.region_scan import grid_boxes


def test_grid_has_equal_source_area_and_stays_inside_each_crop():
    crops = [[4.2, 5.1, 44.8, 45.9], [50, 4, 100, 54], None]
    rows = grid_boxes(crops, (80, 120, 3), 5, 1/3)
    assert len(rows) == 50
    assert len({r['side'] for r in rows}) == 1
    for row in rows:
        b = row['box']; c = crops[row['region']]
        assert c[0] <= b[0] < b[2] <= c[2]
        assert c[1] <= b[1] < b[3] <= c[3]
        assert (b[2]-b[0])*(b[3]-b[1]) == row['side']**2


def test_grid_rejects_crops_outside_the_original_image():
    import pytest
    with pytest.raises(ValueError, match='outside'):
        grid_boxes([[0, 0, 160, 160]], (100, 100, 3), 5, .5)
