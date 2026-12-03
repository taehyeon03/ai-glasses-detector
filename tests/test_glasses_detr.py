import pytest
torch=pytest.importorskip('torch')
from camera_glasses.models.glasses_detr import image_scores


def test_background_query_cannot_win_by_background_confidence():
    logits=torch.tensor([[[0.,0.,20.],[1.,4.,0.]]])
    boxes=torch.tensor([[[.1,.1,.1,.1],[.7,.6,.2,.3]]])
    score,selected,box,objectness=image_scores(logits,boxes)
    assert score.item()>.95
    assert torch.equal(selected,logits[:,1,:2])
    assert torch.equal(box,boxes[:,1])
    assert .9<objectness.item()<1


def test_camera_score_is_conditioned_on_two_foreground_classes():
    logits=torch.tensor([[[2.,2.,4.]]])
    score,_,_,objectness=image_scores(logits,torch.zeros(1,1,4))
    assert score.item()==.5
    assert objectness.item()<.3
