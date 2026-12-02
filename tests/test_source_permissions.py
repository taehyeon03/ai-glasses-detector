import pytest
from camera_glasses.data.source_permissions import assert_source,assert_dataset


def approved():
    return dict(case_id='owned',source_sha256='a'*64,approved=True,usage_basis='self_recorded_user_authorized',allowed_uses=['research_evaluation','region_analysis'],evidence={'kind':'user_chat'})


def test_case_name_alone_cannot_approve_an_unknown_video():
    with pytest.raises(ValueError):assert_source({'case_id':'owned'},[approved()])
    with pytest.raises(ValueError):assert_source({'case_id':'owned','source_sha256':'b'*64},[approved()])


def test_hash_and_affirmative_permission_are_required():
    assert assert_source({'source_sha256':'a'*64},[approved()])['approved']
    record=approved();record['approved']=False
    with pytest.raises(ValueError):assert_source({'source_sha256':'a'*64},[record])


def test_public_url_without_permission_evidence_remains_blocked():
    record=dict(source_url='https://www.youtube.com/watch?v=abc',approved=True,usage_basis='public_license',allowed_uses=['research_evaluation'],evidence=None)
    with pytest.raises(ValueError):assert_source({'url':'https://youtu.be/abc?t=2'},[record])


def test_one_unapproved_window_blocks_the_dataset_before_inference():
    with pytest.raises(ValueError):assert_dataset({'windows':[{'source_sha256':'a'*64},{'source_sha256':'b'*64}]},[approved()])
