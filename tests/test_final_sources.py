from tools.evaluation.check_final_sources import check_sources


def test_renaming_case_cannot_hide_a_reused_file():
    registry = dict(records=[dict(id='old', source_sha256='abc', role='development_only')])
    report = check_sources(dict(cases=[dict(id='renamed', source_sha256='abc')]), registry)
    assert not report['may_proceed_to_reserved_set_review']


def test_timestamps_and_short_urls_cannot_hide_a_reused_video():
    registry = dict(records=[dict(id='old', url='https://www.youtube.com/watch?v=example', role='development_only')])
    report = check_sources(dict(cases=[dict(id='new', url='https://youtu.be/example?t=60')]), registry)
    assert not report['may_proceed_to_reserved_set_review']


def test_unknown_source_and_fresh_hash_have_different_states():
    registry = dict(records=[])
    assert not check_sources(dict(cases=[dict(id='label-only')]), registry)['may_proceed_to_reserved_set_review']
    assert check_sources(dict(cases=[dict(id='fresh', source_sha256='different')]), registry)['may_proceed_to_reserved_set_review']
