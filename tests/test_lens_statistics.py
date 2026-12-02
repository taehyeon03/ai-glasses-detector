import pytest

from camera_glasses.evaluation.lens_statistics import cluster_interval, effect_value, summarize


def config():
    return dict(seeds=[42, 43], bootstrap_seed=12, bootstrap_repeats=1000,
                minimum_video_clusters=5, primary_family_size=8,
                models=['max_prototype'], operators=['telea'], primary_operators=['telea'],
                minimum_probability_effect=.02)


def row(case, sample, seed):
    return dict(case_id=case, sample_id=sample, seed=seed,
                kind='max_prototype', head_state='trained', operator='telea',
                view='frontal_or_nearfrontal', reference_camera_index=0,
                physical_identity_confirmed=False, joint_probability_drop=.2,
                candidates=[dict(probability_drop=.1, texture_excess_probability_drop=.08),
                            dict(probability_drop=.03, texture_excess_probability_drop=.02)])


def test_camera_vs_indicator_is_paired_within_the_same_image():
    r = row('a', 'a1', 42)
    assert effect_value(r, 'reference_minus_other') == pytest.approx(.07)
    assert effect_value(r, 'assignment_lower') == .02
    assert effect_value(r, 'assignment_upper') == .08


def test_joint_diagnostic_does_not_require_an_identity_assignment():
    assert effect_value(dict(joint_probability_drop=.15), 'joint_drop') == .15


def test_duplicating_frames_cannot_increase_video_support():
    rows = [row('a', f'a{i}', seed) for i in range(50) for seed in [42, 43]]
    summary = cluster_interval(rows, 'reference_texture_excess', config())
    assert summary['n_videos'] == 1
    assert summary['n_frames'] == 50
    assert summary['state'] == 'insufficient_video_clusters'
    assert summary['mean'] == pytest.approx(.08)


def test_positive_effect_without_independent_identity_does_not_confirm_lens_use():
    rows = [row(str(case), str(case), seed) for case in range(6) for seed in [42, 43]]
    result = summarize(rows, [], [], config())
    assert not result['claim_gates']['max_prototype']['unconditional_lens_claim_supported']
    assert not result['claim_gates']['max_prototype']['independent_camera_identity_confirmed']
    assert result['classification_metrics']['macro_f1'] is None


def test_absent_reference_is_not_vacuously_verified():
    rows = [row('a', 'a1', seed) for seed in [42, 43]]
    for r in rows:
        r['reference_camera_index'] = None
    result = summarize(rows, [], [], config())
    assert not result['claim_gates']['max_prototype']['independent_camera_identity_confirmed']
