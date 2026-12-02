import numpy as np

from tools.evaluation.owned_appearance import apply_transform, summarize


def test_block_shuffle_preserves_every_pixel_and_moves_tiles():
    image = np.arange(3 * 112 * 112, dtype=np.float32).reshape(3, 112, 112)
    permutation = np.arange(16)[::-1]
    changed = apply_transform(image, 'block_shuffle', permutation)
    np.testing.assert_array_equal(np.sort(changed, axis=None), np.sort(image, axis=None))
    np.testing.assert_array_equal(changed[:, :28, :28], image[:, -28:, -28:])
    np.testing.assert_array_equal(image, np.arange(image.size, dtype=np.float32).reshape(image.shape))


def test_grayscale_and_blur_have_distinct_effects():
    image = np.zeros((3, 112, 112), np.float32)
    image[0, ::2, ::2] = 1
    gray = apply_transform(image, 'grayscale', np.arange(16))
    np.testing.assert_array_equal(gray[0], gray[1])
    np.testing.assert_array_equal(gray[1], gray[2])
    blur = apply_transform(image, 'blur_sigma3', np.arange(16))
    assert blur[0].std() < image[0].std()
    assert np.count_nonzero(blur[1:]) == 0


def test_video_weighting_does_not_overweight_repeated_frames_or_seeds():
    rows = []
    for case, frames, drops in [('a', 10, [.2, .4]), ('b', 1, [.8, 1.0])]:
        for frame in range(frames):
            for seed, drop in enumerate(drops):
                common = dict(sample_id=f'{case}-{frame}', case_id=case, seed=seed,
                              kind='mean_linear', label=int(case == 'a'), group='all',
                              correct_probability_drop=drop, correct_margin_drop=drop * 2)
                rows.append(dict(common, operator='grayscale', probability=.8))
                rows.append(dict(common, operator='original', probability=.8))
    effects = summarize(rows)['effects']
    assert len(effects) == 2
    by_label = {r['label']: r for r in effects}
    assert np.isclose(by_label[1]['mean_correct_probability_drop'], .3)
    assert np.isclose(by_label[0]['mean_correct_probability_drop'], .9)
    assert by_label[1]['n_videos'] == 1


def test_equal_video_weight_with_unequal_frame_counts():
    rows = []
    for case, n, drop in [('a', 10, .2), ('b', 1, .8)]:
        for frame in range(n):
            row = dict(sample_id=f'{case}-{frame}', case_id=case, seed=42, kind='mean_linear',
                       label=1, group='all', probability=.8, correct_probability_drop=drop,
                       correct_margin_drop=drop)
            rows.extend([dict(row, operator='grayscale'), dict(row, operator='original')])
    effect = summarize(rows)['effects'][0]
    assert np.isclose(effect['mean_correct_probability_drop'], .5)
    assert np.isclose(effect['leave_one_video_out_correct_probability_drop']['a'], .8)
