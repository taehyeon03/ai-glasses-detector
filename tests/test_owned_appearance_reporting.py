from tools.reporting.owned_appearance import comparison


def test_common_score_shift_preserves_ranking_but_changes_threshold_recall():
    rows = []
    for case, label, p in [('a', 1, .7), ('b', 0, .3)]:
        for operator, drop, group in [('original', 0, 'none'), ('grayscale', .3, 'all')]:
            rows.append(dict(kind='mean_linear', seed=42, operator=operator, group=group,
                             case_id=case, label=label, probability=p - drop, camera_probability_drop=drop))
    records = {r['operator']: r for r in comparison(rows)}
    assert records['original']['camera_recall'] == 1
    assert records['grayscale']['camera_recall'] == 0
    assert records['grayscale']['video_mean_score_auc'] == 1
    assert records['grayscale']['camera_minus_ordinary_drop'] == 0
