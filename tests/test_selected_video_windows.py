"""Ensure view filtering cannot hide a selected inference failure."""
import json
import sys

from tools.evaluation.score_selected_video_windows import main


def test_frontal_selection_retains_missing_scores(tmp_path, monkeypatch):
    frames, windows, predictions = [], [], []
    for index, (label, score) in enumerate([
        ('ordinary_glasses', .9), ('camera_glasses', .9),
        ('camera_glasses', None), ('ordinary_glasses', .1),
    ]):
        keys = []
        for slot in range(10):
            key = f'{index}-{slot}'
            keys.append(key)
            frames.append(dict(frame_id=key, media_time=slot / 5, rgb_sha256=key))
            predictions.append(dict(frame_id=key, rgb_sha256=key, camera_score=score))
        windows.append(dict(inspection_id=f'w{index}', case_id=f'v{index}', start=0,
                            end=2, frames=keys, state='exported', label=label,
                            view='mixed', review_status='confirmed'))
    dataset = tmp_path / 'dataset.json'
    dataset.write_text(json.dumps(dict(fps=5, window_seconds=2, required_frames=10,
                                      frames=frames, windows=windows)))
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps(dict(inspection_ids=['w0', 'w1', 'w2'],
                                        label_status='fixture')))
    scores = tmp_path / 'scores.jsonl'
    scores.write_text(''.join(json.dumps(r) + '\n' for r in predictions))
    output = tmp_path / 'report'
    monkeypatch.setattr(sys, 'argv', ['score', '--dataset', str(dataset),
                        '--selection', str(selection), '--predictions', str(scores),
                        '--output', str(output)])
    main()
    report = json.loads((output / 'report.json').read_text())
    assert report['confusion_with_abstentions'] == [[0, 1, 0], [0, 1, 1]]
    assert report['camera_recall_including_abstentions'] == .5
    assert report['ordinary_false_alarm_rate'] == 1
    assert report['n_windows'] == 3
