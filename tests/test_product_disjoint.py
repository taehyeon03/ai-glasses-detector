import numpy as np
import pytest
import torch
import json

from camera_glasses.evaluation.product_disjoint import make_folds, pooled_inputs


def example():
    rows = []
    for y in (0, 1):
        for product in range(10):
            for split, identities in [('train', range(8)), ('validation', [8]), ('test', [9])]:
                for person in identities:
                    key = f'{y}-{product}-{person}'
                    rows.append(dict(label=y, product_id=f'p{y}-{product}', split=split, sample_id=key,
                        identity_group_id=f'i{person}', regeneration_family_id=key,
                        portrait_reference_sha256=f'portrait-{person}', image_sha256=key))
    config = dict(split_seed=20261203, folds=5, inner_identity_count=2, inner_product_fraction=.2)
    return rows, np.ones((len(rows), 3), bool), config


def test_products_identities_and_official_test_are_disjoint():
    rows, valid, config = example()
    folds = make_folds(rows, valid, config)
    seen = []
    for fold in folds:
        for key in ('product_id', 'identity_group_id', 'portrait_reference_sha256'):
            sets = [{rows[i][key] for i in fold['indices'][split]} for split in ('train', 'validation', 'development_holdout')]
            assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        assert all(rows[i]['split'] != 'test' for ids in fold['indices'].values() for i in ids)
        seen.extend(fold['indices']['development_holdout'])
    assert len(seen) == len(set(seen)) == 20


def test_missing_geometry_is_counted_and_not_silently_replaced():
    rows, valid, config = example()
    target = next(i for i, row in enumerate(rows) if row['split'] == 'validation')
    valid[target, 1] = False
    folds = make_folds(rows, valid, config)
    assert all(target not in f['indices']['development_holdout'] for f in folds)
    assert all(target in f['excluded']['geometry_missing'] for f in folds)


def test_leaking_source_portrait_is_rejected_even_when_identity_differs():
    rows, valid, config = example()
    for row in rows:
        row['portrait_reference_sha256'] = 'leaking-portrait'
    with pytest.raises(ValueError, match='leakage'):
        make_folds(rows, valid, config)


def test_pooled_features_match_existing_mean_linear_normalization():
    tokens = torch.randn(4, 4, 16, 384)
    features = pooled_inputs(tokens)
    expected = torch.nn.functional.normalize(tokens[:, 1:].mean((1, 2)), dim=1)
    torch.testing.assert_close(features['all'], expected)
    torch.testing.assert_close(features['center'], torch.nn.functional.normalize(tokens[:, 2].mean(1), dim=1))
    altered = tokens.clone(); altered[:, 0] = 10000
    for key in features:
        torch.testing.assert_close(features[key], pooled_inputs(altered)[key])


@pytest.fixture
def probe_collection(tmp_path):
    from camera_glasses.experiments.records import sha256, write_json
    from tools.training.product_disjoint_regions import train_one
    rows, valid, config = example()
    selected = [i for i, row in enumerate(rows) if row['split'] != 'test']
    rows, valid = [rows[i] for i in selected], valid[selected]
    config.update(method='product_disjoint_regions', dataset_id='fixture', dataset_revision='fixture',
                  seed=42, seeds=[42], policies=['all'], epochs=1, batch_size=256, lr=.01, weight_decay=.01)
    folds = make_folds(rows, valid, config)
    torch.manual_seed(42)
    features = pooled_inputs(torch.randn(len(rows), 4, 16, 384))
    labels = torch.tensor([row['label'] for row in rows])
    snapshot = tmp_path / 'source-snapshot' / 'source.py'
    snapshot.parent.mkdir(); snapshot.write_text('fixture source\n')
    shared = dict(source_sha256={'source.py': sha256(snapshot)})
    write_json(tmp_path / 'config.json', config)
    write_json(tmp_path / 'folds.json', dict(folds=folds,
        eligible_sample_ids=[r['sample_id'] for r in rows], official_test_used=False))
    write_json(tmp_path / 'provenance.json', dict(config=config, git_commit='fixture', git_dirty=True,
        command=['fixture'], started_at='fixture', python='fixture', **shared))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        runs = [train_one(config, fold, 'all', 42, features, labels, rows, tmp_path, shared) for fold in folds]
    finally:
        torch.set_num_threads(old_threads)
    write_json(tmp_path / 'summary.json', dict(method=config['method'], runs=runs, completed=5,
        folds_sha256=sha256(tmp_path / 'folds.json'), config_sha256=sha256(tmp_path / 'config.json'),
        official_test_evaluations=0, independent_final_test=False, physical_component_claim_supported=False))
    write_json(tmp_path / 'status.json', dict(state='completed', completed=5))
    return tmp_path


def test_aggregate_run_validates_every_completed_child(probe_collection):
    from tools.experiments.validate_run import validate
    result = validate(probe_collection)
    assert result['valid'] is True
    assert result['completed_runs'] == 5
    assert result['official_test_evaluations'] == 0


@pytest.mark.parametrize('damage', ['missing_child', 'duplicate_run', 'changed_config', 'changed_source', 'changed_child_summary'])
def test_aggregate_run_rejects_incomplete_or_changed_records(probe_collection, damage):
    from camera_glasses.experiments.records import write_json
    from tools.experiments.validate_run import validate
    root = probe_collection
    if damage == 'missing_child':
        (root / 'fold-0-all-s42' / 'status.json').unlink()
    elif damage == 'changed_source':
        (root / 'source-snapshot' / 'source.py').write_text('tampered\n')
    else:
        path = root / ('config.json' if damage == 'changed_config' else 'summary.json')
        if damage == 'changed_child_summary':
            path = root / 'fold-0-all-s42' / 'summary.json'
        data = json.loads(path.read_text())
        if damage == 'duplicate_run':
            data['runs'][0] = data['runs'][1]
        elif damage == 'changed_config':
            data['seeds'] = [43]
        else:
            data['best_epoch'] = 99
        write_json(path, data)
    with pytest.raises((ValueError, FileNotFoundError)):
        validate(root)
