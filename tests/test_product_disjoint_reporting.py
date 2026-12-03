import numpy as np

from tools.reporting.product_disjoint_regions import product_balanced_accuracy, paired_contrast
from tools.reporting.product_disjoint_appearance import binary_auc, paired_auc_contrast


def test_product_metric_does_not_weight_frequent_products_more():
    rows = []
    for label in (0, 1):
        rows += [dict(product_id=f'large-{label}', truth=label, prediction=label)] * 100
        rows += [dict(product_id=f'small-{label}', truth=label, prediction=1-label)]
    assert product_balanced_accuracy(rows) == .5


def test_auc_preserves_ties_and_is_invariant_to_monotonic_shift():
    labels, values = [0, 0, 1, 1], [.1, .2, .2, .3]
    assert binary_auc(labels, values) == .875
    assert binary_auc(labels, np.asarray(values) - .4) == .875
    assert binary_auc([0, 1], [.2, .2]) == .5


def test_paired_bootstrap_uses_product_units_not_frame_duplicates():
    a, b = [], []
    for label in (0, 1):
        for product in range(2):
            for seed in (42, 43):
                row = dict(sample_id=f'{label}-{product}', truth=label, product_id=f'p{label}-{product}',
                           identity_group_id='i', seed=seed, fold=product)
                a.append(dict(row, prediction=label))
                b.append(dict(row, prediction=1-label))
    config = dict(seeds=[42, 43], folds=2, bootstrap_seed=1, bootstrap_repeats=50, primary_family_size=6)
    # A single identity cannot support a leave-identity-out estimate.
    for i, row in enumerate(a):
        row['identity_group_id'] = str(i % 2)
        b[i]['identity_group_id'] = str(i % 2)
    result = paired_contrast(a, b, config)
    assert result['mean_difference'] == 1
    assert result['conditional_product_interval95'] == [1, 1]
    assert result['n_products'] == 4
    assert result['joint_product_identity_uncertainty_supported'] is False


def test_paired_auc_common_shift_has_zero_effect_in_every_resample():
    a, b = [], []
    for label in (0, 1):
        for product in range(4):
            for seed in (42, 43):
                row = dict(sample_id=f'{label}-{product}', product_id=f'p{label}-{product}',
                           truth=label, fold=product % 2, seed=seed)
                a.append(dict(row, camera_probability=.1 + .7 * label + .01 * product))
                b.append(dict(row, camera_probability=.7 * label + .01 * product))
    config = dict(seeds=[42, 43], folds=2, bootstrap_seed=1, bootstrap_repeats=50, primary_family_size=12)
    result = paired_auc_contrast(a, b, config)
    assert result['mean_difference'] == 0
    assert result['conditional_family_adjusted_interval'] == [0, 0]
