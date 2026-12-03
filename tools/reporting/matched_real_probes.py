"""Use all frozen product-disjoint probe weights on the same real features."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from camera_glasses.experiments.records import append_jsonl, metrics, sha256, write_json
from tools.experiments.validate_run import validate
from tools.reporting.product_disjoint_appearance import binary_auc


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True)
    parser.add_argument('--training', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, training, output = Path(args.features), Path(args.training), Path(args.output)
    verification = validate(source)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    saved = torch.load(source / 'local-means.pt', map_location='cpu', weights_only=True)
    positions = [i for i, r in enumerate(saved['records']) if r['group'] == 'all' or r['operator'] in ('original', 'identity')]
    records = [saved['records'][i] for i in positions]
    features = F.normalize(saved['means'][positions].mean(1), dim=1)
    config = json.loads((training / 'config.json').read_text())
    results, hashes = defaultdict(list), {}
    operators = sorted({r['operator'] for r in records})
    for fold in range(config['folds']):
        for seed in config['seeds']:
            run = training / f'fold-{fold}-all-s{seed}'
            hashes[run.name] = sha256(run / 'checkpoint.pt')
            if hashes[run.name] != json.loads((run / 'summary.json').read_text())['checkpoint_sha256']:
                raise ValueError('Checkpoint changed')
            model = torch.nn.Linear(384, 2)
            model.load_state_dict(torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=True)['model'])
            logits = model(features); probabilities = logits.softmax(1)[:, 1]
            for operator in operators:
                ids = [i for i, r in enumerate(records) if r['operator'] == operator]
                selected = [records[i] for i in ids]
                if len({r['sample_id'] for r in selected}) != len(selected):
                    raise ValueError('A frame repeated within model and condition')
                labels = torch.tensor([r['label'] for r in selected], dtype=torch.long)
                probs = probabilities[ids].tolist(); predictions = [int(p >= .5) for p in probs]
                result = metrics(labels.tolist(), predictions, F.cross_entropy(logits[ids], labels).item())
                videos = defaultdict(list)
                for r, p in zip(selected, probs):
                    videos[r['case_id']].append((r['label'], p))
                video_scores = [(items[0][0], np.mean([p for _, p in items])) for items in videos.values()]
                result.update(fold=fold, seed=seed, frame_auc=binary_auc(labels, probs),
                    video_mean_score_auc=binary_auc([y for y, _ in video_scores], [p for _, p in video_scores]))
                results[operator].append(result)
                for r, p, pred in zip(selected, probs, predictions):
                    append_jsonl(output / 'predictions.jsonl', dict(sample_id=r['sample_id'], case_id=r['case_id'],
                        truth=r['label'], prediction=pred, probability=p, fold=fold, seed=seed, operator=operator))
    names = ('accuracy', 'macro_f1', 'camera_recall', 'false_positive_rate', 'frame_auc', 'video_mean_score_auc')
    means = {operator: {name: float(np.mean([r[name] for r in values])) for name in names} for operator, values in results.items()}
    effect_rows = []
    by_model = {operator: {(r['fold'], r['seed']): r for r in values} for operator, values in results.items()}
    for operator in operators:
        if operator in ('original', 'identity'):
            continue
        changes = [{name: baseline[name] - by_model[operator][key][name] for name in names}
                   for key, baseline in by_model['original'].items()]
        effect_rows.append(dict(operator=operator, mean_drop={name: float(np.mean([r[name] for r in changes])) for name in names},
            models_with_auc_drop=sum(r['frame_auc'] > 0 for r in changes), n_models=len(changes)))
    write_json(output / 'comparison.json', dict(results=dict(results), means=means, effects=effect_rows,
        source_validation=verification, checkpoint_sha256=hashes, predictions_sha256=sha256(output / 'predictions.jsonl'),
        training_performed=False, model_selected_using_real_data=False, real_product_exposure='not verified',
        independent_final_test=False, physical_component_claim_supported=False,
        interpretation='Mean of within-model measurements for 15 fixed models on the same 27 real development frames. Model repetitions are not new people, frames, or products.'))
    print(json.dumps(dict(means=means, effects=effect_rows), indent=2))


if __name__ == '__main__':
    main()
