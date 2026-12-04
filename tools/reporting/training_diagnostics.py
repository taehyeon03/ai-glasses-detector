"""Judge over- and underfitting from each run's per-epoch records, and mirror the runs to W&B.

Input: one or more folders. Every metrics.jsonl below them is one training run. Each line holds
one split ('train', 'validation') for one epoch, as the trainers in camera_glasses.training write it.
The train rows are evaluated on unaugmented train inputs after each epoch.

Rules (fixed before looking at the new runs):
  generalization gap   train macro-F1 minus validation macro-F1 at the selected epoch
  validation loss rise last validation loss / lowest validation loss - 1
  overfitting          rise >= 10% while the train loss kept falling after the lowest validation loss,
                       or gap >= 0.05
  not converged        train macro-F1 < 0.95 at the last epoch, or the validation loss was still
                       falling by >= 5% over the last quarter of the epochs
  fit                  none of the above
The test split is read only from the final record written after selection. It never enters these rules.

Output: OUT/training-diagnostics.json, OUT/training-diagnostics.md, OUT/curves/<run>.png
With --wandb ENTITY/PROJECT (or --wandb default), every run is logged once: config, per-epoch
metrics, step loss, final metrics, the verdict and the learning-curve figure. No images of faces,
no predictions and no checkpoints are uploaded. OUT/wandb-ledger.json remembers what was sent.
Usage: python -m tools.reporting.training_diagnostics --runs DIR [DIR ...] --out DIR [--wandb ENTITY/PROJECT]
"""
import argparse
import hashlib
import json
from pathlib import Path

GAP_LIMIT = .05
RISE_LIMIT = .10
TRAIN_F1_FLOOR = .95
LATE_FALL = .05


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def epochs_of(rows):
    table = {}
    for row in rows:
        if row.get('split') in ('train', 'validation') and 'epoch' in row:
            table.setdefault(row['epoch'], {})[row['split']] = row
    return [(epoch, table[epoch]) for epoch in sorted(table)]


def selected_epoch(run, epochs):
    summary = run / 'summary.json'
    if summary.exists():
        best = json.loads(summary.read_text()).get('best_epoch')
        if isinstance(best, int) and best >= 1:
            return best
    scored = [(e, s['validation']['macro_f1']) for e, s in epochs if 'validation' in s]
    return max(scored, key=lambda item: item[1])[0] if scored else None


def diagnose(run):
    epochs = epochs_of(read_jsonl(run / 'metrics.jsonl'))
    both = [(e, s) for e, s in epochs if 'train' in s and 'validation' in s]
    if not both:
        return dict(run=str(run), verdict='no per-epoch train and validation records', epochs=len(epochs))
    val_loss = [s['validation'].get('loss') for _, s in both]
    train_loss = [s['train'].get('loss') for _, s in both]
    chosen = selected_epoch(run, both) or both[-1][0]
    at = dict(both).get(chosen, both[-1][1])
    gap = at['train']['macro_f1'] - at['validation']['macro_f1']
    result = dict(run=str(run), epochs=len(both), selected_epoch=chosen,
                  train_f1_selected=at['train']['macro_f1'], validation_f1_selected=at['validation']['macro_f1'],
                  generalization_gap=gap, train_f1_last=both[-1][1]['train']['macro_f1'],
                  validation_fpr_selected=at['validation'].get('false_positive_rate'),
                  validation_recall_selected=at['validation'].get('camera_recall'))
    reasons = []
    if all(v is not None for v in val_loss) and len(both) >= 2:
        low = min(range(len(val_loss)), key=val_loss.__getitem__)
        rise = val_loss[-1] / val_loss[low] - 1 if val_loss[low] > 0 else 0.
        train_fell = train_loss[-1] is not None and train_loss[low] is not None and train_loss[-1] < train_loss[low]
        result.update(lowest_validation_loss_epoch=both[low][0], validation_loss_rise=rise, train_loss_fell_after=train_fell)
        if rise >= RISE_LIMIT and train_fell:
            reasons.append(f'validation loss rose {rise:.0%} after epoch {both[low][0]} while train loss fell')
        quarter = max(1, len(val_loss) // 4)
        if len(val_loss) > quarter and val_loss[-1 - quarter] > 0:
            late = 1 - val_loss[-1] / val_loss[-1 - quarter]
            result['late_validation_loss_fall'] = late
            if late >= LATE_FALL:
                reasons.append(f'validation loss still fell {late:.0%} over the last {quarter} epochs')
    if gap >= GAP_LIMIT:
        reasons.append(f'train-validation macro-F1 gap {gap:.3f}')
    if result['train_f1_last'] < TRAIN_F1_FLOOR:
        reasons.append(f"train macro-F1 {result['train_f1_last']:.3f} at the last epoch")
    over = any('rose' in r or 'gap' in r for r in reasons)
    under = any('still fell' in r or 'train macro-F1' in r for r in reasons)
    result['verdict'] = 'overfitting and not converged' if over and under else 'overfitting' if over else 'not converged' if under else 'fit'
    result['reasons'] = reasons
    test = run / 'test-final.json'
    if test.exists():
        final = json.loads(test.read_text())
        result.update(test_f1=final.get('macro_f1'), test_fpr=final.get('false_positive_rate'), test_recall=final.get('camera_recall'))
    return result


def plot(run, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs = [(e, s) for e, s in epochs_of(read_jsonl(run / 'metrics.jsonl')) if 'train' in s and 'validation' in s]
    if not epochs:
        return None
    x = [e for e, _ in epochs]
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for split, style in (('train', '-'), ('validation', '--')):
        axes[0].plot(x, [s[split].get('loss') for _, s in epochs], style, label=split)
        axes[1].plot(x, [s[split]['macro_f1'] for _, s in epochs], style, label=split)
    axes[2].plot(x, [s['validation'].get('false_positive_rate') for _, s in epochs], label='validation FPR')
    axes[2].plot(x, [s['validation'].get('camera_recall') for _, s in epochs], label='validation recall')
    for axis, title in zip(axes, ('loss', 'macro-F1', 'validation FPR and recall')):
        axis.set_title(title); axis.set_xlabel('epoch'); axis.legend(fontsize=8)
    figure.suptitle(run.name, fontsize=9)
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=110)
    plt.close(figure)
    return out


def run_name(run, base):
    try:
        return str(run.relative_to(base)).replace('/', '__')
    except ValueError:
        return run.name


def sync_wandb(run, name, diagnosis, figure, destination, ledger):
    import wandb
    metrics = run / 'metrics.jsonl'
    digest = hashlib.sha256(metrics.read_bytes()).hexdigest()
    if ledger.get(str(run), {}).get('metrics_sha256') == digest:
        return ledger[str(run)]['wandb_id']
    config = json.loads((run / 'config.json').read_text()) if (run / 'config.json').exists() else {}
    provenance = json.loads((run / 'provenance.json').read_text()) if (run / 'provenance.json').exists() else {}
    entity, project = destination
    tracker = wandb.init(entity=entity, project=project, name=name, group=run.parent.name, job_type='training',
                         config=dict(config, run_dir=str(run), git_commit=provenance.get('git_commit'),
                                     git_dirty=provenance.get('git_dirty')),
                         dir=str(Path(ledger['_out'])), reinit='create_new', save_code=False,
                         settings=wandb.Settings(disable_git=True, console='off', x_disable_stats=True))
    steps = read_jsonl(run / 'steps.jsonl')
    stride = max(1, len(steps) // 4000)
    for row in steps[::stride]:
        if 'step' in row and row.get('loss') is not None:
            tracker.log({'step/loss': row['loss'], 'step/lr': row.get('lr'), 'step/global': row['step']})
    for epoch, splits in epochs_of(read_jsonl(metrics)):
        record = {'epoch': epoch}
        for split, row in splits.items():
            for key in ('loss', 'accuracy', 'macro_f1', 'false_positive_rate', 'camera_recall', 'augmented_train_loss'):
                if row.get(key) is not None:
                    record[f'{split}/{key}'] = row[key]
            for cls, values in row.get('per_class', {}).items():
                for key in ('precision', 'recall', 'f1'):
                    record[f'{split}/{cls}_{key}'] = values[key]
        tracker.log(record)
    for split in ('train', 'validation', 'test'):
        final = run / f'{split}-final.json'
        if final.exists():
            values = json.loads(final.read_text())
            for key in ('loss', 'accuracy', 'macro_f1', 'false_positive_rate', 'camera_recall'):
                if values.get(key) is not None:
                    tracker.summary[f'final/{split}/{key}'] = values[key]
            if 'confusion_matrix' in values:
                tracker.summary[f'final/{split}/confusion_matrix'] = values['confusion_matrix']
    for key, value in diagnosis.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            tracker.summary[f'diagnosis/{key}'] = value
    tracker.summary['diagnosis/reasons'] = '; '.join(diagnosis.get('reasons', []))
    if figure:
        tracker.log({'diagnosis/curves': wandb.Image(str(figure))})
    tracker.finish()
    ledger[str(run)] = dict(metrics_sha256=digest, wandb_id=tracker.id, name=name)
    return tracker.id


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--wandb', help="ENTITY/PROJECT, or 'default' for the logged-in entity and project camera-glasses")
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ledger_path = out / 'wandb-ledger.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    ledger['_out'] = str(out)
    destination = None
    if args.wandb:
        destination = (None, 'camera-glasses') if args.wandb == 'default' else tuple(args.wandb.split('/', 1))
    results = []
    for base in map(Path, args.runs):
        for metrics in sorted(base.rglob('metrics.jsonl')):
            run = metrics.parent
            name = run_name(run, base.parent)
            diagnosis = diagnose(run)
            diagnosis['name'] = name
            figure = plot(run, out / 'curves' / f'{name}.png')
            if destination:
                try:
                    diagnosis['wandb_id'] = sync_wandb(run, name, diagnosis, figure, destination, ledger)
                except Exception as error:  # a W&B outage must not hide the local diagnosis
                    diagnosis['wandb_error'] = repr(error)
                ledger_path.write_text(json.dumps(ledger, indent=2))
            results.append(diagnosis)
            print(f"{name}: {diagnosis['verdict']}", flush=True)
    (out / 'training-diagnostics.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
    lines = ['| run | epochs | selected | train F1 | val F1 | gap | val loss rise | verdict | reasons |', '|---|---:|---:|---:|---:|---:|---:|---|---|']
    fmt = lambda v: '' if v is None else f'{v:.3f}' if isinstance(v, float) else str(v)
    for r in results:
        lines.append('| ' + ' | '.join([r['name'], fmt(r.get('epochs')), fmt(r.get('selected_epoch')), fmt(r.get('train_f1_selected')),
                                         fmt(r.get('validation_f1_selected')), fmt(r.get('generalization_gap')),
                                         fmt(r.get('validation_loss_rise')), r['verdict'], '; '.join(r.get('reasons', []))]) + ' |')
    (out / 'training-diagnostics.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
