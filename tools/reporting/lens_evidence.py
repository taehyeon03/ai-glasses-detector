"""Summarize a completed source-intervention run and draw numeric figures."""
import argparse
import json
from pathlib import Path

from camera_glasses.evaluation.lens_statistics import summarize
from camera_glasses.experiments.records import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.run)
    if json.loads((root / 'status.json').read_text())['state'] != 'completed':
        raise ValueError('Inference is not complete')
    config = json.loads((root / 'config.json').read_text())
    effects = json.loads((root / 'effects.json').read_text())
    designs = json.loads((root / 'design.json').read_text())['records']
    summary = summarize(effects['rows'], designs, effects['skipped'], config)
    provenance = json.loads((root / 'provenance.json').read_text())
    source = Path(config['reference_manifest'])
    if sha256(source) != provenance['manifest_sha256']:
        raise ValueError('Source manifest changed after inference')
    (root / 'source-manifest.json').write_bytes(source.read_bytes())
    summary.update(effects_sha256=sha256(root / 'effects.json'), design_sha256=sha256(root / 'design.json'),
                   predictions_sha256=sha256(root / 'predictions.jsonl'))
    write_json(root / 'summary.json', summary)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'summary.json', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams['svg.fonttype'] = 'none'
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, kind in zip(axes, config['models']):
        for offset, (metric, label, color) in enumerate([
            ('reference_drop', 'Remove hypothesized camera', '#427d9a'),
            ('reference_texture_excess', 'Drop beyond texture controls', '#b66950'),
        ]):
            estimates = [summary['cohorts']['frontal_reference_hypothesis'][f'{kind}/trained/{op}'][metric]
                         for op in config['operators']]
            x = np.arange(len(estimates)) + (offset - .5) * .22
            y = np.array([e.get('mean', 0) for e in estimates]) * 100
            limits = np.array([e.get('interval95', [0, 0]) for e in estimates]) * 100
            axis.errorbar(x, y, yerr=[np.maximum(0, y - limits[:, 0]), np.maximum(0, limits[:, 1] - y)],
                          fmt='o', capsize=4, color=color, label=label)
        axis.axhline(0, color='#444444', linewidth=.8)
        axis.set_xticks(range(len(config['operators'])), config['operators'], rotation=15)
        axis.set_title(kind.replace('_', ' '))
    axes[0].set_ylabel('Camera-class probability drop (percentage points)')
    figure.suptitle('Frontal reference hypotheses; ordinary 95% intervals over video/seed clusters')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .91), ncol=2, frameon=False, fontsize=9)
    figure.text(.5, .015, 'Identity is unconfirmed. This figure alone cannot establish use of the physical camera aperture.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .05, 1, .84))
    svg = output / 'source-removal.svg'
    figure.savefig(svg, bbox_inches='tight')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    figure.savefig(output / 'source-removal.png', dpi=160, bbox_inches='tight')
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, kind in zip(axes, config['models']):
        estimates = [summary['cohorts']['frontal_reference_hypothesis'][f'{kind}/trained/{op}']['reference_minus_other'] for op in config['operators']]
        y = np.array([e.get('mean', 0) for e in estimates]) * 100
        limits = np.array([e.get('interval95', [0, 0]) for e in estimates]) * 100
        axis.errorbar(range(len(y)), y, yerr=[np.maximum(0, y-limits[:, 0]), np.maximum(0, limits[:, 1]-y)], fmt='o', capsize=4)
        axis.axhline(0, color='#555555', linewidth=.8)
        axis.set_xticks(range(len(y)), config['operators'], rotation=15)
        axis.set_title(kind.replace('_', ' '))
    axes[0].set_ylabel('Hypothesized camera drop minus indicator drop (pp)')
    figure.suptitle('Paired reference candidates: two videos / three frontal images')
    figure.text(.5, .015, 'Exploratory 95% intervals. Positive favors the camera hypothesis; physical identity remains unconfirmed.', ha='center', fontsize=8)
    figure.tight_layout(rect=(0, .05, 1, .9))
    svg = output / 'camera-versus-indicator.svg'
    figure.savefig(svg, bbox_inches='tight')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    figure.savefig(output / 'camera-versus-indicator.png', dpi=160, bbox_inches='tight')
    plt.close(figure)
    print(json.dumps(dict(n_analyzed=summary['n_analyzed_frames'], outside=summary['all_candidates_outside_active_inputs'], gates=summary['claim_gates'])))


if __name__ == '__main__':
    main()
