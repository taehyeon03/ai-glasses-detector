"""Plot confusion counts while retaining the abstention column."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--preview', required=True)
    args = parser.parse_args()
    summary = json.loads(Path(args.summary).read_text())
    names = ['Initial MobileNet', 'DINOv2 max head', 'DINOv2 mean head']
    plt.rcParams['svg.fonttype'] = 'none'
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    maximum = max(summary['class_counts'].values())
    for axis, name, result in zip(axes, names, summary['models'].values()):
        matrix = np.array(result['confusion_with_abstentions'])
        axis.imshow(matrix, cmap='Blues', vmin=0, vmax=maximum)
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, str(value), ha='center', va='center',
                      color='white' if value > maximum / 2 else '#17283b', fontsize=17)
        axis.set_xticks(range(3), ['Ordinary', 'Camera', 'Abstain'])
        axis.set_yticks(range(2), ['Ordinary', 'Camera'])
        axis.set_xlabel('Prediction')
        axis.set_title(f"{name}\nMacro-F1: {result['decided_metrics']['macro_f1']:.2%}")
    axes[0].set_ylabel('Provisional truth')
    figure.suptitle('YouTube frontal development subset: 37 windows from 13 videos')
    figure.text(.5, .045, 'F1 uses the same 35 decided windows; 2 abstentions per model. '
                'EMA alpha=0.3, threshold=0.5.', ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .09, 1, .92))
    figure.savefig(args.output, bbox_inches='tight')
    if Path(args.output).suffix == '.svg':
        path = Path(args.output)
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    figure.savefig(args.preview, dpi=160, bbox_inches='tight')
    plt.close(figure)


if __name__ == '__main__':
    main()
