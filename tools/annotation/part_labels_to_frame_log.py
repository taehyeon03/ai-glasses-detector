"""Write the synthetic validation and test splits of the camera-part labels as frame-log rows (Z0 model).

The labelling run (tools.annotation.zone_camera_parts on every image) already scored each dataset image
with the zero-shot camera-part pipeline. This tool writes those scores in the shared frame-log format
(tools.evaluation.score_comparison_frames.COLUMNS), so that the common reports can read them.
Score: highest part score, 0 without a part. Rows without a glasses geometry get no score (reason no_face).
Input:  --zoned zoned.jsonl, --metadata mobile-views-v1/metadata.json
Output: --out CSV (sets 'validation' and 'test')
"""
import argparse
import csv
import json
from pathlib import Path

from tools.annotation.zone_camera_parts import score as part_score
from tools.evaluation.score_comparison_frames import COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--zoned', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--model', default='Z0-zero-shot-camera-parts')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    zoned = {}
    for line in Path(args.zoned).read_text().splitlines():
        r = json.loads(line)
        zoned[r['sample_id']] = r['parts']
    rows = json.loads(Path(args.metadata).read_text())['rows']
    with open(args.out, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        for split in ('validation', 'test'):
            for index, r in enumerate(x for x in rows if x['split'] == split):
                parts = zoned.get(r['sample_id'])
                score = '' if parts is None else (max(part_score(p, True) for p in parts) if parts else 0.)
                writer.writerow(dict(model=args.model, set=split, clip_id=r['sample_id'], frame_idx=index, t=0., label=r['label'],
                                     score=score, glasses_found=int(parts is not None),
                                     reason='scored' if parts is not None else 'no_face', device='pc-5070ti-gpu'))


if __name__ == '__main__':
    main()
