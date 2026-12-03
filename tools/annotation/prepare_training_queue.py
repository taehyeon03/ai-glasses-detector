"""Choose source-training photos before viewing a model's predictions."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from camera_glasses.experiments.records import sha256,write_json


def select(rows,per_class=100,seed=42):
    train=[row for row in rows if row['split']=='train']
    randomizer=random.Random(seed)
    chosen=[]
    for label in [0,1]:
        buckets=defaultdict(list)
        for index,row in enumerate(train):
            if row['label']==label and row.get('geometry') is not None:
                buckets[row['product_id']].append(index)
        for values in buckets.values():randomizer.shuffle(values)
        if sum(map(len,buckets.values()))<per_class:
            raise ValueError('Not enough training images')
        selected=[]
        while len(selected)<per_class:
            for product in sorted(buckets):
                if buckets[product]:selected.append(buckets[product].pop())
                if len(selected)==per_class:break
        chosen.extend(selected)
    return chosen,[train[i]['sample_id'] for i in chosen]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--metadata',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    metadata=json.loads(Path(args.metadata).read_text())
    indices,sample_ids=select(metadata['rows'])
    write_json(args.output,dict(split='train',metadata_sha256=sha256(args.metadata),indices=indices,
        sample_ids=sample_ids,seed=42,selection='product-balanced, class-balanced; model predictions unused',
        status='pending_user_annotation',automatic_boxes_created=False))
    print(f'Prepared {len(indices)} source-training photos. No annotations were created.')


if __name__=='__main__':main()
