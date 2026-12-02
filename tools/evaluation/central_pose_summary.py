"""Separate visual view candidates without redefining a crop as an object part."""
import argparse
import json
from collections import Counter
from pathlib import Path
from camera_glasses.experiments.records import write_json,sha256
from camera_glasses.evaluation.video import git_state
from tools.evaluation.central_visual_cues import summarize


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--effects',required=True)
    parser.add_argument('--views',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();config=json.loads(Path(args.config).read_text())
    raw=json.loads(Path(args.effects).read_text())['rows'];review=json.loads(Path(args.views).read_text())
    lookup={r['sample_id']:r['view'] for r in review['records']}
    groups={name:[r for r in raw if lookup[r['sample_id']]==name] for name in ['frontal_or_nearfrontal','oblique','side','uncertain']}
    result=dict(primary_frontal=summarize(groups['frontal_or_nearfrontal'],config),
        oblique_exploratory=summarize(groups['oblique'],config),
        support={name:len({r['sample_id'] for r in rows}) for name,rows in groups.items()},
        all_reviewed_views=dict(Counter(lookup.values())),
        correction='The central input is defined geometrically between eye landmarks. It is not an anatomical bridge label.',
        timing=review['timing'],human_confirmed_view_labels=False,**git_state(),
        config_sha256=sha256(args.config),view_review_sha256=sha256(args.views),raw_effects_sha256=sha256(args.effects))
    write_json(args.output,result)


if __name__=='__main__':main()
