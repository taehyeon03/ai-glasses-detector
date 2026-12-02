"""Select fixed quarter-point frames without consulting model scores."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from camera_glasses.data.aspect_ratio import letterbox
from camera_glasses.data.image_transforms import geometry
from camera_glasses.data.source_permissions import assert_source, REGISTRY
from camera_glasses.experiments.records import sha256, write_json
from camera_glasses.evaluation.video import git_state
from camera_glasses.training.input_regions import now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', action='append', required=True)
    parser.add_argument('--cases', action='append', required=True)
    parser.add_argument('--detector', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    sources, cases = {}, {}
    for filename in args.sources:
        sources.update(json.loads(Path(filename).read_text()))
    for filename in args.cases:
        cases.update({r['id']: r for r in json.loads(Path(filename).read_text())['cases']})
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    (root / 'review').mkdir()
    write_json(root / 'status.json', dict(state='running', started_at=now()))
    try:
        detector = cv2.FaceDetectorYN.create(args.detector, '', (224, 224), .6, .3, 5000)
        records, metadata, failures = [], [], []
        selection = dict(fractions=[.25, .5, .75], policy='Fixed fractional frame indices in every permitted video; no model or pose selection',
                         pose_status='unreviewed; never label these frames frontal')
        write_json(root / 'selection.json', selection)
        for case_id, source in sources.items():
            case = cases[case_id]
            digest = sha256(source['path'])
            assert_source(dict(case_id=case_id, source_sha256=digest), use='region_analysis')
            labels = {s['label'] for s in case['segments']}
            if case['review']['status'] != 'confirmed' or digest != case['source_sha256'] or len(labels) != 1:
                raise ValueError('Unconfirmed or mismatched case: ' + case_id)
            label = {'ordinary_glasses': 0, 'camera_glasses': 1}[next(iter(labels))]
            cap = cv2.VideoCapture(source['path'])
            count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or count < 4 or fps <= 0:
                raise ValueError('Unreadable video: ' + case_id)
            for fraction in selection['fractions']:
                index = int((count - 1) * fraction)
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = cap.read()
                if not ok:
                    failures.append(dict(case_id=case_id, frame_index=index, reason='decode_failed'))
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sid = hashlib.sha256(f'{digest}:{index}:fixed-quarter-v1'.encode()).hexdigest()[:24]
                image = Image.fromarray(rgb)
                path = root / 'review' / (sid + '.png')
                image.save(path)
                small, _ = letterbox(image, 224)
                detector.setScoreThreshold(.6)
                _, faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
                if faces is None:
                    detector.setScoreThreshold(.3)
                    _, faces = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
                info = geometry(faces[0], 224) if faces is not None and len(faces) == 1 else None
                record = dict(sample_id=sid, case_id=case_id, source_video_sha256=digest, frame_index=index,
                              time=index / fps, label=label, view='uncertain',
                              rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
                records.append(record)
                metadata.append(dict(record, path=str(path.resolve()), geometry=info))
            cap.release()
        write_json(root / 'review/metadata.json', dict(rows=metadata))
        write_json(root / 'scan-manifest.json', dict(role='development_only', selection_policy=selection['policy'],
            metadata_sha256=sha256(root / 'review/metadata.json'), view_review_sha256=sha256(root / 'selection.json'), records=records))
        write_json(root / 'preparation.json', dict(command=sys.argv, **git_state(), permission_registry_sha256=sha256(REGISTRY),
            detector_sha256=sha256(args.detector), source_files={p: sha256(p) for p in args.sources + args.cases},
            sampling_fractions=selection['fractions'], n_sources=len(sources), n_frames=len(records),
            geometry_missing=sum(r['geometry'] is None for r in metadata), decode_failures=failures,
            product_independent=False, source_permissions_checked=True))
        write_json(root / 'status.json', dict(state='completed', finished_at=now()))
        print(json.dumps(dict(frames=len(records), geometry_missing=sum(r['geometry'] is None for r in metadata))))
    except BaseException as error:
        write_json(root / 'status.json', dict(state='failed', finished_at=now(), error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == '__main__':
    main()
