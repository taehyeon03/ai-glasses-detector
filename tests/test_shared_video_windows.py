import tempfile
import unittest
from pathlib import Path
import numpy as np
from tools.evaluation.export_video_windows import export,plan_windows
from tools.evaluation.score_video_windows import score_dataset
import json


def fixture():
    return dict(cases=[dict(id='positive',url='fixture://positive',review=dict(status='pending_human_review'),
                           segments=[dict(start='0:00',end='0:05',label='camera_glasses',view='frontal')]),
                       dict(id='negative',url='fixture://negative',review=dict(status='pending_human_review'),
                           segments=[dict(start='0:00',end='0:02',label='ordinary_glasses',view='frontal')])])


class SharedWindowTests(unittest.TestCase):
    def test_positive_only_video_does_not_claim_binary_f1(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=fixture();data['cases']=data['cases'][:1]
            def decode(video,start,end,fps):
                for i in range(10):yield start+i/fps,np.full((8,8,3),i,np.uint8)
            export(data,root,resolver=lambda url:{},decoder=decode)
            dataset=json.loads((root/'dataset.json').read_text())
            predictions=[dict(frame_id=f['frame_id'],rgb_sha256=f['rgb_sha256'],camera_score=.9) for f in dataset['frames']]
            report=score_dataset(dataset,predictions)
            self.assertIsNone(report['decided_metrics']['macro_f1'])
            self.assertIsNone(report['decided_metrics']['false_positive_rate'])
            self.assertEqual(report['camera_recall_including_abstentions'],1.)

    def test_export_and_model_independent_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def decode(video,start,end,fps):
                for i in range(int((end-start)*fps)):yield start+i/fps,np.full((8,8,3),i,np.uint8)
            result=export(fixture(),root,resolver=lambda url:{},decoder=decode)
            self.assertEqual(result['n_frames'],20)
            data=json.loads((root/'dataset.json').read_text());labels={w['inspection_id']:w['label'] for w in data['windows']}
            predictions=[dict(frame_id=f['frame_id'],rgb_sha256=f['rgb_sha256'],camera_score=.9 if labels[f['inspection_id']]=='camera_glasses' else .1) for f in data['frames']]
            report=score_dataset(data,predictions)
            self.assertEqual(report['decided_metrics']['confusion_matrix'],[[1,0],[0,1]])
            report=score_dataset(data,predictions[1:])
            self.assertEqual(report['n_abstained'],1)
            self.assertEqual(report['camera_recall_including_abstentions'],0)
            predictions[0]['rgb_sha256']='wrong'
            with self.assertRaises(ValueError):score_dataset(data,predictions)

    def test_nonoverlapping_windows_keep_short_tail(self):
        windows=plan_windows(fixture(),all_windows=True)
        self.assertEqual([(w['start'],w['end']) for w in windows[:3]],[(0,2),(2,4),(4,5)])

    def test_download_failures_remain_in_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def fail(url):raise RuntimeError('fixture unavailable')
            export(fixture(),root,resolver=fail)
            report=score_dataset(json.loads((root/'dataset.json').read_text()),[])
            self.assertEqual(report['n_binary'],2)
            self.assertEqual(report['n_abstained'],2)

    def test_local_inputs_never_fall_back_to_online(self):
        from tools.evaluation.export_video_windows import local_resolver,validate_local_set
        data=validate_local_set(dict(cases=[dict(id='own',segments=[dict(start='0:00',end='0:02',label='unknown')])]))
        resolver=local_resolver(data,{})
        with self.assertRaisesRegex(ValueError,'online fallback is disabled'):resolver('local://own')

    def test_local_path_is_relative_to_mapping_file(self):
        from tools.evaluation.export_video_windows import load_local_sources
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sources.json'
            path.write_text(json.dumps({'own':{'path':'original.mp4','permission_basis':'self_recorded'}}))
            self.assertEqual(load_local_sources(path)['own']['path'],str(Path(directory)/'original.mp4'))

    def test_rotation_metadata_matches_ffmpeg_display_dimensions(self):
        from unittest.mock import patch
        from tools.evaluation.export_video_windows import local_resolver
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'portrait.mp4';video.write_bytes(b'fixture')
            data=dict(cases=[dict(id='portrait')]);resolve=local_resolver(data,{'portrait':{'path':str(video)}})
            probe=json.dumps(dict(streams=[dict(width=1920,height=1080,side_data_list=[dict(rotation=-90)])]))
            with patch('tools.evaluation.export_video_windows.subprocess.check_output',return_value=probe):
                result=resolve('local://portrait')
            self.assertEqual((result['width'],result['height']),(1080,1920))
            self.assertEqual((result['encoded_width'],result['encoded_height']),(1920,1080))
