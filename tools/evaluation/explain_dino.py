"""Evaluate frozen input controls and perturb influential patches on shared frames."""
import argparse
import json
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from camera_glasses.data.aspect_ratio import letterbox, views
from camera_glasses.data.image_transforms import geometry
from camera_glasses.evaluation.region_occlusion import alter_patch, control_cells, clustered_effect
from camera_glasses.evaluation.video import run_test, summarize_segment, git_state, parse_time
from camera_glasses.experiments.records import append_jsonl, sha256, write_json
from camera_glasses.models.part_prototypes import TeacherForInference, PartMIL, EvidenceStudent
from tools.evaluation.compare_video_models import report
from tools.evaluation.video_dataset import load_set, timeline


def load_head(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    head = PartMIL(384).cuda().eval()
    head.load_state_dict(saved['model'])
    head.requires_grad_(False)
    return head


def camera_values(logits):
    return logits.softmax(-1)[:, 1].cpu().tolist(), (logits[:, 1]-logits[:, 0]).cpu().tolist()


def influential_cell(head, tokens, valid):
    embeddings = F.normalize(head.project(tokens), dim=-1)
    prototype = F.normalize(head.prototypes[1], dim=-1)
    values = (embeddings @ prototype.T).amax(-1)
    # The global route cannot influence a bag that contains local views.
    values[:, 0] = -torch.inf
    values[:, 1:] = values[:, 1:].masked_fill(valid[:, :, None]==0, -torch.inf)
    flat = values.flatten(1).argmax(1).item()
    part, cell = divmod(flat, 16)
    return part-1, cell


class ExplanationRuntime:
    primary_model = 'original_dino_parts'

    @property
    def metadata(self):
        return self.models[self.primary_model].metadata

    def __init__(self, config, source_runs, output):
        self.config, self.output = config, Path(output)
        self.teacher = TeacherForInference(config).cuda().eval().requires_grad_(False)
        self.heads = {}
        for view in config['input_views']:
            for seed in config['seeds']:
                name = f'{view}-s{seed}'
                self.heads[name] = load_head(Path(source_runs)/name/'checkpoint.pt')
        self.heads['original_dino_parts'] = load_head(Path(config['source_teacher_run'])/'checkpoint.pt')
        self.student = EvidenceStudent(pretrained=False).cuda().eval().requires_grad_(False)
        saved = torch.load(Path(config['source_cnn_run'])/'checkpoint.pt', map_location='cpu', weights_only=True)
        self.student.load_state_dict(saved['model'])
        self.detector = cv2.FaceDetectorYN.create(str(Path(config['view_cache'])/'face_detection_yunet_2023mar.onnx'),
                                                '', (224, 224), .6, .3, 5000)
        names = list(self.heads)+['original_cnn_parts']
        names += [f'{model}_{replacement}_{kind}' for model in ['dino', 'cnn']
                  for replacement in ['mean', 'blur'] for kind in ['selected', 'random']]
        self.models = {name: SimpleNamespace(metadata=dict(threshold=.5, mode='frozen_input_comparison',
                                                          display_name=name)) for name in names}
        self.frame_key = ''
        self.current_case = ''
        self.current_label = 'unknown'
        self.current_segments = []

    @torch.no_grad()
    def predict(self, rgb):
        image = Image.fromarray(rgb)
        small, transform = letterbox(image, 224)
        self.detector.setScoreThreshold(.6)
        _, faces = self.detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        if faces is None:
            self.detector.setScoreThreshold(.3)
            _, faces = self.detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        reason = 'multiple_faces' if faces is not None and len(faces)>1 else 'geometry_missing'
        info = geometry(max(faces, key=lambda v:v[2]*v[3]), 224) if faces is not None and len(faces)==1 else None
        values, _ = views(image, info, transform, 224, 112, True) if info is not None else (None, None)
        if values is None:
            comparisons = {name:dict(camera_probability=None, reason=reason) for name in self.models}
            return dict(**next(iter(comparisons.values())), compared_models=comparisons)
        inputs = {key: torch.from_numpy(value).cuda() for key, value in values.items()}
        full = torch.from_numpy(small.transpose(2,0,1)[None].copy()).cuda()
        encoded = self.teacher.encode(torch.cat([full, inputs['global_image']]))
        local = self.teacher.encode(inputs['parts'].flatten(0,1)).reshape(1,3,16,384)
        tokens = torch.cat([encoded[1:2, None], local], dim=1)
        student_tokens = self.student.tokens(inputs['global_image'], inputs['parts'])
        predictions = {}
        empty = inputs['valid'][:, :0]
        for name, head in self.heads.items():
            view = name.rsplit('-s',1)[0]
            selected = encoded[0:1, None] if view=='full_image' else encoded[1:2, None] if view=='glasses_crop' else tokens
            valid = empty if view in {'full_image','glasses_crop'} else inputs['valid']
            probability, _ = camera_values(head(selected, valid))
            predictions[name] = dict(camera_probability=probability[0], reason='scored')
        probability, _ = camera_values(self.student.head(student_tokens, inputs['valid']))
        predictions['original_cnn_parts'] = dict(camera_probability=probability[0], reason='scored')
        if inputs['valid'].sum().item() == 0:
            for name in self.models:
                if name not in predictions:
                    predictions[name] = dict(camera_probability=None, reason='no_valid_local_view')
            return dict(**predictions[self.primary_model], compared_models=predictions)
        for model, head, base_tokens in [('dino', self.heads['original_dino_parts'], tokens),
                                         ('cnn', self.student.head, student_tokens)]:
            part, cell = influential_cell(head, base_tokens, inputs['valid'])
            key = f'{self.current_case}:{self.frame_key}:{model}'
            controls = control_cells(key, cell, self.config['occlusion_random_repeats'], self.config['occlusion_seed'])
            base_probability, base_margin = camera_values(head(base_tokens, inputs['valid']))
            source = values['parts'][0, part]
            for replacement in ['mean','blur']:
                cells = [cell] + controls
                modified = np.stack([alter_patch(source, index, replacement) for index in cells])
                images = torch.from_numpy(modified).cuda()
                if model=='dino':
                    features = self.teacher.encode(images)
                else:
                    from camera_glasses.models.part_prototypes import grid_tokens
                    from camera_glasses.training.mobilenet import normalize
                    features = grid_tokens(self.student.features(normalize(images)))
                altered = base_tokens.expand(len(cells), -1, -1, -1).clone()
                altered[:, part+1] = features
                probabilities, margins = camera_values(head(altered, inputs['valid'].expand(len(cells), -1)))
                # Random controls are summarized within each frame before segment averaging.
                random_probability, random_margin = float(np.mean(probabilities[1:])), float(np.mean(margins[1:]))
                predictions[f'{model}_{replacement}_selected'] = dict(camera_probability=probabilities[0], reason='scored')
                predictions[f'{model}_{replacement}_random'] = dict(camera_probability=random_probability, reason='scored')
                append_jsonl(self.output/'occlusion-frames.jsonl', dict(case_id=self.current_case, frame=self.frame_key,
                    model=model, label=self.current_label, replacement=replacement, part=part, cell=cell, random_cells=controls,
                    baseline_probability=base_probability[0], selected_probability=probabilities[0],
                    random_probability=random_probability, baseline_margin=base_margin[0],
                    selected_margin=margins[0], random_margin=random_margin,
                    selected_drop=base_margin[0]-margins[0], random_drop=base_margin[0]-random_margin,
                    excess_drop=random_margin-margins[0]))
        return dict(**predictions[self.primary_model], compared_models=predictions)


def occlusion_report(root, config):
    rows = [json.loads(line) for line in (root/'occlusion-frames.jsonl').read_text().splitlines()]
    result = {}
    for model in ['dino', 'cnn']:
        for replacement in ['mean','blur']:
            selected = [row for row in rows if row['model']==model and row['replacement']==replacement]
            result[f'{model}_{replacement}'] = {name:clustered_effect(selected, name, config['bootstrap_repeats'])
                                               for name in ['selected_drop', 'random_drop', 'excess_drop']}
            result[f'{model}_{replacement}']['by_part'] = {
                str(part):clustered_effect([row for row in selected if row['part']==part], 'excess_drop', config['bootstrap_repeats'])
                for part in range(3)}
            result[f'{model}_{replacement}']['by_label'] = {
                label:clustered_effect([row for row in selected if row['label']==label], 'excess_drop', config['bootstrap_repeats'])
                for label in ['ordinary_glasses','camera_glasses','no_glasses']}
    write_json(root/'occlusion-summary.json', result)


def verify_continuation(root, previous, current, limit):
    """Permit only orchestration changes when resuming an interrupted evaluation."""
    import ast
    keys = lambda value: {key:item for key,item in value.items() if key!='command' and not key.startswith('git_')}
    if keys(previous) != keys(current):
        raise ValueError('The models, dataset, precision, or evaluation environment changed')
    command = previous['command']
    old_limit = int(command[command.index('--limit')+1]) if '--limit' in command else None
    if limit != old_limit:
        raise ValueError('The case selection changed')
    repository = Path(__file__).resolve().parents[2]
    scoring_files = ['camera_glasses/models/part_prototypes.py','camera_glasses/training/mobilenet.py',
                     'camera_glasses/data/aspect_ratio.py','camera_glasses/data/image_transforms.py',
                     'camera_glasses/evaluation/region_occlusion.py','camera_glasses/evaluation/video.py',
                     'camera_glasses/experiments/records.py','tools/evaluation/video_dataset.py',
                     'tools/evaluation/compare_video_models.py']
    for file in scoring_files:
        original = subprocess.check_output(['git','show',f"{previous['git_commit']}:{file}"],cwd=repository)
        if original != (repository/file).read_bytes():
            raise ValueError(f'Scoring source changed: {file}')
    file = 'tools/evaluation/explain_dino.py'
    original = subprocess.check_output(['git','show',f"{previous['git_commit']}:{file}"],cwd=repository,text=True)
    def scoring_nodes(source):
        return [ast.dump(node,include_attributes=False) for node in ast.parse(source).body
                if isinstance(node,(ast.Import,ast.ImportFrom,ast.ClassDef)) or
                isinstance(node,ast.FunctionDef) and node.name in {'camera_values','influential_cell','occlusion_report'}]
    if scoring_nodes(original) != scoring_nodes(Path(__file__).read_text()):
        raise ValueError('The runtime, perturbations, or summary changed')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    write_json(root/f'resume-{stamp}.json',dict(previous=previous,current=current,
        previous_status=json.loads((root/'status.json').read_text()),same_scoring_sources=scoring_files,
        same_runtime_ast=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=args.resume)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = load_set(config['video_set'])
    identity = dict(config=config, command=sys.argv, **git_state(),
        set_sha256=sha256(config['video_set']), precision='FP32; TF32 disabled',
        shared_geometry=True, labels_used_for_selection=False, python=sys.version, platform=platform.platform(),
        teacher_weights_sha256=sha256(Path(config['teacher_dir'])/'model.safetensors'),
        heads={str(path):sha256(path) for path in Path(args.runs).glob('*/checkpoint.pt')},
        original_teacher_sha256=sha256(Path(config['source_teacher_run'])/'checkpoint.pt'),
        original_cnn_sha256=sha256(Path(config['source_cnn_run'])/'checkpoint.pt'),
        detector_sha256=sha256(Path(config['view_cache'])/'face_detection_yunet_2023mar.onnx'),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    if (root/'config.json').exists():
        if not args.resume:
            raise ValueError('The evaluation output already exists')
        verify_continuation(root,json.loads((root/'config.json').read_text()),identity,args.limit)
    else:
        write_json(root/'config.json',identity)
    (root/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    write_json(root/'status.json', dict(state='running', started_at=datetime.now(timezone.utc).isoformat()))
    completed = []
    try:
        runtime = ExplanationRuntime(config, args.runs, root)
        # Frame keys refer to the decode order, independently of a model's predictions.
        import camera_glasses.evaluation.video as video
        original_frames = video.stream_frames
        def keyed_frames(*values):
            for timestamp, rgb in original_frames(*values):
                runtime.frame_key = str(timestamp)
                runtime.current_label = next((segment['label'] for segment in runtime.current_segments
                    if parse_time(segment['start']) <= timestamp < parse_time(segment['end'])), 'unknown')
                yield timestamp, rgb
        video.stream_frames = keyed_frames
        if args.resume and (root/'occlusion-frames.jsonl').exists():
            rows_path=root/'occlusion-frames.jsonl'
            old_rows=rows_path.read_text().splitlines()
            completed_ids={case['id'] for case in data['cases'] if (root/f"{case['id']}.json").exists()}
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            rows_path.rename(root/f'occlusion-before-resume-{stamp}.jsonl')
            with rows_path.open('w') as stream:
                for line in old_rows:
                    if json.loads(line)['case_id'] in completed_ids:
                        stream.write(line+'\n')
        for case in data['cases'][:args.limit] if args.limit else data['cases']:
            saved=root/f"{case['id']}.json"
            if args.resume and saved.exists():
                completed.append(json.loads(saved.read_text()))
                continue
            runtime.current_case = case['id']
            runtime.current_segments = case['segments']
            record = run_test('shared-frozen-DINOv2', case['url'], ', '.join(timeline(case)),
                              fps=data['defaults']['fps'], runtime=runtime, output_root=root/'runs',
                              note='development analysis; shared geometry; paired perturbations; no saved images')
            if record['status'] != 'completed':
                raise RuntimeError(f"Video failed: {case['id']}: {record['error']}")
            rows = [json.loads(line) for line in (root/'runs'/record['run_id']/'frame-predictions.jsonl').read_text().splitlines()]
            models = {name:[] for name in runtime.models}
            for segment, meta in zip(record['segments'], case['segments']):
                for name in models:
                    frames = [row['compared_models'][name] for row in rows if row['segment_index']==segment['index']]
                    value = summarize_segment(segment, frames, .5)
                    value.update(case_id=case['id'], review=case['review']['status'], training_overlap=case['training_overlap'], view=meta.get('view','mixed'))
                    models[name].append(value)
            item = dict(case_id=case['id'], run_id=record['run_id'], models=models, video=record['video'])
            write_json(root/f"{case['id']}.json", item)
            completed.append(item)
            report(root, completed, list(runtime.models))
            occlusion_report(root, config)
            write_json(root/'progress.json', dict(completed=len(completed), last_case=case['id']))
        write_json(root/'status.json', dict(state='completed', n_videos=len(completed), finished_at=datetime.now(timezone.utc).isoformat()))
    except BaseException:
        write_json(root/'status.json', dict(state='failed', n_videos=len(completed), traceback=traceback.format_exc(), finished_at=datetime.now(timezone.utc).isoformat()))
        raise


if __name__=='__main__':
    main()
