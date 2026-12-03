"""Fold static ONNX shapes for old parsers, preserving the selected weights."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from camera_glasses.experiments.records import sha256, write_json


def cast_boolean_gathers(graph):
    """Gather through exact 0/1 integers, since TensorRT 8 rejects BOOL Gather."""
    graph = onnx.shape_inference.infer_shapes(graph)
    types = {v.name:v.type.tensor_type.elem_type for v in list(graph.graph.input)+list(graph.graph.value_info)+list(graph.graph.output)}
    replaced, nodes = [], []
    for node in graph.graph.node:
        if node.op_type != 'Gather' or types.get(node.input[0]) != TensorProto.BOOL:
            nodes.append(node)
            continue
        prefix = node.output[0]+'/legacy_bool_gather'
        before = helper.make_node('Cast',[node.input[0]],[prefix+'/input'],name=prefix+'/cast_in',to=TensorProto.INT32)
        middle = helper.make_node('Gather',[prefix+'/input',node.input[1]],[prefix+'/output'],name=prefix+'/gather')
        middle.attribute.extend(node.attribute)
        after = helper.make_node('Cast',[prefix+'/output'],list(node.output),name=prefix+'/cast_out',to=TensorProto.BOOL)
        nodes.extend([before,middle,after])
        replaced.append(node.name)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    return graph,replaced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle')
    parser.add_argument('--out', required=True)
    parser.add_argument('--legacy-bool-gather', action='store_true')
    args = parser.parse_args()
    source, out = Path(args.bundle), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source/'manifest.json').read_text())
    if sha256(source/'model.onnx') != manifest['model_sha256']:
        raise ValueError('Source graph hash mismatch')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(out/'model.onnx')
    before = ort.InferenceSession(str(source/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    replacements = []
    if args.legacy_bool_gather:
        graph,replacements = cast_boolean_gathers(onnx.load(str(out/'model.onnx')))
        onnx.save(graph,str(out/'model.onnx'))
    options2 = ort.SessionOptions()
    options2.intra_op_num_threads = 4
    after = ort.InferenceSession(str(out/'model.onnx'),sess_options=options2,providers=['CPUExecutionProvider'])
    rng = np.random.RandomState(42)
    cases = []
    for i in range(5):
        feed = {}
        for item in before.get_inputs():
            if item.type == 'tensor(int64)':
                value = np.zeros(item.shape,np.int64)
                value[...,32:288,:] = 1
            else:
                value = rng.uniform(0,255,item.shape).astype(np.float32)
                if item.name == 'valid':
                    value = np.asarray([[1,1,1],[0,0,0],[1,0,0],[0,1,0],[0,0,1]][i],np.float32)[None]
            feed[item.name] = value
        a,b = before.run(None,feed),after.run(None,feed)
        delta = max(float(np.abs(x-y).max()) for x,y in zip(a,b))
        cases.append(dict(case=i,max_abs_error=delta))
    if max(r['max_abs_error'] for r in cases) > .0001:
        raise ValueError('Constant-folding parity failed')
    graph = onnx.load(str(out/'model.onnx'))
    if any(n.domain for n in graph.graph.node):
        raise ValueError('Optimized graph introduced nonstandard operators')
    onnx.checker.check_model(graph)
    for name in ['face_detection_yunet_2023mar.onnx','face_detection_yunet_2023mar_224.onnx']:
        shutil.copy2(source/name,out/name)
    manifest.update(pre_constant_fold_graph_sha256=manifest['model_sha256'],
                    model_sha256=sha256(out/'model.onnx'),constant_folding='ORT_ENABLE_BASIC; standard ONNX only',
                    boolean_gather_replacements=replacements,
                    constant_fold_max_abs_error=max(r['max_abs_error'] for r in cases),jetson_validation='pending')
    write_json(out/'manifest.json',manifest)
    write_json(out/'parity.json',dict(passed=True,cases=cases,scope='fixed input shapes; includes DINO local validity and global fallback cases'))
    print(json.dumps(dict(out=str(out),nodes=len(graph.graph.node),parity=cases)))


if __name__=='__main__':
    main()
