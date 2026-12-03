import tempfile
from pathlib import Path
import unittest

import onnx
from onnx import TensorProto, helper

from scripts.make_nano_bundle import float_inputs, parity


class NanoBundleTests(unittest.TestCase):
    def test_uint8_conversion_preserves_int64_mask_and_matches_original(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder)/'source.onnx', Path(folder)/'converted.onnx'
            shape = [1,1,2,2]
            graph = helper.make_graph([
                helper.make_node('Cast',['pixels'],['float_pixels'],to=TensorProto.FLOAT),
                helper.make_node('Cast',['pixel_mask'],['float_mask'],to=TensorProto.FLOAT),
                helper.make_node('Add',['float_pixels','float_mask'],['output'])],
                'typed_pixel_mask',[
                    helper.make_tensor_value_info('pixels',TensorProto.UINT8,shape),
                    helper.make_tensor_value_info('pixel_mask',TensorProto.INT64,shape)],
                [helper.make_tensor_value_info('output',TensorProto.FLOAT,shape)])
            model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)])
            model.ir_version = 8
            onnx.save(model,str(source))
            changed,_ = float_inputs(source,target)
            self.assertEqual(changed,['pixels'])
            self.assertEqual(onnx.load(str(target)).graph.input[1].type.tensor_type.elem_type,TensorProto.INT64)
            self.assertEqual(parity(source,target),0)


if __name__=='__main__':
    unittest.main()
