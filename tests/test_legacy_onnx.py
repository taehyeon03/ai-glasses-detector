import itertools
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

from tools.export.fold_static_onnx import cast_boolean_gathers


class BooleanGatherTests(unittest.TestCase):
    def test_integer_bridge_keeps_boolean_gather_values_and_type(self):
        graph = helper.make_graph([helper.make_node('Gather',['mask','index'],['result'],axis=0)],
            'boolean_mask',[
                helper.make_tensor_value_info('mask',TensorProto.BOOL,[3]),
                helper.make_tensor_value_info('index',TensorProto.INT64,[2])],
            [helper.make_tensor_value_info('result',TensorProto.BOOL,[2])])
        original = helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)])
        original.ir_version = 8
        converted, replacements = cast_boolean_gathers(original)
        self.assertEqual(len(replacements),1)
        onnx.checker.check_model(converted)
        before = ort.InferenceSession(helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)],ir_version=8).SerializeToString(),providers=['CPUExecutionProvider'])
        after = ort.InferenceSession(converted.SerializeToString(),providers=['CPUExecutionProvider'])
        for values in itertools.product([False,True],repeat=3):
            feed = dict(mask=np.asarray(values,np.bool_),index=np.asarray([-1,0],np.int64))
            a,b = before.run(None,feed)[0],after.run(None,feed)[0]
            np.testing.assert_array_equal(a,b)
            self.assertEqual(b.dtype,np.bool_)


if __name__=='__main__':
    unittest.main()
