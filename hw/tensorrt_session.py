"""Static-shape TensorRT 8 session, using CUDA's driver API without PyCUDA."""
import ctypes as ct
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class TensorRTSession:
    def __init__(self, path, workspace=128 << 20, engine_sha256=None):
        import tensorrt as trt
        path = Path(path)
        model = path.read_bytes()
        key = hashlib.sha256(model).hexdigest()[:16]
        engine_path = path.with_name(path.stem+'.'+key+'.trt8-fp16.engine')
        engine_bytes = None
        if engine_sha256 is not None:
            engine_bytes = engine_path.read_bytes()
            if hashlib.sha256(engine_bytes).hexdigest() != engine_sha256:
                raise RuntimeError('TensorRT engine checksum does not match device validation')
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.driver = ct.CDLL('libcuda.so.1')
        self.device_context = ct.c_void_p()
        self._call('cuInit', ct.c_uint(0))
        self._call('cuDevicePrimaryCtxRetain', ct.byref(self.device_context), ct.c_int(0))
        self._call('cuCtxSetCurrent', self.device_context)
        if engine_bytes is None and not engine_path.exists():
            builder = trt.Builder(self.logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, self.logger)
            if not parser.parse(model):
                raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            config.max_workspace_size = workspace
            config.avg_timing_iterations = 1
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError('TensorRT engine build failed')
            engine_path.write_bytes(bytes(serialized))
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(
            engine_bytes if engine_bytes is not None else engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError('TensorRT engine deserialization failed')
        self.context = self.engine.create_execution_context()
        self.arrays, self.pointers, self.input_info, self.output_info = [], [], [], []
        for index in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(index))
            if any(d <= 0 for d in shape):
                raise ValueError('Only static shapes are supported')
            array = np.empty(shape, dtype=trt.nptype(self.engine.get_binding_dtype(index)))
            pointer = ct.c_uint64()
            self._call('cuMemAlloc_v2', ct.byref(pointer), ct.c_size_t(array.nbytes))
            self.arrays.append(array)
            self.pointers.append(pointer)
            info = SimpleNamespace(name=self.engine.get_binding_name(index), shape=list(shape),
                                   type='tensor(float)' if array.dtype == np.float32 else str(array.dtype), index=index)
            (self.input_info if self.engine.binding_is_input(index) else self.output_info).append(info)

    def _call(self, name, *args):
        result = getattr(self.driver, name)(*args)
        if result:
            raise RuntimeError('{} failed: CUDA {}'.format(name, result))

    def get_inputs(self):
        return self.input_info

    def get_outputs(self):
        return self.output_info

    def get_providers(self):
        return ['TensorRT8-direct']

    def run(self, names, feed):
        self._call('cuCtxSetCurrent', self.device_context)
        for item in self.input_info:
            array = np.ascontiguousarray(feed[item.name], dtype=self.arrays[item.index].dtype)
            if array.shape != self.arrays[item.index].shape:
                raise ValueError('TensorRT input shape mismatch')
            self._call('cuMemcpyHtoD_v2', self.pointers[item.index], ct.c_void_p(array.ctypes.data), ct.c_size_t(array.nbytes))
        if not self.context.execute_v2([int(p.value) for p in self.pointers]):
            raise RuntimeError('TensorRT execution failed')
        outputs = {}
        for item in self.output_info:
            array = self.arrays[item.index]
            self._call('cuMemcpyDtoH_v2', ct.c_void_p(array.ctypes.data), self.pointers[item.index], ct.c_size_t(array.nbytes))
            outputs[item.name] = array.copy()
        return [outputs[name] for name in (names if names is not None else [v.name for v in self.output_info])]

    def close(self):
        self._call('cuCtxSetCurrent', self.device_context)
        for pointer in self.pointers:
            self._call('cuMemFree_v2', pointer)
        self.pointers.clear()
        self._call('cuDevicePrimaryCtxRelease', ct.c_int(0))
