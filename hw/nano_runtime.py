"""Model bundle runtime for the Jetson Nano (JetPack 4.6, Python 3.6).

It reproduces `camera_glasses.inference.onnx.Runtime` from the experiments/* branches:
YuNet face landmarks -> glasses crop (+ three parts) -> bundle model.onnx -> softmax.
Differences that only exist to run on the old board:
- YuNet runs through onnxruntime when OpenCV is older than 4.8 (see hw/yunet.py).
- Pillow 8 is supported (no Image.Resampling).
- The model can use the TensorRT or CUDA execution provider of onnxruntime-gpu.

Bundle folder (copied from the PC):
    manifest.json                          image_size, local_size, model_sha256
    model.onnx
    face_detection_yunet_2023mar.onnx      OpenCV >= 4.8 path
    face_detection_yunet_2023mar_224.onnx  onnxruntime path (scripts/make_yunet_224.py)
"""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from hw.yunet import OrtYuNet
from pipeline.aspect_ratio import letterbox, original_box, views as aspect_views
from pipeline.image_views import BILINEAR, geometry, local_views, matched_views

YUNET = "face_detection_yunet_2023mar.onnx"
YUNET_224 = "face_detection_yunet_2023mar_224.onnx"
PROVIDER_ALIASES = {"trt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider",
                    "cpu": "CPUExecutionProvider"}


def sha256(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_providers(names, cache_dir=None):
    """Map short names to onnxruntime providers that this build actually has."""
    import onnxruntime as ort
    available = ort.get_available_providers()
    chosen = []
    for name in names:
        provider = PROVIDER_ALIASES.get(name, name)
        if provider not in available:
            continue
        if provider == "TensorrtExecutionProvider":
            options = {"trt_fp16_enable": True, "trt_max_workspace_size": 1 << 28}
            if cache_dir:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                options.update(trt_engine_cache_enable=True, trt_engine_cache_path=str(cache_dir))
            chosen.append((provider, options))
        else:
            chosen.append(provider)
    if not chosen:
        chosen = ["CPUExecutionProvider"]
    return chosen, available


def make_detector(bundle, size, backend="auto"):
    root = Path(bundle)
    version = tuple(int(v) for v in cv2.__version__.split(".")[:2])
    use_opencv = backend == "opencv" or (backend == "auto" and hasattr(cv2, "FaceDetectorYN") and version >= (4, 8))
    if use_opencv:
        return cv2.FaceDetectorYN.create(str(root / YUNET), "", (size, size), .6, .3, 5000), "opencv"
    path = root / YUNET_224
    if not path.is_file():
        raise FileNotFoundError("{} is missing. On the PC run: python scripts/make_yunet_224.py {}".format(
            path, root / YUNET))
    return OrtYuNet(path, (size, size), .6, .3, 5000), "onnxruntime"


class NanoRuntime:
    def __init__(self, bundle, geometry_policy="letterbox", providers=("trt", "cuda", "cpu"),
                 ort_threads=4, detector="auto", engine_cache=None, verify=True, direct_trt=False,
                 target_policy="single", detector_trt=False):
        import onnxruntime as ort
        self.root = Path(bundle)
        self.metadata = json.loads((self.root / "manifest.json").read_text())
        if geometry_policy not in ("stretch", "letterbox"):
            raise ValueError("Unknown geometry policy")
        if verify and sha256(self.root / "model.onnx") != self.metadata["model_sha256"]:
            raise ValueError("Model checksum does not match the bundle manifest")
        self.geometry_policy = geometry_policy
        if target_policy not in ("single", "largest_face"):
            raise ValueError("Unknown target policy")
        self.target_policy = target_policy
        options = ort.SessionOptions()
        options.intra_op_num_threads = ort_threads
        chosen, available = resolve_providers(providers, engine_cache or (self.root / "trt-cache"))
        started = perf_counter()
        if direct_trt:
            from hw.tensorrt_session import TensorRTSession
            self.session = TensorRTSession(self.root / "model.onnx")
        else:
            self.session = ort.InferenceSession(str(self.root / "model.onnx"), sess_options=options, providers=chosen)
        self.load_seconds = perf_counter() - started
        self.inputs = self.session.get_inputs()
        size = self.metadata["image_size"]
        self.detector_size = self.metadata.get('detector_size', size)
        if direct_trt or detector_trt:
            from hw.tensorrt_session import TensorRTSession
            self.detector = OrtYuNet(self.root / YUNET_224, (self.detector_size, self.detector_size),
                                     session=TensorRTSession(self.root / YUNET_224))
            self.detector_backend = "TensorRT8-direct"
        else:
            self.detector, self.detector_backend = make_detector(self.root, self.detector_size, detector)
        self.info = dict(bundle=str(self.root), model_sha256=self.metadata.get("model_sha256"),
                         geometry_policy=geometry_policy, providers_requested=list(providers),
                         providers_available=available, providers_used=self.session.get_providers(),
                         detector=self.detector_backend, target_policy=target_policy,
                         onnxruntime=ort.__version__, opencv=cv2.__version__,
                         session_load_seconds=round(self.load_seconds, 2),
                         inputs={item.name: [item.type, item.shape] for item in self.inputs})

    def _feed(self, values):
        feed = {}
        for item in self.inputs:
            value = values[item.name]
            if item.type == "tensor(float)" and value.dtype != np.float32:
                value = value.astype(np.float32)
            feed[item.name] = value
        return feed

    def predict(self, rgb):
        start = perf_counter()
        original = Image.fromarray(rgb)
        size = self.metadata["image_size"]
        detector_size = self.detector_size
        if self.geometry_policy == "letterbox":
            small, transform = letterbox(original, detector_size)
        else:
            small = np.asarray(original.resize((detector_size, detector_size), BILINEAR))
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        self.detector.setScoreThreshold(.6)
        _, faces = self.detector.detect(bgr)
        if faces is None:
            self.detector.setScoreThreshold(.3)
            _, faces = self.detector.detect(bgr)
        detected = perf_counter()
        timing = dict(detector_ms=(detected - start) * 1000)
        if faces is not None and len(faces) > 1 and self.target_policy == "single":
            return dict(camera_probability=None, reason="multiple_faces", pipeline_ms=(perf_counter() - start) * 1000, **timing)
        selected = select_face(faces)
        info = geometry(selected, detector_size) if selected is not None else None
        if selected is not None:
            x,y,w,h = [float(v) for v in selected[:4]]
            face_box = original_box([x,y,x+w,y+h], transform) if self.geometry_policy == "letterbox" else [x*rgb.shape[1]/size,y*rgb.shape[0]/size,(x+w)*rgb.shape[1]/size,(y+h)*rgb.shape[0]/size]
            timing.update(selected_face_box=face_box, detected_faces=len(faces))
        if info is None:
            return dict(camera_probability=None, reason="geometry_missing", pipeline_ms=(perf_counter() - start) * 1000, **timing)
        need_parts = any(item.name == "parts" for item in self.inputs)
        if self.metadata.get('mode') == 'detr-wide-roi':
            roi = original_box(info['roi'], transform)
            if roi is None:
                return dict(camera_probability=None, reason='geometry_missing', pipeline_ms=(perf_counter()-start)*1000, **timing)
            cx,cy = (roi[0]+roi[2])/2, (roi[1]+roi[3])/2
            factor = self.metadata['roi_expansion']
            halfw,halfh = (roi[2]-roi[0])*factor/2, (roi[3]-roi[1])*factor/2
            box = [max(0,cx-halfw),max(0,cy-halfh),min(original.width,cx+halfw),min(original.height,cy+halfh)]
            crop = original.crop(tuple(box))
            pixels, placement = letterbox(crop, size)
            mask = np.zeros((size,size), dtype=np.int64)
            width,height = round(crop.width*placement['scale_x']), round(crop.height*placement['scale_y'])
            mask[placement['top']:placement['top']+height,placement['left']:placement['left']+width] = 1
            values = dict(global_image=pixels.transpose(2,0,1)[None].copy(), pixel_mask=mask[None])
        elif self.geometry_policy == "letterbox":
            values, box = aspect_views(original, info, transform, size, self.metadata["local_size"], need_parts)
            if values is None:
                return dict(camera_probability=None, reason="geometry_missing", pipeline_ms=(perf_counter() - start) * 1000, **timing)
        else:
            view = matched_views(original, info, size)["roi_crop"]
            values = dict(global_image=view.transpose(2, 0, 1)[None].copy())
            if need_parts:
                parts, quality, valid, _ = local_views(original, info, size, self.metadata["local_size"])
                values.update(parts=parts[None], quality=quality[None], valid=valid[None])
            box = [int(v * (rgb.shape[1] if i % 2 == 0 else rgb.shape[0]) / size) for i, v in enumerate(info["roi"])]
        feed = self._feed(values)
        ready = perf_counter()
        output = self.session.run(None, feed)
        logits = output[0][0].astype(np.float64)
        if self.metadata.get('mode') == 'detr-wide-roi':
            probabilities = np.exp(logits-logits.max(axis=-1,keepdims=True))
            probabilities /= probabilities.sum(axis=-1,keepdims=True)
            query = probabilities[:,:2].max(axis=-1).argmax()
            logits = logits[query,:2]
        done = perf_counter()
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        return dict(camera_probability=float(scores[1]), reason="scored",
                    preprocessing_ms=(ready - start) * 1000, inference_ms=(done - ready) * 1000,
                    pipeline_ms=(done - start) * 1000, geometry_confidence=info["confidence"],
                    estimated_glasses_box=box, **timing)

    def benchmark_model(self, runs=50, warmup=10):
        """Time model.onnx alone on random inputs of the right shape and type."""
        values = {}
        for item in self.inputs:
            shape = [d if isinstance(d, int) else 1 for d in item.shape]
            if item.type == "tensor(uint8)":
                values[item.name] = np.random.randint(0, 255, shape, dtype=np.uint8)
            elif item.type == 'tensor(int64)':
                values[item.name] = np.ones(shape, dtype=np.int64)
            else:
                values[item.name] = np.random.rand(*shape).astype(np.float32)
        for _ in range(warmup):
            self.session.run(None, values)
        times = []
        for _ in range(runs):
            start = perf_counter()
            self.session.run(None, values)
            times.append((perf_counter() - start) * 1000)
        return summarize(times)

    def close(self):
        for session in (self.session, getattr(self.detector, 'session', None)):
            if hasattr(session, 'close'):
                session.close()


def summarize(values):
    if not values:
        return dict(n=0)
    array = np.asarray(values, dtype=np.float64)
    return dict(n=int(array.size), mean=round(float(array.mean()), 2), p50=round(float(np.percentile(array, 50)), 2),
                p95=round(float(np.percentile(array, 95)), 2), max=round(float(array.max()), 2))


def select_face(faces):
    """Largest image area approximates the nearest person; it is not depth."""
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda face: max(0, float(face[2]))*max(0, float(face[3])))
