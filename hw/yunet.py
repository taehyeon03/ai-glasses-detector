"""YuNet 2023mar face detection with onnxruntime, for boards whose OpenCV is too old.

JetPack 4.6 ships OpenCV 4.1.1.
`cv2.FaceDetectorYN` needs 4.5.4, and the 2023mar model needs OpenCV 4.8 or newer.
This module runs the same ONNX file with onnxruntime and decodes it like OpenCV does
(opencv/modules/objdetect/src/face_detect.cpp, 2023mar output format).

The released ONNX has a fixed 640x640 input.
`scripts/make_yunet_224.py` writes a copy whose input is 1x3x224x224, which matches
`cv2.FaceDetectorYN.create(..., (224, 224), ...)` used in training and evaluation.

Rows returned by `detect` have OpenCV's layout:
x, y, w, h, 5 landmark pairs (right eye, left eye, nose, mouth right, mouth left), score.
"""
import numpy as np

STRIDES = (8, 16, 32)


def nms(boxes, scores, threshold, top_k):
    """Greedy NMS on [x, y, w, h] boxes. Return kept indices, highest score first."""
    order = np.argsort(-scores, kind="stable")[:top_k]
    keep = []
    x0, y0 = boxes[:, 0], boxes[:, 1]
    x1, y1 = x0 + boxes[:, 2], y0 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        w = np.maximum(0.0, np.minimum(x1[i], x1[rest]) - np.maximum(x0[i], x0[rest]))
        h = np.maximum(0.0, np.minimum(y1[i], y1[rest]) - np.maximum(y0[i], y0[rest]))
        inter = w * h
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[iou <= threshold]
    return keep


def decode(outputs, width, height, score_threshold, nms_threshold=0.3, top_k=5000):
    """Turn the 12 YuNet outputs (cls, obj, bbox, kps for 3 strides) into face rows."""
    rows = []
    for index, stride in enumerate(STRIDES):
        cols, lines = width // stride, height // stride
        cls = np.clip(outputs["cls_%d" % stride].reshape(-1), 0, 1)
        obj = np.clip(outputs["obj_%d" % stride].reshape(-1), 0, 1)
        bbox = outputs["bbox_%d" % stride].reshape(-1, 4)
        kps = outputs["kps_%d" % stride].reshape(-1, 10)
        score = np.sqrt(cls * obj)
        if score.size != cols * lines:
            raise ValueError("YuNet output size does not match the input size")
        selected = np.nonzero(score >= score_threshold)[0]
        if not selected.size:
            continue
        r, c = np.divmod(selected, cols)
        b = bbox[selected]
        cx = (c + b[:, 0]) * stride
        cy = (r + b[:, 1]) * stride
        w = np.exp(b[:, 2]) * stride
        h = np.exp(b[:, 3]) * stride
        k = kps[selected].copy()
        k[:, 0::2] = (k[:, 0::2] + c[:, None]) * stride
        k[:, 1::2] = (k[:, 1::2] + r[:, None]) * stride
        rows.append(np.column_stack([cx - w / 2, cy - h / 2, w, h, k, score[selected]]))
    if not rows:
        return None
    faces = np.concatenate(rows).astype(np.float32)
    keep = nms(faces[:, :4], faces[:, -1], nms_threshold, top_k)
    return faces[keep]


class OrtYuNet:
    """Drop-in replacement for the parts of cv2.FaceDetectorYN that the runtime uses."""

    def __init__(self, path, input_size=(224, 224), score_threshold=0.6, nms_threshold=0.3,
                 top_k=5000, providers=None, threads=1, session=None):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = session if session is not None else ort.InferenceSession(str(path), sess_options=options,
                                            providers=providers or ["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        shape = self.input.shape
        fixed = [v for v in shape[2:] if isinstance(v, int)]
        if len(fixed) == 2 and tuple(fixed) != (input_size[1], input_size[0]):
            raise ValueError("YuNet ONNX input is {}; run scripts/make_yunet_224.py".format(shape))
        self.names = [item.name for item in self.session.get_outputs()]
        self.width, self.height = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k

    def setScoreThreshold(self, value):  # noqa: N802 - mirror OpenCV
        self.score_threshold = value

    def detect(self, bgr):
        """Return (1, faces) like OpenCV. faces is None when nothing is found."""
        if bgr.shape[:2] != (self.height, self.width):
            raise ValueError("expected a {}x{} BGR image".format(self.width, self.height))
        # OpenCV feeds raw BGR values 0..255 without mean or scale.
        blob = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None], dtype=np.float32)
        values = self.session.run(self.names, {self.input.name: blob})
        faces = decode(dict(zip(self.names, values)), self.width, self.height,
                       self.score_threshold, self.nms_threshold, self.top_k)
        return 1, faces


def create_detector(path, input_size=(224, 224), score_threshold=0.6, nms_threshold=0.3, top_k=5000):
    """Use OpenCV when it can run the 2023mar model; otherwise use onnxruntime."""
    import cv2
    version = tuple(int(v) for v in cv2.__version__.split(".")[:2])
    if hasattr(cv2, "FaceDetectorYN") and version >= (4, 8):
        return cv2.FaceDetectorYN.create(str(path), "", input_size, score_threshold, nms_threshold, top_k)
    return OrtYuNet(path, input_size, score_threshold, nms_threshold, top_k)
