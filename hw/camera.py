"""Camera input that always hands out the newest frame (FR-01).

Sources:
- `csi`          Jetson CSI camera (IMX219) through GStreamer `nvarguscamerasrc`.
- `usb:0`        a V4L2 / USB webcam by index.
- `file:PATH`    a video file or a single image, looped. Used for tests on the PC.

On the Nano use the OpenCV that comes with JetPack (`python3-opencv`, built with GStreamer).
A pip-installed opencv-python has no GStreamer and cannot open the CSI camera.

Old frames are dropped: the reader thread keeps only the latest frame, so inference never
works on a queue of stale images. No frame is ever written to disk.
"""
import threading
import time

import cv2
import numpy as np


def csi_pipeline(width=1280, height=720, fps=30, flip=0, sensor_id=0, wbmode=None, saturation=None):
    """`wbmode` and `saturation` are nvarguscamerasrc ISP settings (None keeps the Argus default).
    wbmode: 0 off, 1 auto, 2 incandescent, 3 fluorescent, 4 warm-fluorescent, 5 daylight,
    6 cloudy-daylight, 7 twilight, 8 shade, 9 manual. saturation: 0.0 - 2.0 (1.0 = default)."""
    isp = ""
    if wbmode is not None:
        isp += " wbmode={}".format(int(wbmode))
    if saturation is not None:
        isp += " saturation={}".format(float(saturation))
    return ("nvarguscamerasrc sensor-id={}{} ! video/x-raw(memory:NVMM), width={}, height={}, "
            "format=NV12, framerate={}/1 ! nvvidconv flip-method={} ! video/x-raw, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1 sync=false"
            ).format(sensor_id, isp, width, height, fps, flip)


def grayworld(image):
    """Grey-world white balance: scale channels so their means are equal. Works on BGR or RGB uint8."""
    x = image.astype(np.float32)
    means = x.reshape(-1, 3).mean(0)
    return np.clip(x * (means.mean() / np.maximum(means, 1.0)), 0, 255).astype(np.uint8)


def gstreamer_available():
    info = cv2.getBuildInformation()
    for line in info.splitlines():
        if "GStreamer" in line:
            return "YES" in line
    return False


class Camera:
    def __init__(self, source="csi", width=1280, height=720, fps=30, flip=0, wbmode=None, saturation=None):
        self.source = source
        self.width, self.height, self.fps = width, height, fps
        self._image = None
        if source == "csi":
            if not gstreamer_available():
                raise RuntimeError("This OpenCV has no GStreamer. Use the JetPack python3-opencv, "
                                   "not pip opencv-python.")
            self.capture = cv2.VideoCapture(csi_pipeline(width, height, fps, flip, wbmode=wbmode, saturation=saturation), cv2.CAP_GSTREAMER)
        elif source.startswith("usb:"):
            self.capture = cv2.VideoCapture(int(source.split(":", 1)[1]))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif source.startswith("file:"):
            path = source.split(":", 1)[1]
            self._image = cv2.imread(path)
            self.capture = None if self._image is not None else cv2.VideoCapture(path)
        else:
            raise ValueError("unknown camera source {}".format(source))
        if self.capture is not None and not self.capture.isOpened():
            raise RuntimeError("camera {} could not be opened".format(source))
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = None
        self._count = 0
        self._error = None
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    def start(self):
        self._thread.start()
        deadline = time.monotonic() + 10
        while self._frame is None and self._error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if self._error:
            raise RuntimeError(self._error)
        if self._frame is None:
            raise RuntimeError("no frame from camera {} within 10 s".format(self.source))
        return self

    def _run(self):
        failures = 0
        while not self._stopped.is_set():
            if self._image is not None:
                time.sleep(1.0 / self.fps)
                bgr, ok = self._image.copy(), True
            else:
                ok, bgr = self.capture.read()
                if not ok and self.source.startswith("file:"):
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
            stamp = time.monotonic()
            if not ok:
                failures += 1
                if failures >= 30:
                    self._error = "camera {} stopped delivering frames".format(self.source)
                    return
                time.sleep(0.01)
                continue
            failures = 0
            with self._lock:
                self._frame, self._stamp = bgr, stamp
                self._count += 1

    def latest(self, newer_than=None, timeout=1.0):
        """Return (bgr, capture_time, frame_count). Wait for a frame newer than `newer_than`."""
        deadline = time.monotonic() + timeout
        while True:
            if self._error:
                raise RuntimeError(self._error)
            with self._lock:
                if self._frame is not None and (newer_than is None or self._count > newer_than):
                    return self._frame, self._stamp, self._count
            if time.monotonic() > deadline:
                raise RuntimeError("camera {} timed out".format(self.source))
            time.sleep(0.002)

    def close(self):
        self._stopped.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        if self.capture is not None:
            self.capture.release()
