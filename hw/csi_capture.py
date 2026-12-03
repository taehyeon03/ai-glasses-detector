"""CSI capture through GI when the installed OpenCV has no GStreamer."""
import threading
import time

import numpy as np


class CsiCapture:
    def __init__(self, width=640, height=480, fps=15):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.gst = Gst
        self.pipeline = Gst.parse_launch(
            "nvarguscamerasrc name=sensor sensor-id=0 sensor-mode=4 wbmode=1 ! "
            "video/x-raw(memory:NVMM),width={},height={},framerate={}/1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink name=sink max-buffers=1 drop=true sync=false".format(width, height, fps))
        self.sink = self.pipeline.get_by_name("sink")
        self.sensor = self.pipeline.get_by_name("sensor")
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = None
        self.count = 0
        self.stopped = threading.Event()
        self.error = None

    def start(self):
        self.pipeline.set_state(self.gst.State.PLAYING)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.latest(timeout=15)
        return self

    def _run(self):
        try:
            while not self.stopped.is_set():
                # A blocking GI signal can hold Python's GIL while waiting for
                # the next camera frame. Poll without blocking so inference
                # and HTTP threads can make progress between camera frames.
                sample = self.sink.emit("try-pull-sample", 0)
                if sample is None:
                    self.stopped.wait(.002)
                    continue
                caps = sample.get_caps().get_structure(0)
                width, height = caps.get_value("width"), caps.get_value("height")
                buf = sample.get_buffer()
                ok, mapped = buf.map(self.gst.MapFlags.READ)
                if not ok:
                    continue
                try:
                    # BGR rows may have padding, especially for nonstandard widths.
                    stride = len(mapped.data) // height
                    frame = np.frombuffer(mapped.data, np.uint8).reshape(height, stride)[:, :width*3].reshape(height, width, 3).copy()
                finally:
                    buf.unmap(mapped)
                with self.lock:
                    self.frame, self.stamp = frame, time.monotonic()
                    self.count += 1
        except Exception as exc:
            self.error = str(exc)

    def latest(self, newer_than=None, timeout=1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.error:
                raise RuntimeError(self.error)
            with self.lock:
                if self.frame is not None and (newer_than is None or self.count > newer_than):
                    return self.frame, self.stamp, self.count
            time.sleep(.005)
        raise RuntimeError("CSI camera delivered no fresh frame")

    def close(self):
        self.stopped.set()
        self.pipeline.set_state(self.gst.State.NULL)
        if hasattr(self, "thread"):
            self.thread.join(timeout=2)

    def set_white_balance(self, mode):
        if type(mode) is not int or mode not in (1, 2, 3, 5):
            raise ValueError('Unsupported white balance mode')
        self.sensor.set_property('wbmode', mode)
