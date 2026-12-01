"""Non-blocking WAV playback for the alert speaker.

Target: Jetson Nano 4GB, JetPack 4.6 (Python 3.6), USB speaker through ALSA `aplay`.
The original Nano has no 3.5 mm output, so a USB speaker or USB sound card is assumed.

Rules from docs/requirements.md (FR-05, section 5):
- Playback must never block capture or inference.
- If the speaker is busy or broken, the request is dropped and logged. Requests are never queued.
- The same sound is not repeated within `cooldown_s` seconds.

Backends:
- `aplay`    : Linux / Jetson. Runs `aplay -q -D <device> file.wav` as a child process.
- `winsound` : Windows PC, for testing the same code on the laptop.
- `null`     : no sound. Only logs. Use it for CI and headless tests.
- `auto`     : aplay on Linux, winsound on Windows, null when neither is available.
"""
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

LOG = logging.getLogger("hw.speaker")

DEFAULT_SOUNDS = Path(__file__).resolve().parent / "sounds"


def wav_duration(path):
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes() / float(stream.getframerate())


def list_alsa_cards(aplay="aplay"):
    """Parse `aplay -l`. Return a list of dicts with index, id, name and device."""
    try:
        text = subprocess.check_output([aplay, "-l"], stderr=subprocess.STDOUT,
                                       universal_newlines=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    pattern = re.compile(r"^card (\d+): (\S+) \[(.*?)\], device (\d+): (.*)$")
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            index, card_id, name, device, description = match.groups()
            cards.append(dict(index=int(index), id=card_id, name=name,
                              device=int(device), description=description))
    return cards


def find_usb_device(aplay="aplay"):
    """Return an ALSA name such as `plughw:CARD=Device,DEV=0` for the first USB card.

    `plughw` converts the sample rate and channel count, so one WAV works on any USB speaker.
    Return None when no USB card is listed.
    """
    for card in list_alsa_cards(aplay):
        text = (card["id"] + " " + card["name"] + " " + card["description"]).lower()
        if "usb" in text:
            return "plughw:CARD={},DEV={}".format(card["id"], card["device"])
    return None


class Speaker:
    def __init__(self, sounds_dir=DEFAULT_SOUNDS, device="auto", backend="auto",
                 cooldown_s=5.0, muted=False, clock=time.monotonic):
        self.sounds_dir = Path(sounds_dir)
        self.cooldown_s = cooldown_s
        self.muted = muted
        self.clock = clock
        self.backend = self._pick_backend(backend)
        self.device = device
        if self.backend == "aplay" and device == "auto":
            self.device = find_usb_device() or "default"
            if self.device == "default":
                LOG.warning("No USB sound card in `aplay -l`; using the ALSA default device")
        self._process = None
        self._busy_until = 0.0
        self._last_played = {}
        self.last_error = None
        LOG.info("speaker backend=%s device=%s sounds=%s", self.backend, self.device, self.sounds_dir)

    @classmethod
    def from_config(cls, config, **overrides):
        keys = ("sounds_dir", "device", "backend", "cooldown_s", "muted")
        values = {key: config[key] for key in keys if key in config}
        values.update(overrides)
        return cls(**values)

    @staticmethod
    def _pick_backend(backend):
        if backend != "auto":
            return backend
        if sys.platform.startswith("win"):
            return "winsound"
        if shutil.which("aplay"):
            return "aplay"
        LOG.warning("aplay was not found; install alsa-utils. Falling back to the null backend")
        return "null"

    def path_for(self, name):
        return self.sounds_dir / (name + ".wav")

    def is_busy(self):
        if self._process is not None:
            code = self._process.poll()
            if code is None:
                return True
            if code != 0:
                message = self._process.stderr.read().strip() if self._process.stderr else ""
                self.last_error = "aplay exited with {}: {}".format(code, message)
                LOG.error("speaker_error %s", self.last_error)
            if self._process.stderr:
                self._process.stderr.close()
            self._process = None
            self._busy_until = 0.0
        return self.clock() < self._busy_until

    def play(self, name, force=False):
        """Start playing `<sounds_dir>/<name>.wav` and return at once.

        Return one of: started, muted, busy, cooldown, missing, error.
        Nothing is queued: a request that cannot start now is dropped.
        """
        if self.muted:
            return "muted"
        if self.is_busy():
            LOG.info("speaker_drop name=%s reason=busy", name)
            return "busy"
        now = self.clock()
        last = self._last_played.get(name)
        if not force and last is not None and now - last < self.cooldown_s:
            return "cooldown"
        path = self.path_for(name)
        if not path.is_file():
            self.last_error = "missing sound file {}".format(path)
            LOG.error("speaker_error %s", self.last_error)
            return "missing"
        try:
            duration = wav_duration(path)
            self._start(path)
        except (OSError, wave.Error, RuntimeError) as error:
            self.last_error = "{}: {}".format(type(error).__name__, error)
            LOG.error("speaker_error name=%s %s", name, self.last_error)
            return "error"
        self._last_played[name] = now
        self._busy_until = now + duration
        LOG.info("speaker_play name=%s duration=%.2fs", name, duration)
        return "started"

    def _start(self, path):
        if self.backend == "aplay":
            command = ["aplay", "-q"]
            if self.device and self.device != "default":
                command += ["-D", self.device]
            self._process = subprocess.Popen(command + [str(path)], stdout=subprocess.DEVNULL,
                                             stderr=subprocess.PIPE, universal_newlines=True)
        elif self.backend == "winsound":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        elif self.backend == "null":
            pass
        else:
            raise RuntimeError("unknown speaker backend {}".format(self.backend))

    def wait(self, timeout=10.0):
        """Block until the current sound ends. Only for tests and the check tool."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._process is not None:
                try:
                    self._process.wait(timeout=max(0.0, end - time.monotonic()))
                except subprocess.TimeoutExpired:
                    return False
            if not self.is_busy():
                return True
            time.sleep(0.02)
        return False

    def stop(self):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._process.kill()
        if self.backend == "winsound":
            import winsound
            winsound.PlaySound(None, 0)
        self._process = None
        self._busy_until = 0.0

    def set_volume(self, percent, control="PCM"):
        """Set the ALSA mixer volume of the selected card. Return True on success.

        USB speakers name their mixer differently (PCM, Speaker, Headphone).
        Check the name with `amixer -c <card> scontrols` on the Nano.
        """
        if self.backend != "aplay":
            return False
        match = re.search(r"CARD=([^,]+)", self.device or "")
        command = ["amixer", "-q"]
        if match:
            command += ["-c", match.group(1)]
        command += ["sset", control, "{}%".format(int(percent))]
        try:
            subprocess.check_call(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=5)
            return True
        except (OSError, subprocess.SubprocessError) as error:
            LOG.warning("volume change failed: %s", error)
            return False


def environment_summary():
    """Facts about the audio stack that are worth saving with a board test."""
    return dict(platform=sys.platform, python=sys.version.split()[0],
                aplay=shutil.which("aplay"), amixer=shutil.which("amixer"),
                cards=list_alsa_cards(), usb_device=find_usb_device(),
                user_in_audio_group=_in_audio_group())


def _in_audio_group():
    if not hasattr(os, "getgroups"):
        return None
    try:
        import grp
        return grp.getgrnam("audio").gr_gid in os.getgroups()
    except (ImportError, KeyError):
        return None
