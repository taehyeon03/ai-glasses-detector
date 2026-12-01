"""Write simple chime WAV files with the standard library only.

These tones work without any TTS engine and without network access.
They let the speaker be tested on the Nano before the Korean voice files are ready.
"""
import math
import struct
import wave
from pathlib import Path

RATE = 22050


def tone(frequency, seconds, volume=0.5, rate=RATE):
    """Return 16-bit mono samples of a sine tone with a short fade in and out."""
    count = int(seconds * rate)
    fade = max(1, int(0.01 * rate))
    samples = []
    for i in range(count):
        gain = min(1.0, i / fade, (count - 1 - i) / fade)
        value = volume * gain * math.sin(2 * math.pi * frequency * i / rate)
        samples.append(int(value * 32767))
    return samples


def silence(seconds, rate=RATE):
    return [0] * int(seconds * rate)


# Each pattern is a list of (frequency Hz, seconds). Frequency 0 is silence.
PATTERNS = {
    # Two rising notes: the system is ready.
    "startup": [(660, 0.12), (0, 0.05), (880, 0.18)],
    # Three high notes, repeated twice: camera glasses are suspected.
    "camera_suspected": [(988, 0.15), (0, 0.06), (988, 0.15), (0, 0.06), (1319, 0.3),
                         (0, 0.25),
                         (988, 0.15), (0, 0.06), (988, 0.15), (0, 0.06), (1319, 0.3)],
    # One low note: a device failed.
    "error": [(330, 0.4)],
    # Short beep for the speaker check.
    "test": [(1000, 0.5)],
}


def render(pattern, volume=0.5, rate=RATE):
    samples = []
    for frequency, seconds in pattern:
        samples += silence(seconds, rate) if frequency == 0 else tone(frequency, seconds, volume, rate)
    return samples


def write_wav(path, samples, rate=RATE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(struct.pack("<{}h".format(len(samples)), *samples))
    return path


def read_wav(path):
    """Return (samples, rate) of a 16-bit mono WAV."""
    with wave.open(str(path), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
            raise ValueError("{} must be 16-bit mono".format(path))
        rate = stream.getframerate()
        frames = stream.readframes(stream.getnframes())
    return list(struct.unpack("<{}h".format(len(frames) // 2), frames)), rate


def write_pattern(path, name, volume=0.5):
    return write_wav(path, render(PATTERNS[name], volume))
