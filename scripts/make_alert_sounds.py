"""Build the alert WAV files on the PC, then copy hw/sounds to the Nano.

The Nano does not synthesize speech (docs/requirements.md, section 3).

    # chimes only: standard library, no network
    python scripts/make_alert_sounds.py --engine tone

    # Korean voice after a chime: needs `pip install edge-tts`, ffmpeg and network
    python scripts/make_alert_sounds.py --engine edge --voice ko-KR-SunHiNeural

    # alternative voice engine: `pip install gTTS`
    python scripts/make_alert_sounds.py --engine gtts

Output: 22050 Hz, 16-bit, mono WAV in hw/sounds, and hw/sounds/manifest.json.
The wording follows AGENTS.md: it says "suspected" and never claims that filming happens.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hw import tones  # noqa: E402

MESSAGES = {
    "startup": "안경 검사 장치가 준비되었습니다.",
    "camera_suspected": "카메라 안경이 의심됩니다. 잠시 멈추고 감독관의 확인을 받아 주세요.",
    "error": "장치 오류가 발생했습니다. 감독관에게 알려 주세요.",
    "test": None,
}


def synthesize(engine, text, voice, target):
    """Write speech for `text` to `target` as an mp3 file."""
    if engine == "edge":
        command = [sys.executable, "-m", "edge_tts", "--voice", voice, "--text", text,
                   "--write-media", str(target)]
        subprocess.check_call(command)
    elif engine == "gtts":
        from gtts import gTTS
        gTTS(text=text, lang="ko").save(str(target))
    else:
        raise ValueError(engine)


def to_wav(source, target):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is required to convert the voice to WAV")
    subprocess.check_call([ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
                           "-ac", "1", "-ar", str(tones.RATE), "-sample_fmt", "s16", str(target)])


def build(name, engine, voice, volume, work):
    chime = tones.render(tones.PATTERNS[name], volume)
    text = MESSAGES.get(name)
    if engine == "tone" or not text:
        return chime, None
    mp3 = work / (name + ".mp3")
    wav = work / (name + ".wav")
    synthesize(engine, text, voice, mp3)
    to_wav(mp3, wav)
    speech, _ = tones.read_wav(wav)
    # Only the short attention chime goes before the voice; the full pattern would be too long.
    lead = tones.render(tones.PATTERNS["startup"] if name == "startup" else [(988, 0.12), (0, 0.05), (1319, 0.2)], volume)
    return lead + tones.silence(0.15) + speech, text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=["tone", "edge", "gtts"], default="tone")
    parser.add_argument("--voice", default="ko-KR-SunHiNeural", help="edge-tts voice name")
    parser.add_argument("--volume", type=float, default=0.5, help="chime amplitude from 0 to 1")
    parser.add_argument("--out", default=str(ROOT / "hw" / "sounds"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(created=datetime.now(timezone.utc).isoformat(), engine=args.engine,
                    voice=args.voice if args.engine == "edge" else None, sample_rate=tones.RATE, files={})
    with tempfile.TemporaryDirectory() as work:
        for name in tones.PATTERNS:
            samples, text = build(name, args.engine, args.voice, args.volume, Path(work))
            path = tones.write_wav(out / (name + ".wav"), samples)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest["files"][name] = dict(text=text, seconds=round(len(samples) / tones.RATE, 2), sha256=digest)
            print("{:18s} {:5.2f}s {}".format(name, len(samples) / tones.RATE, text or "(chime)"))
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
