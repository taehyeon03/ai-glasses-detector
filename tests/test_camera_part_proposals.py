import json
import sys

from PIL import Image

from tools.annotation import propose_camera_parts


def test_both_detectors_receive_clean_pixels_before_the_overlay(tmp_path, monkeypatch):
    path = tmp_path / "original.png"
    Image.new("RGB", (64, 64), "white").save(path)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({
        "size": 1024,
        "rows": [{
            "sample_id": "synthetic", "product_id": "test", "split": "train",
            "label": 1, "path": str(path), "geometry": {"roi": [16, 16, 48, 48]},
        }],
    }))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "metadata_path": str(metadata), "split": "train", "seed": 42,
        "device": "cpu", "owlv2": "unused", "owlv2_queries": ["test"],
        "grounding_dino": "unused", "grounding_dino_prompt": "test",
        "crop_long_side": 64, "max_box_fraction": 0.5, "top_k": 1,
        "draw_k": 1, "overlay_limit": 1,
    }))

    detector_inputs = []

    class FakeDetector:
        def __init__(self, *args):
            pass

        def __call__(self, crop):
            detector_inputs.append(crop.tobytes())
            offset = 10 * len(detector_inputs)
            return [{"box": [offset, 20, offset + 10, 30], "score": .8, "query": "test"}]

    output = tmp_path / "out"
    monkeypatch.setattr(propose_camera_parts, "Owl", FakeDetector)
    monkeypatch.setattr(propose_camera_parts, "GroundingDino", FakeDetector)
    monkeypatch.setattr(sys, "argv", ["propose_camera_parts", "--config", str(config), "--out", str(output)])

    propose_camera_parts.main()

    assert len(detector_inputs) == 2
    assert detector_inputs[0] == detector_inputs[1]
    assert set(detector_inputs[0]) == {255}
    with Image.open(next((output / "overlays").glob("*.jpg"))) as overlay:
        assert overlay.tobytes() != detector_inputs[0]
    rows = [json.loads(line) for line in (output / "proposals.jsonl").read_text().splitlines()]
    assert [row["detector"] for row in rows] == ["owlv2", "grounding_dino"]
