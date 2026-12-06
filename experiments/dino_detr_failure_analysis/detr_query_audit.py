"""Check DETR query confidence and ROI dependence on the same native frames."""
import json
from pathlib import Path

import cv2
import numpy as np

from failure_audit import BUNDLES, MODELS, NanoRuntime, dataset


class RecordQuery:
    def __init__(self, session):
        self.session = session
        self.logits = None

    def run(self, names, feed):
        outputs = self.session.run(names, feed)
        self.logits = outputs[0][0].astype(np.float64)
        return outputs


def main():
    cv2.setNumThreads(1)
    model = NanoRuntime(BUNDLES/MODELS["detr_wide"], providers=("cpu",), ort_threads=3,
                        target_policy="largest_face")
    original_factor = model.metadata["roi_expansion"]
    session = RecordQuery(model.session)
    model.session = session
    rows = []
    for group, clip, index, truth, frame in dataset():
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for roi in (1.0, original_factor, 3.0):
            model.metadata["roi_expansion"] = roi
            session.logits = None
            result = model.predict(rgb)
            if session.logits is not None:
                probs = np.exp(session.logits-session.logits.max(axis=1,keepdims=True))
                probs /= probs.sum(axis=1,keepdims=True)
                assert probs.shape[1]==3, probs.shape
                query = probs[:,:2].max(axis=1).argmax()
                foreground = float(probs[query,:2].sum())
            else:
                foreground = None
            rows.append(dict(group=group, clip=clip, frame=index, truth=truth, roi=roi,
                             camera_score=result["camera_probability"], foreground=foreground))
    Path("detr-query-scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    summary = []
    for group in ("direct", "nano_n1"):
        for truth in ("ordinary_glasses", "camera_glasses"):
            for roi in (1.0, original_factor, 3.0):
                items = [r for r in rows if (r["group"],r["truth"],r["roi"])==(group,truth,roi)]
                if not items:
                    continue
                scores = [r for r in items if r["camera_score"] is not None]
                pos = [r for r in scores if r["camera_score"]>=.5]
                summary.append(dict(group=group, truth=truth, roi=roi, total=len(items), scored=len(scores),
                                    predicted_camera=len(pos), camera_with_foreground_below_half=
                                    sum(r["foreground"]<.5 for r in pos)))
    Path("detr-query-summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
