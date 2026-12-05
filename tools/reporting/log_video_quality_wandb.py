"""Create W&B runs from aggregate results without uploading media or weights."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", type=Path, help="Existing common-standard results JSON")
    parser.add_argument("--project", default="camera-glasses")
    parser.add_argument("--entity")
    args = parser.parse_args()

    import wandb

    metrics = json.loads((args.results / "summary.json").read_text())["metrics"]
    model_config = json.loads((args.results / "models.json").read_text())
    profile = json.loads((args.results / "profile.json").read_text())
    provenance = json.loads((args.results / "provenance.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for model, config in sorted(model_config.items()):
        rows = [row for row in metrics if row["model"] == model]
        with wandb.init(
            mode="offline", dir=str(args.out), project=args.project, entity=args.entity,
            group=provenance["run_id"], name=model, job_type="video-evaluation",
            config=dict(model=config, nano_profile=profile,
                        evaluation=provenance["config"], git_commit=provenance["git_commit"]),
        ) as run:
            matrix = wandb.Table(columns=["condition", "rule", "domain", "truth",
                                          "ordinary", "camera", "abstain"])
            for row in rows:
                prefix = f"{row['condition']}/{row['rule']}/{row['domain']}"
                for key in ("n", "accuracy", "macro_f1", "camera_recall", "false_positive_rate", "coverage"):
                    run.summary[f"{prefix}/{key}"] = row[key]
                for truth, counts in zip(("ordinary_glasses", "camera_glasses"), row["confusion_matrix"]):
                    matrix.add_data(row["condition"], row["rule"], row["domain"], truth, *counts)
            run.log({"confusion_counts": matrix})

    if args.history:
        history = json.loads(args.history.read_text())
        with wandb.init(mode="offline", dir=str(args.out), project=args.project, entity=args.entity,
                        group="common-standard-20261204", name="existing-model-comparison",
                        job_type="historical-aggregate", config=dict(source=history["standard"])) as run:
            table = wandb.Table(columns=[
                "model", "training_run", "image_test_macro_f1", "image_test_camera_recall", "image_test_fpr",
                "N0_frame_fpr_at_05", "N1_frame_fpr_at_05", "P1_frame_recall_at_05",
                "nano_state", "nano_p50_ms", "nano_p95_ms", "nano_fps", "nano_peak_ram_mb",
            ])
            for data in history["models"].values():
                synthetic = data.get("synthetic_test") or {}
                real = data.get("real") or {}
                nano = data.get("nano") or {}
                table.add_data(data["name"], data.get("run"), synthetic.get("macro_f1"),
                               synthetic.get("camera_recall"), synthetic.get("false_positive_rate"),
                               real.get("n0_fpr"), real.get("n1_fpr"), real.get("p1_recall"),
                               nano.get("state"), nano.get("pipeline_p50_ms"), nano.get("pipeline_p95_ms"),
                               nano.get("throughput_fps"), nano.get("board_ram_max_mb"))
            run.log({"existing_experiment_comparison": table})


if __name__ == "__main__":
    main()
