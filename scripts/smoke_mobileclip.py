"""Verify a MobileCLIP-S0 training step with two images from the train split."""

import argparse
import json
from pathlib import Path

from scripts.fetch_assets import DATASET, MODELS, sha256


DATASET_CHECKSUMS = "0713b85a9fd72c29f896866571c2b0068f3cb21e1414d2655c110d2e5803f244"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Project asset directory")
    root = parser.parse_args().root.resolve()
    checkpoint = root / "models" / "mobileclip_s0.pt"
    if not checkpoint.is_file() or sha256(checkpoint) != MODELS[checkpoint.name][1]:
        parser.exit(1, f"Missing or unverified MobileCLIP-S0 checkpoint: {checkpoint}\n")

    import mobileclip
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision.transforms import Compose, Resize, ToTensor

    from pipeline.data import Images, prepare

    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this Python environment.\n")

    release = root / "datasets" / DATASET.split("/", 1)[1]
    if sha256(release / "SHA256SUMS") != DATASET_CHECKSUMS:
        parser.exit(1, "The local dataset does not match the pinned release.\n")
    prepared = prepare(release, root / "cache" / "decoded")
    samples = [next(row for row in prepared["rows"]["train"] if row["label"] == label)
               for label in (0, 1)]
    dataset = Images(samples, Compose([Resize((224, 224)), ToTensor()]))
    images, labels = zip(*(dataset[i] for i in range(len(dataset))))
    images = torch.stack(images).cuda()
    labels = torch.tensor(labels, device="cuda")

    torch.manual_seed(42)
    model, _, _ = mobileclip.create_model_and_transforms(
        "mobileclip_s0", pretrained=str(checkpoint), reparameterize=False
    )
    encoder = model.image_encoder.cuda().train()
    del model
    with torch.no_grad():
        feature_size = encoder.eval()(images).shape[-1]
    encoder.train()
    head = nn.Linear(feature_size, 2, device="cuda")
    optimizer = torch.optim.SGD(
        list(encoder.parameters()) + list(head.parameters()), lr=1e-3
    )

    before = head.weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    logits = head(F.normalize(encoder(images), dim=-1))
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss).item():
        raise RuntimeError("The training loss is not finite.")
    loss.backward()
    if not any(parameter.grad is not None for parameter in encoder.parameters()):
        raise RuntimeError("Image encoder gradients were not computed.")
    optimizer.step()
    torch.cuda.synchronize()
    if torch.equal(before, head.weight):
        raise RuntimeError("The classifier weights did not change.")

    print(json.dumps({
        "status": "passed",
        "model": "MobileCLIP-S0",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "input": "two full images from the train split",
        "batch_shape": list(images.shape),
        "loss": loss.item(),
        "pytorch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "pytorch_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
