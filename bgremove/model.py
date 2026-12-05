"""Load the original PyTorch architecture and use it to predict a foreground mask."""
import argparse
from pathlib import Path

import torch

from .imaging import prepare
from .vendor.u2net import U2NET, U2NETP

ARCHITECTURES = {"u2net": U2NET, "u2netp": U2NETP}
DRIVE_IDS = {
    "u2net": "1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ",
    "u2netp": "1rbSTGKAE-MTxBYHd-51l2hMOQPT_7EPy",
}
WEIGHT_SHA256 = {
    "u2net": "10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58",
    "u2netp": "e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854",
}
PREPROCESSING = "u2net-rgb-letterbox-v1"


def resolve_device(name="auto"):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def load_model(path, architecture=None, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint:
        saved_architecture = checkpoint.get("architecture")
        if saved_architecture and architecture and architecture != saved_architecture:
            raise ValueError(f"Checkpoint contains {saved_architecture}. Set the architecture to match.")
        if checkpoint.get("preprocessing", PREPROCESSING) != PREPROCESSING:
            raise ValueError("Checkpoint was trained with incompatible preprocessing.")
        architecture = saved_architecture or architecture
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    if architecture is None:
        # The first decoder stage receives 1024 channels in U²-Net and 128 in U²-NetP.
        architecture = "u2net" if state["stage5d.rebnconvin.conv_s1.weight"].shape[1] == 1024 else "u2netp"
    model = ARCHITECTURES[architecture](3, 1)
    model.load_state_dict(state, strict=True)
    return model.to(device), architecture


@torch.inference_mode()
def predict_mask(model, image, resolution, device):
    pixels, layout = prepare(image, resolution)
    outputs = model(torch.from_numpy(pixels).unsqueeze(0).to(device))
    return layout.restore(outputs[0][0, 0].float().cpu().numpy())


def download_weights(architecture, destination):
    from .download import download_file

    url = f"https://drive.usercontent.google.com/download?export=download&confirm=t&id={DRIVE_IDS[architecture]}"
    return download_file(url, destination, WEIGHT_SHA256[architecture])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download upstream U²-Net PyTorch weights.")
    parser.add_argument("architecture", choices=ARCHITECTURES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(download_weights(args.architecture, args.out or Path("weights") / f"{args.architecture}.pth"))
