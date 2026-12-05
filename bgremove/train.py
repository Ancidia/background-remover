"""Fine-tune U²-Net and compare each checkpoint with the pretrained baseline."""
import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .imaging import prepare
from .model import ARCHITECTURES, PREPROCESSING, load_model, resolve_device


@dataclass(frozen=True)
class Config:
    architecture: str = "u2net"
    epochs: int = 12
    batch_size: int = 4
    sizes: tuple = (256, 320, 384)
    val_size: int = 320
    learning_rate: float = 1e-5
    limit_per_source: int | None = None
    seed: int = 42
    workers: int = 0
    cpu_threads: int = 4


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or any(row["split"] not in {"train", "val"} for row in rows):
        raise ValueError("Manifest must contain train and val image–mask pairs.")
    return rows

# PyTorch class that tells how to grab 1 image + mask
class Segments(Dataset):
    def __init__(self, rows, root, size, training):
        self.rows = rows
        self.root = root
        self.size = size
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as source:
            image = source.convert("RGB")
        with Image.open(self.root / row["mask"]) as source:
            mask = source.convert("L")
        if self.training:
            if random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if random.random() < 0.4:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        inputs, target, valid = prepare(image, self.size, mask)
        ratio = image.width / image.height
        aspect = "portrait" if ratio < 0.85 else "landscape" if ratio > 1.18 else "near-square"
        return torch.from_numpy(inputs), torch.from_numpy(target), torch.from_numpy(valid), row["source"], aspect


def select_rows(rows, split, limit, seed):
    selected = [row for row in rows if row["split"] == split]
    if limit is not None:
        rng = random.Random(seed)
        by_source = defaultdict(list)
        for row in selected:
            by_source[row["source"]].append(row)
        selected = [
            row
            for source in sorted(by_source)
            for row in rng.sample(by_source[source], min(limit, len(by_source[source])))
        ]
    if not selected:
        raise ValueError(f"No {split} pairs in the manifest.")
    return selected


def masked_mean(values, valid):
    return (values * valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)


def segmentation_loss(outputs, target, valid):
    # BCE on sigmoid probabilities runs in FP32 outside autocast.
    per_head = [
        masked_mean(F.binary_cross_entropy(output.float(), target, reduction="none"), valid).mean()
        for output in outputs
    ]
    return (per_head[0] + sum(per_head[1:]) / (len(per_head) - 1)) / 2

# Evaluation mode...
@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    groups = defaultdict(list)
    for images, target, valid, sources, aspects in loader:
        images, target, valid = (value.to(device) for value in (images, target, valid))
        probability = model(images)[0].float()
        target_fg = (target >= 0.5) & valid.bool()
        predicted_fg = (probability >= 0.5) & valid.bool()
        intersection = (target_fg & predicted_fg).flatten(1).sum(1).float()
        union = (target_fg | predicted_fg).flatten(1).sum(1).float()
        total = target_fg.flatten(1).sum(1) + predicted_fg.flatten(1).sum(1)
        dice = torch.where(total > 0, 2 * intersection / total.clamp_min(1), 1.0)
        iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
        mae = masked_mean((probability - target).abs(), valid)
        scores = torch.stack((dice, iou, mae), dim=1).cpu().tolist()
        for source, aspect, item in zip(sources, aspects, scores, strict=True):
            for key in ("overall", f"source/{source}", f"aspect/{aspect}"):
                groups[key].append(item)
    return {
        key: {"n": len(scores), **{
            metric: sum(values) / len(scores)
            for metric, values in zip(("dice", "iou", "mae"), zip(*scores), strict=True)
        }}
        for key, scores in sorted(groups.items())
    }

# helps to stop a checkpoint to be replaced w/ half-done file
def write_atomic(path, writer):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

# Preparation and where it runs
def run_training(manifest, pretrained, run_dir, config, *, resume=False, device_name="auto"):
    # the general preparation part
    # Check settings, select device, prepare the output folder
    manifest, run_dir = Path(manifest), Path(run_dir)
    if config.batch_size < 2 or config.epochs < 1 or config.learning_rate <= 0:
        raise ValueError("Use at least two samples per batch, one epoch, and a positive learning rate.")
    if not config.sizes or any(size < 32 or size % 32 for size in (*config.sizes, config.val_size)):
        raise ValueError("Training and validation sizes must be positive multiples of 32.")
    if config.limit_per_source is not None and config.limit_per_source < 1:
        raise ValueError("A subset limit must be positive.")

    device = resolve_device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(config.cpu_threads)
    run_dir.mkdir(parents=True, exist_ok=True)
    latest, best = run_dir / "latest.pth", run_dir / "best.pth"
    if resume and not latest.is_file():
        raise FileNotFoundError(f"No resumable checkpoint at {latest}")
    if not resume and (latest.exists() or best.exists()):
        raise FileExistsError(f"{run_dir} contains a checkpoint. Use resume or a new run directory.")

    # Read merged manifest and prepare the train and validation splits
    # Match the CSV contents and settings on resume (could increase total epoch count if you want ig)
    run_settings = asdict(config)
    run_settings.pop("epochs")
    run_settings["manifest_sha256"] = sha256(manifest.read_bytes()).hexdigest()
    rows = read_manifest(manifest)
    train = select_rows(rows, "train", config.limit_per_source, config.seed)
    val = select_rows(rows, "val", config.limit_per_source, config.seed)
    if len(train) < config.batch_size:
        raise ValueError("The training split has fewer samples than the batch size.")
    # Validation at a fixed size for comparable scores
    # DataLoader
    validation = DataLoader(
        Segments(val, manifest.parent, config.val_size, False),
        batch_size=config.batch_size, num_workers=config.workers,
    )


    # Load model and set up optimizer/learning rate
    # Start from pretrained weights or reload latest weights on resume
    # Basically where start/resume is
    initial_path = latest if resume else pretrained
    model, architecture = load_model(initial_path, config.architecture, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    # Reduce the learning rate when validation Dice stalls (I hope this works)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Score the starting model or restore the saved run state
    start_epoch, best_epoch, best_dice = 0, 0, -1.0
    if resume:
        # Restore optimizer and scheduler state to continue the same run
        saved = torch.load(latest, weights_only=True, map_location="cpu")
        if saved["settings"] != run_settings:
            raise ValueError("Resume requires the same manifest and configuration. You may extend epochs.")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if use_amp and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        start_epoch, best_dice, report = saved["epoch"], saved["best_dice"], saved["report"]
        best_epoch = max(report["epochs"], key=lambda entry: entry["validation"]["overall"]["dice"])["epoch"]
        if start_epoch == best_epoch:
            # Restore best weights if the process stopped between publishing the two files.
            best_weights = {key: saved[key] for key in ("architecture", "preprocessing", "model_state_dict", "epoch")}
            write_atomic(best, lambda path: torch.save(best_weights, path))
        elif not best.is_file():
            raise FileNotFoundError(f"Missing best checkpoint at {best}")
    else:
        # Measure the starting checkpoint before any fine-tuning updates
        report = {
            "settings": run_settings,
            "training_pairs": len(train),
            "baseline": evaluate(model, validation, device),
            "epochs": [],
        }

    for epoch in range(start_epoch, config.epochs):
        # Training: Predicting masks and Updating weights
        # Derive the seeds and training size from the epoch so resume picks up the same schedule
        epoch_seed = config.seed + epoch
        torch.manual_seed(epoch_seed)
        random.seed(epoch_seed)
        size = config.sizes[epoch % len(config.sizes)]
        loader = DataLoader(
            Segments(train, manifest.parent, size, True),
            batch_size=config.batch_size, shuffle=True, num_workers=config.workers,
            generator=torch.Generator().manual_seed(epoch_seed),
            pin_memory=use_amp, drop_last=(len(train) % config.batch_size == 1),
        )
        model.train()
        total_loss, seen = 0.0, 0
        for images, target, valid, _, _ in tqdm(loader, desc=f"Epoch {epoch + 1} · {size}px"):
            images, target, valid = (value.to(device, non_blocking=use_amp) for value in (images, target, valid))
            # Clear the previous gradients and use mixed precision for the forward pass on CUDA
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                outputs = model(images)
            # Loss
            loss = segmentation_loss(outputs, target, valid)
            # Gradients
            scaler.scale(loss).backward()
            # Restore gradients
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * images.shape[0]
            seen += images.shape[0]

        # Validate the finished epoch and save checkpoints
        # Use the overall Dice score to adjust the learning rate
        metrics = evaluate(model, validation, device)
        dice = metrics["overall"]["dice"]
        scheduler.step(dice)
        report["epochs"].append({
            "epoch": epoch + 1, "size": size, "training_loss": total_loss / seen,
            "validation": metrics,
        })
        weights = {
            "architecture": architecture, "preprocessing": PREPROCESSING,
            "model_state_dict": model.state_dict(), "epoch": epoch + 1,
        }
        if dice > best_dice:
            best_dice, best_epoch = dice, epoch + 1
        state = {
            **weights, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_dice": best_dice, "report": report, "settings": run_settings,
        }
        # Save training state every epoch and replace the inference checkpoint on a new best
        write_atomic(latest, lambda path: torch.save(state, path))
        if best_epoch == epoch + 1:
            write_atomic(best, lambda path: torch.save(weights, path))
        print(f"Epoch {epoch + 1} validation: {metrics['overall']}")
    # Write the baseline and per-epoch results to metrics.json
    write_atomic(run_dir / "metrics.json", lambda path: path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8"))
    return report

# Parse flags for `python -m bgremove.train`
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", choices=ARCHITECTURES, default="u2net")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sizes", type=int, nargs="+", default=(256, 320, 384))
    parser.add_argument("--val-size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--limit-per-source", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = Config(
        architecture=args.arch, epochs=args.epochs, batch_size=args.batch_size, sizes=tuple(args.sizes),
        val_size=args.val_size, learning_rate=args.lr, limit_per_source=args.limit_per_source,
        workers=args.workers, cpu_threads=args.cpu_threads,
    )
    run_training(
        args.manifest, args.pretrained or Path("weights") / f"{args.arch}.pth",
        args.out, config, resume=args.resume, device_name=args.device,
    )
