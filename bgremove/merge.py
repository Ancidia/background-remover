"""Unify DUTS-TR and DIS5K image–mask pairs into one training manifest."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
import random
import shutil
from tempfile import mkdtemp

from PIL import Image, ImageDraw
from tqdm.auto import tqdm

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
HUB_REVISIONS = {
    "DUTS": "0b9868b8eaa0673ea5eae8514c8cd788751d2550",
    "DIS5K": "3c632dedee16afc4f9c3285d12f7413f616cecfe",
}
HUB_SPLITS = (
    ("DUTS", "train", "duts", "pending", "mask"),
    ("DIS5K", "DIS_TR", "dis5k", "train", "label"),
    ("DIS5K", "DIS_VD", "dis5k", "val", "label"),
)


@dataclass
class Sample:
    name: str
    image: Image.Image
    mask: Image.Image
    jpeg: bytes | None = None
    png: bytes | None = None


@dataclass
class Pair:
    id: str
    source: str
    source_split: str
    split: str
    width: int
    height: int
    image: str
    mask: str
    rgb_sha256: str


def local_pairs(image_dir, mask_dir, limit=None):
    def index(directory):
        matches = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                if path.stem in matches:
                    raise ValueError(f"Multiple files with stem {path.stem!r} in {directory}")
                matches[path.stem] = path
        return matches

    images, masks = index(image_dir), index(mask_dir)
    missing_masks, missing_images = images.keys() - masks.keys(), masks.keys() - images.keys()
    if missing_masks or missing_images or not images:
        raise ValueError(
            f"{image_dir}: {len(images)} images, {len(missing_masks)} missing masks "
            f"({sorted(missing_masks)[:3]}), {len(missing_images)} orphan masks "
            f"({sorted(missing_images)[:3]})"
        )
    for name in sorted(images)[:limit]:
        with Image.open(images[name]) as image, Image.open(masks[name]) as mask:
            yield Sample(name, image.convert("RGB"), grayscale_mask(mask))


def grayscale_mask(mask):
    # Some local binary masks encode foreground as integer 1 instead of 255.
    gray = mask.convert("L")
    if gray.getextrema()[1] == 1:
        return gray.point([0] + [255] * 255)
    return gray


def remote_shards(repo, source_split, cache):
    import requests

    from .download import download_file

    revision = HUB_REVISIONS[repo]
    origin = "https://huggingface.co"
    response = requests.get(f"{origin}/api/datasets/nobg/{repo}/tree/{revision}/data", timeout=(15, 30))
    response.raise_for_status()
    entries = [entry for entry in response.json() if Path(entry["path"]).name.startswith(f"{source_split}-")]
    if not entries:
        raise FileNotFoundError(f"No published {repo}/{source_split} parquet shards at {revision}")
    for entry in sorted(entries, key=lambda entry: entry["path"]):
        name = Path(entry["path"]).name
        url = f"{origin}/datasets/nobg/{repo}/resolve/{revision}/data/{name}?download=true"
        yield download_file(url, cache / repo.lower() / name, entry["lfs"]["oid"], entry["size"])


def local_shards(repo, source_split, directory, limit):
    shards = sorted((directory / repo.lower()).glob(f"{source_split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No {repo}/{source_split} parquet shards in {directory}")
    expected_count = int(shards[0].name.split("-of-")[1].split("-")[0].split(".")[0])
    if limit is None and len(shards) != expected_count:
        raise ValueError(f"{repo}/{source_split} needs {expected_count} shards, found {len(shards)}")
    return shards


def hub_pairs(shards, mask_key, limit):
    from pyarrow.parquet import ParquetFile

    def examples():
        for shard in shards:
            with ParquetFile(shard) as reader:
                columns = ["image", mask_key]
                if "image_name" in reader.schema_arrow.names:
                    columns.append("image_name")
                for batch in reader.iter_batches(batch_size=4, columns=columns):
                    yield from batch.to_pylist()

    for i, row in enumerate(islice(examples(), limit)):
        image_data, mask_data = row["image"], row[mask_key]
        name = row.get("image_name") or image_data.get("path") or f"{i:06}"
        key = f"{i:06}_{Path(name).stem}"
        with Image.open(BytesIO(image_data["bytes"])) as image:
            with Image.open(BytesIO(mask_data["bytes"])) as mask:
                gray = grayscale_mask(mask)
                jpeg = image_data["bytes"] if image.format == "JPEG" and image.mode == "RGB" else None
                png = None
                if mask.format == "PNG" and mask.mode == "L" and mask.getextrema()[1] != 1:
                    png = mask_data["bytes"]
                yield Sample(key, image.convert("RGB"), gray, jpeg, png)


def official_groups(duts, dis5k, limit):
    def choose(root, folder, image_dir, mask_dir):
        nested = root / folder
        base = nested if nested.is_dir() else root
        return local_pairs(base / image_dir, base / mask_dir, limit)

    return [
        ("duts", "DUTS-TR", "pending", choose(duts, "DUTS-TR", "DUTS-TR-Image", "DUTS-TR-Mask")),
        ("dis5k", "DIS-TR", "train", choose(dis5k / "DIS-TR", "DIS-TR", "im", "gt")),
        ("dis5k", "DIS-VD", "val", choose(dis5k / "DIS-VD", "DIS-VD", "im", "gt")),
    ]


def legacy_groups(root, limit):
    def select(base, prefix):
        kept = 0
        for sample in local_pairs(base / "images", base / "masks"):
            if sample.name.startswith(prefix):
                yield sample
                kept += 1
                if kept == limit:
                    return

    validation = root / "validation"
    has_duts_holdout = any((validation / "images").glob("duts_*"))
    groups = [
        ("duts", "DUTS-TR", "train" if has_duts_holdout else "pending", select(root, "duts_")),
        ("dis5k", "DIS-TR", "train", select(root, "dis_")),
        ("dis5k", "DIS-VD", "val", select(validation, "disval_")),
    ]
    if has_duts_holdout:
        groups.append(("duts", "DUTS-TR", "val", select(validation, "duts_")))
    return groups


def build_merge(groups, output, *, val_fraction=0.05, seed=42):
    if not 0 < val_fraction < 1:
        raise ValueError("DUTS validation fraction must be between zero and one.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory for a new merge.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        (temp / "images").mkdir()
        (temp / "masks").mkdir()
        rows, seen, ids, duplicates = [], set(), set(), Counter()
        # Preserve explicit validation assignments when a duplicate crosses a split.
        for source, source_split, split, examples in sorted(groups, key=lambda group: group[2] != "val"):
            for sample in tqdm(examples, desc=f"{source} {source_split} {split}", unit="pair"):
                name, image, mask = sample.name, sample.image, sample.mask
                if image.size != mask.size:
                    raise ValueError(f"{source}/{name}: image {image.size} and mask {mask.size} differ.")
                width, height = image.size
                image_hash = sha256(f"{width}x{height}:".encode())
                image_hash.update(image.tobytes())
                digest = image_hash.hexdigest()
                if digest in seen:
                    duplicates[f"{source}:{source_split}:{split}"] += 1
                    continue
                key = sha256(f"{source}/{source_split}/{name}".encode()).hexdigest()[:24]
                pair_id = f"{source}_{key}"
                if pair_id in ids:
                    raise RuntimeError("Unexpected ID collision")
                ids.add(pair_id)
                seen.add(digest)
                row = Pair(pair_id, source, source_split, split, width, height,
                           f"images/{pair_id}.jpg", f"masks/{pair_id}.png", digest)
                if sample.jpeg is None:
                    image.save(temp / row.image, quality=95, subsampling=0)
                else:
                    (temp / row.image).write_bytes(sample.jpeg)
                if sample.png is None:
                    mask.save(temp / row.mask)
                else:
                    (temp / row.mask).write_bytes(sample.png)
                rows.append(row)

        pending = sorted((row for row in rows if row.split == "pending"), key=lambda row: row.id)
        if pending:
            if len(pending) < 2:
                raise ValueError("At least two unique DUTS pairs are required for a DUTS holdout.")
            size = max(1, int(len(pending) * val_fraction))
            held_out = {row.id for row in random.Random(seed).sample(pending, size)}
            for row in pending:
                row.split = "val" if row.id in held_out else "train"

        counts = Counter((row.source, row.split) for row in rows)
        for source in {group[0] for group in groups}:
            if not counts[source, "train"] or not counts[source, "val"]:
                raise ValueError(f"{source} must contribute both training and validation pairs.")

        with (temp / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(Pair.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(row) for row in sorted(rows, key=lambda row: (row.split, row.id)))
        temp.rename(output)
    finally:
        if temp.exists():
            shutil.rmtree(temp)

    print(dict(sorted(counts.items())))
    if duplicates:
        print("Exact RGB duplicates omitted:", dict(duplicates))
    return output / "manifest.csv"


def merge_hub(output, *, cache=None, parquet_dir=None, limit=None, val_fraction=0.05, seed=42):
    output = Path(output)
    cache = output.parent / "hub-parquet" if cache is None else Path(cache)
    groups = []
    for repo, source_split, source, split, mask in HUB_SPLITS:
        shards = (remote_shards(repo, source_split, cache) if parquet_dir is None else
                  local_shards(repo, source_split, Path(parquet_dir), limit))
        groups.append((source, source_split, split, hub_pairs(shards, mask, limit)))
    return build_merge(groups, output, val_fraction=val_fraction, seed=seed)


def make_fixture(output):
    """Small generated pairs for exercising the same path without licensed downloads."""
    def draw_pairs(source, count, offset):
        for i in range(offset, offset + count):
            width, height = [(132, 76), (80, 128), (112, 112)][i % 3]
            color = (185 + i * 5, 205 - i * 7, 225) if source == "duts" else (215, 185 + i * 5, 168)
            image = Image.new("RGB", (width, height), color)
            mask = Image.new("L", (width, height))
            shape = (width // 5, height // 4, width * 4 // 5, height * 3 // 4)
            if source == "duts":
                ImageDraw.Draw(image).ellipse(shape, fill=(25, 104, 88))
                ImageDraw.Draw(mask).ellipse(shape, fill=255)
            else:
                ImageDraw.Draw(image).rounded_rectangle(shape, 10, fill=(183, 91, 49))
                ImageDraw.Draw(mask).rounded_rectangle(shape, 10, fill=255)
            yield Sample(str(i), image, mask)

    return build_merge([
        ("duts", "fixture-tr", "pending", draw_pairs("duts", 6, 0)),
        ("dis5k", "fixture-tr", "train", draw_pairs("dis5k", 5, 0)),
        ("dis5k", "fixture-vd", "val", draw_pairs("dis5k", 3, 5)),
    ], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hub", action="store_true", help="Download and merge the pinned Hugging Face dataset mirrors.")
    mode.add_argument("--parquet-dir", type=Path, help="Directory containing duts/ and dis5k/ splits.")
    mode.add_argument("--duts", type=Path, help="Extracted official DUTS-TR directory.")
    mode.add_argument("--legacy", type=Path, help="Data folder exported by generated.ipynb.")
    mode.add_argument("--fixture", action="store_true", help="Create tiny, generated smoke-test data.")
    parser.add_argument("--dis5k", type=Path, help="Extracted official DIS5K directory.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Cache directory for --hub, defaults to hub-parquet next to output.")
    parser.add_argument("--limit-per-split", type=int, help="Verify the merge on a subset.")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if bool(args.duts) != bool(args.dis5k):
        parser.error("--duts and --dis5k must be given together")
    if args.limit_per_split is not None and args.limit_per_split < 2:
        parser.error("--limit-per-split must be at least 2")

    if args.fixture:
        result = make_fixture(args.out)
    elif args.hub or args.parquet_dir:
        result = merge_hub(args.out, cache=args.cache, parquet_dir=args.parquet_dir,
                           limit=args.limit_per_split, val_fraction=args.val_fraction, seed=args.seed)
    else:
        groups = (official_groups(args.duts, args.dis5k, args.limit_per_split) if args.duts else
                  legacy_groups(args.legacy, args.limit_per_split))
        result = build_merge(groups, args.out, val_fraction=args.val_fraction, seed=args.seed)
    print(result)


if __name__ == "__main__":
    main()
