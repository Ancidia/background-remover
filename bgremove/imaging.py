"""Shared aspect-ratio-preserving transforms for training and inference."""
from dataclasses import dataclass
from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

FORMATS = ("JPEG", "PNG", "WEBP")
MAX_PIXELS = 20_000_000
MAX_BYTES = 15 * 1024 * 1024
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Letterbox:
    original: tuple[int, int]
    box: tuple[int, int, int, int]
    resolution: int

    def restore(self, prediction):
        cropped = Image.fromarray(prediction.astype(np.float32)).crop(self.box)
        return np.asarray(cropped.resize(self.original, Image.Resampling.BILINEAR)).clip(0, 1)


def prepare(image, resolution, mask=None):
    if resolution < 32 or resolution % 32:
        raise ValueError("Resolution must be a multiple of 32 and at least 32.")
    width, height = image.size
    scale = resolution / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (resolution - w) // 2, (resolution - h) // 2
    right, bottom = left + w, top + h
    layout = Letterbox(image.size, (left, top, right, bottom), resolution)

    rgb = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    rgb /= max(float(rgb.max()), 1.0)
    rgb = (rgb - MEAN) / STD
    rgb = np.pad(rgb, ((top, resolution - bottom), (left, resolution - right), (0, 0)), mode="edge")
    inputs = np.ascontiguousarray(rgb.transpose(2, 0, 1))

    if mask is None:
        return inputs, layout

    if mask.size != image.size:
        raise ValueError("The image and mask must have the same dimensions.")
    target = np.zeros((1, resolution, resolution), dtype=np.float32)
    valid = np.zeros_like(target)
    target[0, top:bottom, left:right] = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST)) / 255.0
    valid[0, top:bottom, left:right] = 1.0
    return inputs, target, valid


def read_upload(data):
    if not data:
        raise ValueError("The image file is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=list(FORMATS)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise Image.DecompressionBombError("Image exceeds the pixel limit.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Choose a still image. Animated images are unsupported.")
                return ImageOps.exif_transpose(source).convert("RGBA")
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ValueError("Image exceeds the 20 megapixel limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Choose a readable JPG, PNG, or WebP image.") from exc


def apply_alpha(image, mask, threshold=None):
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32)
    foreground = mask.clip(0, 1) if threshold is None else mask >= threshold
    rgba.putalpha(Image.fromarray(np.rint(alpha * foreground).astype(np.uint8)))
    return rgba
