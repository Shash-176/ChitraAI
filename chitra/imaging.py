"""Image helpers: decode uploads, prepare inpainting inputs, composite results.

Every error raised here is an ``ImageInputError`` whose message is safe to show
to the person using the site.
"""

from __future__ import annotations

import base64
import binascii
import io
import re
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

# Refuse decompression bombs well before they exhaust a 512 MB instance.
Image.MAX_IMAGE_PIXELS = 40_000_000

DATA_URL_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp);base64,(.+)$", re.S)

# Stable Diffusion 1.5 needs each side between 256 and 2048, in multiples of 8.
MIN_SIDE = 256
MAX_MODEL_SIDE = 2048
MAX_ASPECT = 4.0
# Largest image we edit. Bigger uploads are scaled down to this before editing.
MAX_WORKING_SIDE = 2048


class ImageInputError(ValueError):
    """An uploaded image or mask can't be used. The message is user-facing."""


def decode_data_url(value: object, *, field: str, max_bytes: int) -> bytes:
    """Decode a ``data:image/...;base64,`` URL (or bare base64) into bytes."""
    if not isinstance(value, str) or not value.strip():
        raise ImageInputError(f"Missing {field}.")
    value = value.strip()
    match = DATA_URL_RE.match(value)
    if match:
        payload = match.group(2)
    elif value.startswith("data:"):
        raise ImageInputError(f"The {field} must be a PNG, JPEG or WebP image.")
    else:
        payload = value
    if len(payload) * 3 // 4 > max_bytes:
        raise ImageInputError(
            f"The {field} is too large (limit {max_bytes // (1024 * 1024)} MB)."
        )
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise ImageInputError(f"The {field} is not valid image data.") from None


def open_image(raw: bytes, *, field: str) -> Image.Image:
    """Open image bytes with EXIF orientation applied."""
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        raise ImageInputError(f"Couldn't read the {field} as an image.") from None
    return ImageOps.exif_transpose(img)


def _has_alpha(img: Image.Image) -> bool:
    return img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )


def to_rgb(img: Image.Image) -> Image.Image:
    """Flatten any transparency onto white and return an RGB image."""
    if _has_alpha(img):
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat
    return img.convert("RGB")


def _threshold(gray: Image.Image, level: int = 128) -> Image.Image:
    return gray.point(lambda v: 255 if v >= level else 0)


def mask_from_image(img: Image.Image) -> Image.Image:
    """Return a binary L-mode mask where 255 means "repaint this pixel".

    Accepts white strokes on black, or strokes drawn on a transparent layer.
    """
    if _has_alpha(img):
        alpha = img.convert("RGBA").getchannel("A")
        low, _ = alpha.getextrema()
        if low < 250:  # a real transparent layer: the strokes are the opaque part
            return _threshold(alpha)
    return _threshold(img.convert("L"))


def fit_dimensions(width: int, height: int, *, max_side: int) -> tuple[int, int]:
    """Scale (width, height) so the long side is ``max_side``, sides >= 256, multiples of 8."""
    if width <= 0 or height <= 0:
        raise ImageInputError("The image has no pixels.")
    if max(width, height) / min(width, height) > MAX_ASPECT:
        raise ImageInputError("That image is too long and narrow to edit. Crop it to at most 4:1.")
    scale = max_side / max(width, height)
    w, h = width * scale, height * scale
    if min(w, h) < MIN_SIDE:
        grow = MIN_SIDE / min(w, h)
        w, h = w * grow, h * grow

    def snap(v: float) -> int:
        return int(min(MAX_MODEL_SIDE, max(MIN_SIDE, round(v / 8) * 8)))

    return snap(w), snap(h)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def to_data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def sniff_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG"):
        return "image/png"
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    raise ImageInputError("The AI service returned something that isn't an image.")


@dataclass
class InpaintJob:
    original: Image.Image  # RGB, at working size
    mask: Image.Image  # L, same size as original, 255 = repaint (slightly grown)
    model_image: bytes  # PNG sent to the model
    model_mask: bytes  # PNG sent to the model
    width: int
    height: int


def prepare_inpaint(image_raw: bytes, mask_raw: bytes, *, max_side: int) -> InpaintJob:
    """Validate an image + mask pair and build the model inputs."""
    original = to_rgb(open_image(image_raw, field="image"))
    if max(original.size) > MAX_WORKING_SIDE:
        original.thumbnail((MAX_WORKING_SIDE, MAX_WORKING_SIDE), Image.LANCZOS)

    mask = mask_from_image(open_image(mask_raw, field="mask"))
    if mask.size != original.size:
        mask = _threshold(mask.resize(original.size, Image.BILINEAR))
    if mask.getbbox() is None:
        raise ImageInputError("Paint over the part of the picture you want to change first.")

    # Grow the mask a little so the model can blend the new content into its surroundings.
    grow = max(3, round(max(original.size) / 256)) | 1
    mask = mask.filter(ImageFilter.MaxFilter(grow))

    width, height = fit_dimensions(*original.size, max_side=max_side)
    model_image = original.resize((width, height), Image.LANCZOS)
    model_mask = _threshold(mask.resize((width, height), Image.BILINEAR), 64)
    return InpaintJob(
        original=original,
        mask=mask,
        model_image=png_bytes(model_image),
        model_mask=png_bytes(model_mask),
        width=width,
        height=height,
    )


def composite_result(job: InpaintJob, result_raw: bytes) -> bytes:
    """Blend the model's output into the original, only inside the painted area.

    Everything outside the mask stays pixel-for-pixel identical to the original,
    at the original's resolution.
    """
    result = to_rgb(open_image(result_raw, field="result"))
    if result.size != job.original.size:
        result = result.resize(job.original.size, Image.LANCZOS)
    feather = max(2, round(max(job.original.size) / 200))
    soft_mask = job.mask.filter(ImageFilter.GaussianBlur(feather))
    return png_bytes(Image.composite(result, job.original, soft_mask))
