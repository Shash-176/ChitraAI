import io

import pytest
from PIL import Image, ImageDraw

from chitra.imaging import (
    ImageInputError,
    composite_result,
    decode_data_url,
    fit_dimensions,
    mask_from_image,
    prepare_inpaint,
    sniff_mime,
)

from .conftest import data_url, decode, jpeg, png  # noqa: F401


def test_decode_data_url_accepts_png_and_bare_base64():
    raw = png(Image.new("RGB", (4, 4)))
    assert decode_data_url(data_url(raw), field="image", max_bytes=10_000) == raw
    assert decode_data_url(data_url(raw).split(",", 1)[1], field="image", max_bytes=10_000) == raw


@pytest.mark.parametrize("value", [None, "", "   ", "data:text/plain;base64,aGk=", "not base64 !!"])
def test_decode_data_url_rejects_bad_input(value):
    with pytest.raises(ImageInputError):
        decode_data_url(value, field="image", max_bytes=10_000)


def test_decode_data_url_enforces_size():
    raw = b"x" * 5000
    with pytest.raises(ImageInputError, match="too large"):
        decode_data_url(data_url(raw), field="image", max_bytes=1000)


def test_mask_white_on_black():
    m = Image.new("RGB", (10, 10), "black")
    ImageDraw.Draw(m).rectangle([2, 2, 5, 5], fill="white")
    out = mask_from_image(m)
    assert out.mode == "L"
    assert out.getpixel((3, 3)) == 255 and out.getpixel((8, 8)) == 0


def test_mask_from_transparent_strokes():
    m = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    ImageDraw.Draw(m).rectangle([0, 0, 3, 3], fill=(255, 59, 31, 255))
    out = mask_from_image(m)
    assert out.getpixel((1, 1)) == 255 and out.getpixel((7, 7)) == 0


@pytest.mark.parametrize("size,expected", [
    ((1024, 1024), (512, 512)),
    ((1024, 768), (512, 384)),
    ((768, 1024), (384, 512)),
    ((300, 200), (512, 344)),
    ((2000, 600), (856, 256)),
])
def test_fit_dimensions(size, expected):
    w, h = fit_dimensions(*size, max_side=512)
    assert (w, h) == expected
    assert w % 8 == 0 and h % 8 == 0 and min(w, h) >= 256


def test_fit_dimensions_rejects_extreme_aspect():
    with pytest.raises(ImageInputError, match="narrow"):
        fit_dimensions(5000, 400, max_side=512)


def test_prepare_inpaint_requires_paint():
    img = png(Image.new("RGB", (640, 480), "green"))
    empty = png(Image.new("RGB", (640, 480), "black"))
    with pytest.raises(ImageInputError, match="Paint over"):
        prepare_inpaint(img, empty, max_side=512)


def test_prepare_and_composite_keep_unmasked_pixels():
    original = Image.new("RGB", (800, 600), (10, 200, 30))
    ImageDraw.Draw(original).rectangle([0, 0, 100, 100], fill=(0, 0, 255))
    mask = Image.new("L", (800, 600), 0)
    ImageDraw.Draw(mask).rectangle([500, 300, 700, 500], fill=255)

    job = prepare_inpaint(png(original), png(mask), max_side=512)
    assert (job.width, job.height) == (512, 384)
    assert Image.open(io.BytesIO(job.model_mask)).size == (512, 384)

    result = png(Image.new("RGB", (job.width, job.height), (255, 0, 0)))
    out = Image.open(io.BytesIO(composite_result(job, result))).convert("RGB")
    assert out.size == (800, 600)
    assert out.getpixel((50, 50)) == (0, 0, 255)  # untouched area is identical
    assert out.getpixel((300, 100)) == (10, 200, 30)
    assert out.getpixel((600, 400)) == (255, 0, 0)  # painted area is replaced


def test_mask_is_resized_to_match_image():
    original = png(Image.new("RGB", (800, 600), "white"))
    small_mask = Image.new("L", (400, 300), 0)
    ImageDraw.Draw(small_mask).rectangle([100, 100, 200, 200], fill=255)
    job = prepare_inpaint(original, png(small_mask), max_side=512)
    assert job.mask.size == (800, 600)
    assert job.mask.getpixel((300, 300)) == 255


def test_transparent_upload_flattens_to_white():
    rgba = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    mask = Image.new("L", (300, 300), 0)
    ImageDraw.Draw(mask).rectangle([10, 10, 50, 50], fill=255)
    job = prepare_inpaint(png(rgba), png(mask), max_side=512)
    assert job.original.mode == "RGB"
    assert job.original.getpixel((200, 200)) == (255, 255, 255)


def test_sniff_mime():
    assert sniff_mime(png(Image.new("RGB", (2, 2)))) == "image/png"
    assert sniff_mime(jpeg(Image.new("RGB", (2, 2)))) == "image/jpeg"
    with pytest.raises(ImageInputError):
        sniff_mime(b"<html>")


def test_garbage_image_bytes_rejected():
    with pytest.raises(ImageInputError, match="Couldn't read"):
        prepare_inpaint(b"definitely not an image", b"nope", max_side=512)
