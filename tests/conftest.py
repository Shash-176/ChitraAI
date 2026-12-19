import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chitra import create_app  # noqa: E402


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def decode(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


class FakeAI:
    """Stands in for CloudflareAI; records calls and returns solid-colour images."""

    name = "Fake AI"

    def __init__(self, configured=True, error=None):
        self.configured = configured
        self.error = error
        self.calls = []

    def generate(self, *, prompt, steps, seed):
        self.calls.append(("generate", {"prompt": prompt, "steps": steps, "seed": seed}))
        if self.error:
            raise self.error
        return jpeg(Image.new("RGB", (1024, 1024), (30, 120, 200)))

    def inpaint(self, *, prompt, image_png, mask_png, width, height, seed, strength=1.0, **kw):
        self.calls.append(("inpaint", {"prompt": prompt, "width": width, "height": height,
                                       "seed": seed, "strength": strength,
                                       "image": image_png, "mask": mask_png}))
        if self.error:
            raise self.error
        return png(Image.new("RGB", (width, height), (255, 0, 0)))


@pytest.fixture
def fake_ai():
    return FakeAI()


@pytest.fixture
def make_client():
    def _make(ai=None, **config):
        cfg = {"TESTING": True, "TRUSTED_PROXIES": 0, "RATE_LIMIT_PER_MINUTE": 100,
               "RATE_LIMIT_PER_DAY": 1000, "GLOBAL_DAILY_LIMIT": 10000}
        cfg.update(config)
        app = create_app(cfg, provider=ai or FakeAI())
        return app.test_client()
    return _make
