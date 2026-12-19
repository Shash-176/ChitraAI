import io

from PIL import Image, ImageDraw

from chitra.cloudflare import ProviderError
from chitra.ratelimit import RateLimiter

from .conftest import FakeAI, data_url, decode, jpeg, png


def edit_payload(size=(800, 600), box=(500, 300, 700, 500), **extra):
    original = Image.new("RGB", size, (10, 200, 30))
    mask = Image.new("RGB", size, "black")
    if box:
        ImageDraw.Draw(mask).rectangle(box, fill="white")
    body = {"image": data_url(jpeg(original), "image/jpeg"), "mask": data_url(png(mask)), "prompt": "a red box"}
    body.update(extra)
    return body


def test_index_and_health(make_client):
    c = make_client()
    r = c.get("/")
    assert r.status_code == 200 and b"Chitra AI" in r.data
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert c.get("/healthz").get_json()["status"] == "ok"
    assert c.get("/static/js/app.js").status_code == 200
    assert c.get("/static/css/app.css").status_code == 200


def test_status_reports_configuration(make_client):
    s = make_client().get("/api/status").get_json()
    assert s["ready"] is True and len(s["styles"]) >= 4
    s = make_client(FakeAI(configured=False)).get("/api/status").get_json()
    assert s["ready"] is False


def test_generate_success(make_client, fake_ai):
    c = make_client(fake_ai)
    r = c.post("/api/generate", json={"prompt": "  a   lighthouse at dusk ", "style": "watercolor", "quality": "detailed", "seed": 99})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["image"].startswith("data:image/jpeg;base64,") and body["seed"] == 99
    assert decode(body["image"]).size == (1024, 1024)
    kind, call = fake_ai.calls[0]
    assert kind == "generate" and call["steps"] == 8 and call["seed"] == 99
    assert call["prompt"].startswith("a lighthouse at dusk, watercolour painting")
    assert r.headers["Cache-Control"] == "no-store"


def test_generate_random_seed(make_client, fake_ai):
    body = make_client(fake_ai).post("/api/generate", json={"prompt": "a cat"}).get_json()
    assert 0 <= body["seed"] < 2**31
    assert fake_ai.calls[0][1]["steps"] == 4


def test_generate_validation(make_client, fake_ai):
    c = make_client(fake_ai)
    cases = [
        ({"prompt": "hi"}, "at least"),
        ({"prompt": "x" * 1001}, "under"),
        ({"prompt": "a cat", "style": "nope"}, "style"),
        ({"prompt": "a cat", "quality": "ultra"}, "Quality"),
        ({"prompt": "a cat", "seed": "abc"}, "seed"),
        ({"prompt": "a cat", "seed": -1}, "seed"),
    ]
    for payload, needle in cases:
        r = c.post("/api/generate", json=payload)
        assert r.status_code == 400 and needle in r.get_json()["error"], payload
    assert c.post("/api/generate", data="not json", content_type="text/plain").status_code == 400
    assert fake_ai.calls == []


def test_generate_provider_errors_are_passed_through(make_client):
    c = make_client(FakeAI(error=ProviderError("busy", status=429, code="quota")))
    r = c.post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 429 and r.get_json() == {"error": "busy", "code": "quota"}


def test_generate_not_configured(make_client):
    from chitra.cloudflare import CloudflareAI
    from chitra import create_app

    app = create_app({"TESTING": True, "TRUSTED_PROXIES": 0, "CLOUDFLARE_ACCOUNT_ID": "", "CLOUDFLARE_API_TOKEN": ""})
    assert isinstance(app.extensions["chitra.ai"], CloudflareAI)
    r = app.test_client().post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 503 and r.get_json()["code"] == "not_configured"


def test_edit_success_composites_at_original_size(make_client, fake_ai):
    c = make_client(fake_ai)
    r = c.post("/api/edit", json=edit_payload(strength=0.8, seed=5))
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["image"].startswith("data:image/png;base64,") and body["seed"] == 5
    out = decode(body["image"]).convert("RGB")
    assert out.size == (800, 600)
    assert out.getpixel((600, 400)) == (255, 0, 0)
    r0, g0, b0 = out.getpixel((100, 100))
    assert abs(r0 - 10) < 6 and abs(g0 - 200) < 6 and abs(b0 - 30) < 6  # JPEG input, untouched
    kind, call = fake_ai.calls[0]
    assert kind == "inpaint" and (call["width"], call["height"]) == (512, 384) and call["strength"] == 0.8
    sent_mask = Image.open(io.BytesIO(call["mask"]))
    assert sent_mask.size == (512, 384) and sent_mask.getpixel((384, 256)) == 255


def test_edit_validation(make_client, fake_ai):
    c = make_client(fake_ai)
    assert "Paint over" in c.post("/api/edit", json=edit_payload(box=None)).get_json()["error"]
    assert c.post("/api/edit", json=edit_payload(prompt="x")).status_code == 400
    assert c.post("/api/edit", json=edit_payload(strength=0.1)).status_code == 400
    assert c.post("/api/edit", json=edit_payload(image="data:text/html;base64,PGI+")).status_code == 400
    assert c.post("/api/edit", json={"prompt": "a hat"}).status_code == 400
    assert fake_ai.calls == []


def test_upload_too_large_returns_json_413(make_client):
    c = make_client(MAX_CONTENT_LENGTH=1000)
    r = c.post("/api/edit", data=b"x" * 5000, content_type="application/json")
    assert r.status_code == 413 and "too large" in r.get_json()["error"]


def test_rate_limit(make_client, fake_ai):
    c = make_client(fake_ai, RATE_LIMIT_PER_MINUTE=2)
    assert c.post("/api/generate", json={"prompt": "a cat"}).status_code == 200
    assert c.post("/api/generate", json={"prompt": "a cat"}).status_code == 200
    r = c.post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    # Invalid requests don't use up the allowance.
    c2 = make_client(fake_ai, RATE_LIMIT_PER_MINUTE=1)
    assert c2.post("/api/generate", json={"prompt": "no"}).status_code == 400
    assert c2.post("/api/generate", json={"prompt": "a cat"}).status_code == 200


def test_unknown_api_route_is_json(make_client):
    r = make_client().get("/api/nope")
    assert r.status_code == 404 and "error" in r.get_json()


def test_rate_limiter_windows():
    now = [1000.0]
    rl = RateLimiter(per_minute=2, per_day=3, global_per_day=100, clock=lambda: now[0])
    assert rl.hit("a")[0] and rl.hit("a")[0]
    ok, wait = rl.hit("a")
    assert not ok and 0 < wait <= 61
    now[0] += 61
    assert rl.hit("a")[0]
    ok, wait = rl.hit("a")  # daily cap of 3 reached
    assert not ok and wait > 3600
    assert rl.hit("b")[0]  # other people unaffected
    now[0] += 86_401
    assert rl.hit("a")[0]


def test_global_cap_and_refund():
    rl = RateLimiter(per_minute=0, per_day=0, global_per_day=2, clock=lambda: 5.0)
    assert rl.hit("a")[0] and rl.hit("b")[0]
    assert not rl.hit("c")[0]
    rl.refund("b")
    assert rl.hit("c")[0]
