"""Chitra AI: generate pictures from a prompt, then repaint any part of them."""

from __future__ import annotations

import logging
import os
import secrets
import time

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from .cloudflare import GENERATE_MODEL, INPAINT_MODEL, CloudflareAI, ProviderError
from .imaging import (
    ImageInputError,
    composite_result,
    decode_data_url,
    open_image,
    prepare_inpaint,
    sniff_mime,
    to_data_url,
)
from .ratelimit import RateLimiter

__version__ = "2.0.0"

log = logging.getLogger("chitra")

MAX_SEED = 2**31 - 1
PROMPT_MIN, PROMPT_MAX = 3, 1000
QUALITY_STEPS = {"fast": 4, "detailed": 8}

# Style presets are appended to the prompt on the server, so every client gets the same result.
STYLES = [
    {"id": "none", "label": "No style", "suffix": ""},
    {"id": "photo", "label": "Photo", "suffix": "photorealistic photograph, natural light, sharp focus, rich detail"},
    {"id": "cinematic", "label": "Cinematic", "suffix": "cinematic film still, dramatic lighting, shallow depth of field"},
    {"id": "illustration", "label": "Illustration", "suffix": "digital illustration, clean confident lines, vibrant colours"},
    {"id": "watercolor", "label": "Watercolour", "suffix": "watercolour painting, soft washes, visible paper texture"},
    {"id": "folk", "label": "Folk art", "suffix": "Indian folk art inspired by Madhubani painting, intricate line patterns, bold natural pigments"},
    {"id": "sketch", "label": "Pencil sketch", "suffix": "graphite pencil sketch, hand-drawn hatching, white paper"},
    {"id": "render3d", "label": "3D render", "suffix": "3D render, soft studio lighting, smooth clay materials"},
]
STYLE_SUFFIX = {s["id"]: s["suffix"] for s in STYLES}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def default_config() -> dict:
    return {
        "CLOUDFLARE_ACCOUNT_ID": os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""),
        "CLOUDFLARE_API_TOKEN": os.environ.get("CLOUDFLARE_API_TOKEN", ""),
        "AI_TIMEOUT_SECONDS": _int_env("AI_TIMEOUT_SECONDS", 120),
        "RATE_LIMIT_PER_MINUTE": _int_env("RATE_LIMIT_PER_MINUTE", 6),
        "RATE_LIMIT_PER_DAY": _int_env("RATE_LIMIT_PER_DAY", 60),
        "GLOBAL_DAILY_LIMIT": _int_env("GLOBAL_DAILY_LIMIT", 250),
        "INPAINT_MAX_SIDE": _int_env("INPAINT_MAX_SIDE", 512),
        "MAX_IMAGE_MB": _int_env("MAX_IMAGE_MB", 12),
        "MAX_CONTENT_LENGTH": 32 * 1024 * 1024,
        "TRUSTED_PROXIES": _int_env("TRUSTED_PROXIES", 1),
        "SECRET_KEY": os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
    }


class BadRequest(Exception):
    def __init__(self, message: str, status: int = 400, retry_after: int | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.retry_after = retry_after


def create_app(config: dict | None = None, provider=None) -> Flask:
    app = Flask(__name__, static_folder="../static", template_folder="../templates")
    app.config.update(default_config())
    if config:
        app.config.update(config)
    if app.config["TRUSTED_PROXIES"]:
        n = app.config["TRUSTED_PROXIES"]
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n, x_proto=n, x_host=n)

    ai = provider or CloudflareAI(
        app.config["CLOUDFLARE_ACCOUNT_ID"],
        app.config["CLOUDFLARE_API_TOKEN"],
        timeout=float(app.config["AI_TIMEOUT_SECONDS"]),
    )
    limiter = RateLimiter(
        app.config["RATE_LIMIT_PER_MINUTE"],
        app.config["RATE_LIMIT_PER_DAY"],
        app.config["GLOBAL_DAILY_LIMIT"],
    )
    app.extensions["chitra.ai"] = ai
    app.extensions["chitra.limiter"] = limiter
    max_image_bytes = app.config["MAX_IMAGE_MB"] * 1024 * 1024

    if not ai.configured:
        log.warning("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN not set: AI features are off.")

    # -- helpers --------------------------------------------------------------

    def json_body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise BadRequest("Send a JSON object.")
        return data

    def clean_prompt(value: object, *, label: str = "prompt") -> str:
        text = " ".join(str(value or "").split())
        if len(text) < PROMPT_MIN:
            raise BadRequest(f"Write a {label} of at least {PROMPT_MIN} characters.")
        if len(text) > PROMPT_MAX:
            raise BadRequest(f"Keep the {label} under {PROMPT_MAX} characters.")
        return text

    def clean_seed(value: object) -> int:
        if value in (None, "", "random"):
            return secrets.randbelow(MAX_SEED)
        try:
            seed = int(value)
        except (TypeError, ValueError):
            raise BadRequest("The seed must be a whole number.") from None
        if not 0 <= seed <= MAX_SEED:
            raise BadRequest(f"The seed must be between 0 and {MAX_SEED}.")
        return seed

    def take_quota() -> str:
        key = request.remote_addr or "unknown"
        allowed, retry_after = limiter.hit(key)
        if not allowed:
            raise BadRequest(
                f"You've reached this site's limit for now. Try again in {_human_wait(retry_after)}.",
                429,
                retry_after,
            )
        return key

    def run_ai(key: str, fn):
        try:
            return fn()
        except ProviderError as exc:
            if exc.code in ("not_configured", "auth", "unreachable"):
                limiter.refund(key)
            raise

    # -- pages ----------------------------------------------------------------

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok", version=__version__)

    @app.get("/api/status")
    def status():
        return jsonify(
            ready=ai.configured,
            provider=ai.name,
            models={"generate": GENERATE_MODEL, "edit": INPAINT_MODEL},
            styles=[{"id": s["id"], "label": s["label"]} for s in STYLES],
            limits={
                "per_minute": app.config["RATE_LIMIT_PER_MINUTE"],
                "per_day": app.config["RATE_LIMIT_PER_DAY"],
                "prompt_max": PROMPT_MAX,
                "image_mb": app.config["MAX_IMAGE_MB"],
            },
            version=__version__,
        )

    # -- API --------------------------------------------------------------------

    @app.post("/api/generate")
    def generate():
        data = json_body()
        prompt = clean_prompt(data.get("prompt"))
        style = str(data.get("style") or "none")
        if style not in STYLE_SUFFIX:
            raise BadRequest("Unknown style.")
        quality = str(data.get("quality") or "fast")
        if quality not in QUALITY_STEPS:
            raise BadRequest("Quality must be 'fast' or 'detailed'.")
        seed = clean_seed(data.get("seed"))
        full_prompt = f"{prompt}, {STYLE_SUFFIX[style]}" if STYLE_SUFFIX[style] else prompt

        key = take_quota()
        started = time.monotonic()
        raw = run_ai(key, lambda: ai.generate(prompt=full_prompt, steps=QUALITY_STEPS[quality], seed=seed))
        try:
            mime = sniff_mime(raw)
            open_image(raw, field="result")
        except ImageInputError:
            raise ProviderError("The AI service returned a damaged image. Please try again.") from None
        elapsed = int((time.monotonic() - started) * 1000)
        log.info("generate ok quality=%s style=%s ms=%d", quality, style, elapsed)
        return jsonify(image=to_data_url(raw, mime), seed=seed, model=GENERATE_MODEL, elapsed_ms=elapsed)

    @app.post("/api/edit")
    def edit():
        data = json_body()
        prompt = clean_prompt(data.get("prompt"), label="description of the change")
        seed = clean_seed(data.get("seed"))
        try:
            strength = float(data.get("strength", 1.0))
        except (TypeError, ValueError):
            raise BadRequest("Strength must be a number.") from None
        if not 0.3 <= strength <= 1.0:
            raise BadRequest("Strength must be between 0.3 and 1.")
        image_raw = decode_data_url(data.get("image"), field="image", max_bytes=max_image_bytes)
        mask_raw = decode_data_url(data.get("mask"), field="mask", max_bytes=max_image_bytes)
        job = prepare_inpaint(image_raw, mask_raw, max_side=app.config["INPAINT_MAX_SIDE"])

        key = take_quota()
        started = time.monotonic()
        result = run_ai(
            key,
            lambda: ai.inpaint(
                prompt=prompt,
                image_png=job.model_image,
                mask_png=job.model_mask,
                width=job.width,
                height=job.height,
                seed=seed,
                strength=strength,
            ),
        )
        try:
            out = composite_result(job, result)
        except ImageInputError:
            raise ProviderError("The AI service returned a damaged image. Please try again.") from None
        elapsed = int((time.monotonic() - started) * 1000)
        log.info("edit ok size=%sx%s model=%sx%s ms=%d", *job.original.size, job.width, job.height, elapsed)
        return jsonify(image=to_data_url(out, "image/png"), seed=seed, model=INPAINT_MODEL, elapsed_ms=elapsed)

    # -- errors -----------------------------------------------------------------

    @app.errorhandler(BadRequest)
    def on_bad_request(exc: BadRequest):
        resp = jsonify(error=exc.message)
        resp.status_code = exc.status
        if exc.retry_after:
            resp.headers["Retry-After"] = str(exc.retry_after)
        return resp

    @app.errorhandler(ImageInputError)
    def on_image_error(exc: ImageInputError):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(ProviderError)
    def on_provider_error(exc: ProviderError):
        resp = jsonify(error=exc.message, code=exc.code)
        resp.status_code = exc.status
        return resp

    @app.errorhandler(RequestEntityTooLarge)
    def on_too_large(_exc):
        return jsonify(error="That upload is too large. Try a smaller image."), 413

    @app.errorhandler(HTTPException)
    def on_http(exc: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify(error=exc.description or exc.name), exc.code
        return exc

    @app.errorhandler(Exception)
    def on_unexpected(exc: Exception):
        log.exception("Unhandled error on %s", request.path)
        return jsonify(error="Something went wrong on our side. Please try again."), 500

    # -- headers ----------------------------------------------------------------

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; "
            "style-src 'self' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
            "script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'none'",
        )
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if request.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    return app


def _human_wait(seconds: int) -> str:
    if seconds < 90:
        return f"{max(1, seconds)} seconds"
    if seconds < 5400:
        return f"{round(seconds / 60)} minutes"
    return f"{round(seconds / 3600)} hours"
