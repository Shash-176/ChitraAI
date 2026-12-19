"""Cloudflare Workers AI client for text-to-image and inpainting.

Docs: https://developers.cloudflare.com/workers-ai/
"""

from __future__ import annotations

import base64
import binascii
import logging

import requests

log = logging.getLogger(__name__)

GENERATE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
INPAINT_MODEL = "@cf/runwayml/stable-diffusion-v1-5-inpainting"
API_BASE = "https://api.cloudflare.com/client/v4"

INPAINT_NEGATIVE = (
    "blurry, low quality, distorted, deformed, disfigured, bad anatomy, "
    "extra limbs, watermark, text, signature"
)


class ProviderError(Exception):
    """A failure talking to the AI service. ``message`` is user-facing."""

    def __init__(self, message: str, *, status: int = 502, code: str = "provider_error"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


class CloudflareAI:
    name = "Cloudflare Workers AI"

    def __init__(
        self,
        account_id: str | None,
        api_token: str | None,
        *,
        timeout: float = 120.0,
        session: requests.Session | None = None,
        base_url: str = API_BASE,
    ):
        self.account_id = (account_id or "").strip()
        self._token = (api_token or "").strip()
        self.timeout = (10.0, timeout)
        self.session = session or requests.Session()
        self.base_url = base_url.rstrip("/")

    @property
    def configured(self) -> bool:
        return bool(self.account_id and self._token)

    # -- public API ---------------------------------------------------------

    def generate(self, *, prompt: str, steps: int, seed: int) -> bytes:
        """Return encoded image bytes (JPEG) for a text prompt."""
        resp = self._run(GENERATE_MODEL, {"prompt": prompt, "steps": steps, "seed": seed})
        return self._image_from(resp)

    def inpaint(
        self,
        *,
        prompt: str,
        image_png: bytes,
        mask_png: bytes,
        width: int,
        height: int,
        seed: int,
        strength: float = 1.0,
        guidance: float = 7.5,
        steps: int = 20,
    ) -> bytes:
        """Return PNG bytes with the masked (white) area repainted to match the prompt."""
        payload = {
            "prompt": prompt,
            "negative_prompt": INPAINT_NEGATIVE,
            "image": list(image_png),
            "mask": list(mask_png),
            "width": width,
            "height": height,
            "num_steps": steps,
            "strength": strength,
            "guidance": guidance,
            "seed": seed,
        }
        resp = self._run(INPAINT_MODEL, payload)
        return self._image_from(resp)

    # -- internals ----------------------------------------------------------

    def _run(self, model: str, payload: dict) -> requests.Response:
        if not self.configured:
            raise ProviderError(
                "The AI service isn't set up on this server yet.", status=503, code="not_configured"
            )
        url = f"{self.base_url}/accounts/{self.account_id}/ai/run/{model}"
        try:
            resp = self.session.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=self.timeout,
            )
        except requests.Timeout:
            raise ProviderError(
                "The AI service took too long to answer. Please try again.", status=504, code="timeout"
            ) from None
        except requests.RequestException as exc:
            log.warning("Cloudflare request failed: %s", type(exc).__name__)
            raise ProviderError(
                "Couldn't reach the AI service. Please try again.", status=502, code="unreachable"
            ) from None

        if resp.status_code >= 400:
            self._raise_for(resp, model)
        if resp.headers.get("content-type", "").startswith("application/json"):
            body = _json(resp)
            if isinstance(body, dict) and body.get("success") is False:
                self._raise_for(resp, model)
        return resp

    @staticmethod
    def _image_from(resp: requests.Response) -> bytes:
        ctype = resp.headers.get("content-type", "")
        if ctype.startswith("image/"):
            if not resp.content:
                raise ProviderError("The AI service returned an empty image.", code="empty")
            return resp.content
        body = _json(resp)
        result = body.get("result") if isinstance(body, dict) else None
        image_b64 = result.get("image") if isinstance(result, dict) else None
        if not image_b64:
            raise ProviderError("The AI service returned no image.", code="empty")
        try:
            return base64.b64decode(image_b64)
        except (binascii.Error, ValueError):
            raise ProviderError("The AI service returned a damaged image.", code="empty") from None

    @staticmethod
    def _raise_for(resp: requests.Response, model: str) -> None:
        body = _json(resp)
        errors = body.get("errors") if isinstance(body, dict) else None
        errors = [e for e in (errors or []) if isinstance(e, dict)]
        codes = {e.get("code") for e in errors}
        text = " ".join(str(e.get("message", "")) for e in errors)
        lowered = text.lower()
        log.warning(
            "Cloudflare error: model=%s status=%s codes=%s message=%.200s",
            model, resp.status_code, sorted(c for c in codes if c is not None), text,
        )

        if resp.status_code in (401, 403) or codes & {10000, 10001, 9106, 9109}:
            raise ProviderError(
                "The AI service rejected this server's credentials. "
                "The site owner needs to check the Cloudflare API token.",
                status=503,
                code="auth",
            )
        if (
            resp.status_code == 429
            or codes & {4006, 3040, 3036}
            or "allocation" in lowered
            or "rate limit" in lowered
            or "capacity" in lowered
        ):
            raise ProviderError(
                "The free image allowance for today is used up, or the AI service is busy. "
                "Please try again later.",
                status=429,
                code="quota",
            )
        if any(w in lowered for w in ("nsfw", "safety", "flagged", "inappropriate")):
            raise ProviderError(
                "The AI service's safety filter blocked that request. Try different wording.",
                status=422,
                code="blocked",
            )
        if resp.status_code in (400, 422):
            detail = text.strip()[:200] or "invalid input"
            raise ProviderError(
                f"The AI service couldn't use that request ({detail}).", status=422, code="rejected"
            )
        raise ProviderError(
            f"The AI service had a problem (HTTP {resp.status_code}). Please try again.",
            status=502,
            code="upstream",
        )


def _json(resp: requests.Response):
    try:
        return resp.json()
    except ValueError:
        return None
