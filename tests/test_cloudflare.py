import base64
import json

import pytest
import requests

from chitra.cloudflare import GENERATE_MODEL, INPAINT_MODEL, CloudflareAI, ProviderError


class FakeResponse:
    def __init__(self, status=200, body=None, content=b"", ctype="application/json"):
        self.status_code = status
        self._body = body
        self.content = content if body is None else json.dumps(body).encode()
        self.headers = {"content-type": ctype}

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if self.exc:
            raise self.exc
        return self.response


def client(response=None, exc=None):
    session = FakeSession(response, exc)
    return CloudflareAI("acct123", "tok-secret", session=session), session


def test_not_configured():
    ai = CloudflareAI("", "", session=FakeSession())
    assert not ai.configured
    with pytest.raises(ProviderError) as e:
        ai.generate(prompt="a cat", steps=4, seed=1)
    assert e.value.status == 503 and e.value.code == "not_configured"


def test_generate_success_builds_request_and_decodes():
    img = b"\xff\xd8\xff fake jpeg"
    ai, s = client(FakeResponse(body={"success": True, "result": {"image": base64.b64encode(img).decode()}}))
    assert ai.generate(prompt="a cat", steps=4, seed=42) == img
    call = s.calls[0]
    assert call["url"].endswith(f"/accounts/acct123/ai/run/{GENERATE_MODEL}")
    assert call["json"] == {"prompt": "a cat", "steps": 4, "seed": 42}
    assert call["headers"]["Authorization"] == "Bearer tok-secret"


def test_inpaint_binary_response():
    ai, s = client(FakeResponse(content=b"\x89PNG data", ctype="image/png"))
    out = ai.inpaint(prompt="a hat", image_png=b"\x01\x02", mask_png=b"\x03", width=512, height=384, seed=7)
    assert out == b"\x89PNG data"
    body = s.calls[0]["json"]
    assert s.calls[0]["url"].endswith(INPAINT_MODEL)
    assert body["image"] == [1, 2] and body["mask"] == [3]
    assert body["width"] == 512 and body["height"] == 384 and body["seed"] == 7


def test_inpaint_json_response_also_works():
    ai, _ = client(FakeResponse(body={"success": True, "result": {"image": base64.b64encode(b"\x89PNG").decode()}}))
    assert ai.inpaint(prompt="x y z", image_png=b"a", mask_png=b"b", width=256, height=256, seed=1) == b"\x89PNG"


@pytest.mark.parametrize("status,errors,code,http", [
    (401, [{"code": 10000, "message": "Authentication error"}], "auth", 503),
    (403, [], "auth", 503),
    (429, [], "quota", 429),
    (400, [{"code": 4006, "message": "you have used up your daily free allocation of 10,000 neurons"}], "quota", 429),
    (400, [{"code": 3030, "message": "Input flagged as NSFW"}], "blocked", 422),
    (400, [{"code": 5006, "message": "Error: required properties at '/' are 'prompt'"}], "rejected", 422),
    (500, [{"code": 3043, "message": "Internal server error"}], "upstream", 502),
])
def test_error_mapping(status, errors, code, http):
    ai, _ = client(FakeResponse(status=status, body={"success": False, "errors": errors}))
    with pytest.raises(ProviderError) as e:
        ai.generate(prompt="a cat", steps=4, seed=1)
    assert e.value.code == code and e.value.status == http
    assert "tok-secret" not in e.value.message


def test_success_false_with_200_is_an_error():
    ai, _ = client(FakeResponse(status=200, body={"success": False, "errors": [{"code": 7000, "message": "No route"}]}))
    with pytest.raises(ProviderError):
        ai.generate(prompt="a cat", steps=4, seed=1)


def test_timeout_and_network_errors():
    ai, _ = client(exc=requests.Timeout())
    with pytest.raises(ProviderError) as e:
        ai.generate(prompt="a cat", steps=4, seed=1)
    assert e.value.status == 504
    ai, _ = client(exc=requests.ConnectionError("boom"))
    with pytest.raises(ProviderError) as e:
        ai.generate(prompt="a cat", steps=4, seed=1)
    assert e.value.code == "unreachable"


def test_missing_image_in_response():
    ai, _ = client(FakeResponse(body={"success": True, "result": {}}))
    with pytest.raises(ProviderError, match="no image"):
        ai.generate(prompt="a cat", steps=4, seed=1)
