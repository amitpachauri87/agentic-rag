"""SupabaseAuth against a mocked Supabase Auth REST API (no network)."""

import json

import httpx
import pytest

from agentic_rag.auth import AuthError, SupabaseAuth

UID = "4b1f6f0e-1111-2222-3333-444455556666"
SESSION = {
    "access_token": "at-1",
    "refresh_token": "rt-1",
    "expires_in": 3600,
    "user": {"id": UID, "email": "ana@example.com"},
}


def make(handler):
    calls = []

    def wrapped(request: httpx.Request):
        calls.append(request)
        return handler(request)

    http = httpx.Client(transport=httpx.MockTransport(wrapped))
    return SupabaseAuth("https://proj.supabase.co/", "sb_publishable_x", http=http), calls


def test_requires_configuration():
    with pytest.raises(AuthError) as e:
        SupabaseAuth("", "")
    assert e.value.status_code == 503 and "SUPABASE_URL" in e.value.message


def test_sign_up_with_session_and_headers():
    auth, calls = make(lambda r: httpx.Response(200, json=SESSION))
    s = auth.sign_up(" Ana@Example.com ", "correct-horse-1")
    assert s.user.id == UID and s.access_token == "at-1"
    req = calls[0]
    assert str(req.url) == "https://proj.supabase.co/auth/v1/signup"
    assert req.headers["apikey"] == "sb_publishable_x"
    assert "authorization" not in req.headers  # publishable keys are not bearer tokens
    assert json.loads(req.content) == {"email": "ana@example.com", "password": "correct-horse-1"}


def test_sign_up_needing_email_confirmation_returns_none():
    auth, _ = make(lambda r: httpx.Response(200, json={"id": UID, "email": "a@b.co"}))
    assert auth.sign_up("a@b.co", "correct-horse-1") is None


def test_sign_up_validates_before_calling():
    auth, calls = make(lambda r: httpx.Response(200, json=SESSION))
    with pytest.raises(AuthError, match="8 characters"):
        auth.sign_up("a@b.co", "short")
    assert calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"code": 400, "error_code": "invalid_credentials", "msg": "Invalid login credentials"},
        {"error": "invalid_grant", "error_description": "Invalid login credentials"},
    ],
)
def test_sign_in_error_messages(body):
    auth, calls = make(lambda r: httpx.Response(400, json=body))
    with pytest.raises(AuthError) as e:
        auth.sign_in("a@b.co", "wrong-password")
    assert e.value.message == "Invalid login credentials" and e.value.status_code == 400
    assert "grant_type=password" in str(calls[0].url)


def test_rate_limit_and_outage_messages():
    auth, _ = make(lambda r: httpx.Response(429, json={"msg": "email rate limit exceeded"}))
    with pytest.raises(AuthError) as e:
        auth.sign_in("a@b.co", "pw-12345678")
    assert e.value.status_code == 429
    auth, _ = make(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(AuthError) as e:
        auth.sign_in("a@b.co", "pw-12345678")
    assert e.value.status_code == 503


def test_network_error_is_friendly():
    def boom(_):
        raise httpx.ConnectError("no route")

    auth, _ = make(boom)
    with pytest.raises(AuthError) as e:
        auth.sign_in("a@b.co", "pw-12345678")
    assert e.value.status_code == 503 and "reach" in e.value.message


def test_get_user_is_cached_and_401_maps_to_login():
    auth, calls = make(lambda r: httpx.Response(200, json={"id": UID, "email": "a@b.co"}))
    assert auth.get_user("tok").id == UID
    assert auth.get_user("tok").id == UID
    assert len(calls) == 1
    assert calls[0].headers["authorization"] == "Bearer tok"

    auth, _ = make(lambda r: httpx.Response(401, json={"msg": "invalid JWT"}))
    with pytest.raises(AuthError) as e:
        auth.get_user("bad")
    assert e.value.status_code == 401


def test_unsafe_user_id_is_rejected():
    auth, _ = make(lambda r: httpx.Response(200, json={"id": "../../etc", "email": "a@b.co"}))
    with pytest.raises(AuthError):
        auth.get_user("tok")


def test_refresh_and_sign_out():
    auth, calls = make(lambda r: httpx.Response(200, json=SESSION))
    assert auth.refresh("rt-0").access_token == "at-1"
    assert "grant_type=refresh_token" in str(calls[0].url)
    auth.sign_out("at-1")
    assert str(calls[1].url).endswith("/auth/v1/logout")

    auth, _ = make(lambda r: httpx.Response(400, json={"msg": "Invalid Refresh Token"}))
    with pytest.raises(AuthError) as e:
        auth.refresh("old")
    assert e.value.status_code == 401
