"""Login, registration, sessions and per-user isolation through the API."""

from fastapi.testclient import TestClient

from agentic_rag.api import ACCESS_COOKIE, REFRESH_COOKIE, create_app
from tests.conftest import PASSWORD, FakeAuth, FakeChatClient, register


def test_protected_routes_need_login(make_api):
    api, _ = make_api()
    assert api.get("/stats").status_code == 401
    assert api.post("/ask", json={"question": "hi"}).status_code == 401
    assert api.post("/ingest", files=[("files", ("a.txt", b"hello"))]).status_code == 401
    assert api.get("/auth/me").status_code == 401


def test_pages_redirect_by_login_state(make_api):
    api, _ = make_api()
    r = api.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert "Create account" in api.get("/login").text
    register(api)
    assert api.get("/", follow_redirects=False).status_code == 200
    r = api.get("/login", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"


def test_register_sets_httponly_cookies_and_me(make_api):
    api, _ = make_api()
    r = register(api, email="  Ana@Example.com ")
    cookies = r.headers.get_list("set-cookie")
    assert any(c.startswith(f"{ACCESS_COOKIE}=") and "HttpOnly" in c for c in cookies)
    assert any(c.startswith(f"{REFRESH_COOKIE}=") and "SameSite=lax" in c for c in cookies)
    assert api.get("/auth/me").json()["email"] == "ana@example.com"


def test_register_validation_and_duplicates(make_api):
    api, _ = make_api()
    bad = api.post("/auth/register", json={"email": "nope", "password": PASSWORD})
    assert bad.status_code == 400 and "valid email" in bad.json()["detail"]
    short = api.post("/auth/register", json={"email": "a@b.co", "password": "short"})
    assert short.status_code == 400 and "8 characters" in short.json()["detail"]
    register(api)
    dup = api.post("/auth/register", json={"email": "ana@example.com", "password": PASSWORD})
    assert dup.status_code == 400 and "already registered" in dup.json()["detail"]


def test_login_logout(make_api):
    api, auth = make_api()
    register(api)
    api.post("/auth/logout")
    assert api.get("/auth/me").status_code == 401
    wrong = api.post("/auth/login", json={"email": "ana@example.com", "password": "wrong-pass"})
    assert wrong.status_code == 400 and "Invalid login credentials" in wrong.json()["detail"]
    ok = api.post("/auth/login", json={"email": "ana@example.com", "password": PASSWORD})
    assert ok.status_code == 200
    assert api.get("/auth/me").status_code == 200


def test_email_confirmation_flow(make_api):
    api, _ = make_api(auth=FakeAuth(confirm_email=True))
    r = register(api)
    assert r.json()["confirm_email"] is True
    assert ACCESS_COOKIE not in api.cookies
    assert api.get("/auth/me").status_code == 401


def test_expired_access_token_is_refreshed(make_api):
    api, auth = make_api()
    register(api)
    old = api.cookies[ACCESS_COOKIE]
    auth.expire(old)
    r = api.get("/auth/me")
    assert r.status_code == 200
    assert api.cookies[ACCESS_COOKIE] != old  # new session cookie was set


def test_users_only_see_their_own_documents(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))
    app = create_app(auth=FakeAuth(), llm=FakeChatClient([]))
    ana, bob = TestClient(app), TestClient(app)
    register(ana, "ana@example.com")
    register(bob, "bob@example.com")
    ana.post("/ingest", files=[("files", ("secret.txt", b"Ana's private plan"))])
    assert ana.get("/stats").json()["files"] == ["secret.txt"]
    assert bob.get("/stats").json() == {"chunks": 0, "files": []}


def test_not_configured_shows_setup_help(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    api = TestClient(create_app(llm=FakeChatClient([])))
    r = api.post("/auth/login", json={"email": "a@b.co", "password": PASSWORD})
    assert r.status_code == 503 and "SUPABASE_URL" in r.json()["detail"]
